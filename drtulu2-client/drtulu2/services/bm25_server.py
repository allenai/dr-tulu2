"""DR Tulu 2 evaluation BM25 service, adapted from LiteRegistry."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from drtulu2.services.terminal_app import create_terminal_app
from fastapi import FastAPI, HTTPException
from literegistry.services.bm25_server import (
    Document,
    FetchRequest,
    LuceneBM25,
    SearchRequest,
    normalize_url,
    snippet,
)


BLOCKED_DOMAINS = ("huggingface.co", "hf.co")


def blocked_url(url: str) -> bool:
    host = (urlsplit(url if "://" in url or url.startswith("//") else "//" + url).hostname or "").lower().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in BLOCKED_DOMAINS)


def frontmatter_title(text: str) -> str | None:
    """Read a single-line title only from a closed leading metadata block."""
    leading = text.lstrip("\ufeff \t\r\n")
    if not leading.startswith("---"):
        return None
    lines = leading.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return None
    for line in lines[1:end]:
        if not line.startswith("title:"):
            continue
        value = line[len("title:"):].strip()
        if not value or value in {"|", ">", "|-", ">-", "|+", ">+"}:
            return None
        if value.startswith('"'):
            try:
                value = json.loads(value)
            except ValueError:
                pass  # BCP titles may begin with a quoted phrase followed by plain text.
        elif re.fullmatch(r"'(?:[^']|'')*'", value):
            value = value[1:-1].replace("''", "'")
        return value.strip() or None
    return None


def parse_document(record: Mapping[str, object], line_number: int) -> Document:
    docid = str(record.get("docid") or record.get("id") or line_number)
    url = str(record.get("url") or record.get("link") or f"local://{docid}")
    text = str(
        record.get("contents")
        or record.get("text")
        or record.get("content")
        or ""
    )
    if not text:
        raise ValueError(f"missing contents/text at corpus line {line_number}")
    explicit_title = str(record.get("title") or "").strip()
    title = explicit_title or (frontmatter_title(text) or text.splitlines()[0])[:160] or docid
    return Document(docid, url, title, text)


class OffsetDocuments(Mapping[str, Document]):
    """Read original JSONL records through a read-only SQLite byte-offset index."""

    def __init__(self, index_path: Path) -> None:
        self.root = index_path.resolve().parent
        connection = sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = connection.execute("SELECT id, shard, offset, length, url FROM docs ORDER BY rowid").fetchall()
        finally:
            connection.close()
        self.locations = {}
        self.id_by_url = {}
        for docid, shard, offset, length, url in rows:
            if offset < 0 or length <= 0:
                raise ValueError(f"Invalid corpus offset for {docid}")
            self.locations[docid] = (shard, offset, length)
            self.id_by_url[normalize_url(url)] = docid
        for shard in {location[0] for location in self.locations.values()}:
            path = self.root / shard
            if Path(shard).is_absolute() or not path.resolve().is_relative_to(self.root):
                raise ValueError(f"Corpus shard escapes index directory: {shard}")
            if not path.is_file():
                raise FileNotFoundError(path)

    def __getitem__(self, docid: str) -> Document:
        shard, offset, length = self.locations[docid]
        with (self.root / shard).open("rb") as source:
            source.seek(offset)
            raw = source.read(length)
        if len(raw) != length:
            raise ValueError(f"Incomplete corpus record for {docid}")
        document = parse_document(json.loads(raw), 0)
        if document.docid != docid:
            raise ValueError(f"Corpus offset ID mismatch: expected {docid}, got {document.docid}")
        return document

    def __iter__(self):
        return iter(self.locations)

    def __len__(self) -> int:
        return len(self.locations)


class Corpus:
    """JSONL corpus or SQLite offset-index mapping for the legacy Lucene server."""

    def __init__(self, corpus_path: str | Path) -> None:
        if Path(corpus_path).suffix in {".sqlite", ".sqlite3"}:
            self.by_id = OffsetDocuments(Path(corpus_path))
            self.id_by_url = self.by_id.id_by_url
            return
        self.by_id: dict[str, Document] = {}
        self.id_by_url: dict[str, str] = {}
        with Path(corpus_path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                document = parse_document(json.loads(line), line_number)
                if document.docid in self.by_id:
                    raise ValueError(f"duplicate docid {document.docid!r}")
                self.by_id[document.docid] = document
                self.id_by_url[normalize_url(document.url)] = document.docid

    def get_by_url(self, url: str) -> Document | None:
        if blocked_url(url):
            return None
        docid = self.id_by_url.get(normalize_url(url))
        document = self.by_id.get(docid) if docid else None
        return document if document and not blocked_url(document.url) else None


def create_app(
    corpus_path: str | Path | None = None,
    index_path: str | Path | None = None,
    *,
    searcher: LuceneBM25 | None = None,
    corpus: Corpus | None = None,
    snippet_builder: Callable[[str, str], str] | None = None,
) -> FastAPI:
    """Create the service; ``searcher`` allows lightweight tests."""
    corpus_path = corpus_path or os.getenv("DRTULU2_CORPUS")
    index_path = index_path or os.getenv("DRTULU2_INDEX")
    if corpus is None and not corpus_path:
        raise RuntimeError("DRTULU2_CORPUS is required")
    if searcher is None and not index_path:
        raise RuntimeError("DRTULU2_INDEX is required")

    corpus = corpus if corpus is not None else Corpus(corpus_path)
    active_searcher = searcher or LuceneBM25(index_path)

    app = create_terminal_app()
    app.title = "DR Tulu 2 search and terminal"

    def results(query: str, topn: int) -> list[dict[str, object]]:
        output: list[dict[str, object]] = []
        limit = topn
        while True:
            hits = list(active_searcher.search(query, limit))
            allowed = []
            for docid, score in hits:
                document = corpus.by_id.get(docid)
                if document is not None and not blocked_url(document.url):
                    allowed.append((document, score))
                    if len(allowed) == topn:
                        break
            if len(allowed) == topn or len(hits) < limit or limit >= len(corpus.by_id):
                break
            limit = min(2 * limit, len(corpus.by_id))
        for position, (document, score) in enumerate(allowed, start=1):
            summary = snippet_builder(query, document.text) if snippet_builder else snippet(document.text)
            output.append(
                {
                    "url": document.url,
                    "link": document.url,
                    "title": document.title or document.docid,
                    "snippet": summary,
                    "description": summary,
                    "docid": document.docid,
                    "id": document.docid,
                    "score": score,
                    "position": position,
                }
            )
        return output

    @app.get("/health")
    def root() -> dict[str, object]:
        return {
            "service": "Local Lucene BM25 Search",
            "documents": len(corpus.by_id),
            "blocked_domains": BLOCKED_DOMAINS,
            "endpoints": ["/search", "/get_content", "/terminal"],
        }

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, object]:
        if request.mode == "url":
            if not request.url:
                raise HTTPException(
                    status_code=400,
                    detail="url is required when mode='url'",
                )
            document = corpus.get_by_url(request.url)
            if document is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"URL not found in corpus: {request.url}",
                )
            return {
                "success": True,
                "mode": "url",
                "data": {
                    "title": document.title or document.docid,
                    "content": document.text,
                    "url": document.url,
                },
                "cache_hit": False,
            }
        if request.mode is not None and request.mode != "query":
            raise HTTPException(
                status_code=400,
                detail="mode must be 'query' or 'url'",
            )
        if not request.query:
            raise HTTPException(status_code=400, detail="query is required")

        found = results(request.query, request.topn or request.num_results or 10)
        if request.mode == "query":
            return {
                "success": True,
                "mode": "query",
                "data": {"organic": found},
                "cache_hit": False,
            }
        return {"results": found}

    @app.post("/get_content")
    def get_content(request: FetchRequest) -> dict[str, str]:
        document = corpus.get_by_url(request.url)
        if document is None:
            raise HTTPException(
                status_code=404,
                detail=f"URL not found in corpus: {request.url}",
            )
        return {
            "title": document.title or document.docid,
            "content": document.text,
        }

    return app
