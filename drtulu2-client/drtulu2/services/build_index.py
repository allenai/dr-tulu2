"""Build a legacy BM25 index from a DR Tulu 2 JSONL corpus using Pyserini 2.3.0."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from pyserini.search.lucene import LuceneSearcher
from drtulu2.services.bm25_server import parse_document


def index_collection(collection: Path, index: Path, threads: int, expected_count: int):
    """Build a Lucene index and verify the number of searchable documents."""
    subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
                    "--generator", "DefaultLuceneDocumentGenerator", "--input", str(collection),
                    "--index", str(index), "--threads", str(threads)], check=True)
    searcher = LuceneSearcher(str(index))
    count = searcher.num_docs
    searcher.close()
    if count != expected_count:
        raise RuntimeError(f"Indexed {count} of {expected_count} documents")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="JSONL served by the search service")
    parser.add_argument("index", type=Path, help="New Lucene index directory")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.index.exists() or not args.corpus.is_file():
        parser.error("Supply an existing corpus, a new output path, and a positive thread count")
    args.index.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tempfile.TemporaryDirectory(dir=args.index.parent, prefix=".build-bm25-") as tmp:
        collection = Path(tmp) / "collection"
        collection.mkdir()
        with args.corpus.open(encoding="utf-8") as source, ExitStack() as stack:
            shards = [stack.enter_context((collection / f"{i}.jsonl").open("w", encoding="utf-8"))
                      for i in range(args.threads)]
            for line_no, line in enumerate(source, 1):
                if not line.strip():
                    continue
                doc = parse_document(json.loads(line), line_no)
                if doc.docid in seen:
                    raise ValueError(f"Duplicate document ID on line {line_no}: {doc.docid}")
                seen.add(doc.docid)
                shard = shards[(len(seen) - 1) % len(shards)]
                print(json.dumps({"id": doc.docid, "contents": doc.text}, ensure_ascii=False), file=shard)
        if not seen:
            raise ValueError("The corpus contains no documents")
        index = Path(tmp) / "index"
        index_collection(collection, index, args.threads, len(seen))
        index.rename(args.index)
        print(f"Indexed {len(seen)} documents in {args.index}")


if __name__ == "__main__":
    main()
