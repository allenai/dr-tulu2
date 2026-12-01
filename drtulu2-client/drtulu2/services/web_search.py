"""LiteRegistry live-web worker with the BrowseComp source and Reader settings."""
import argparse
import asyncio
import os
import re
import time
from urllib.parse import urlsplit

import aiohttp
import uvicorn
from fastapi import HTTPException
from literegistry.services.search_server import SearchRequest, SearchResponse, SearchServer, SearchServerConfig

from drtulu2.services.domains import blocked_url


SOURCE_FIELDS = {"link", "url", "website", "resolved_url", "pdfUrl", "sourceLink"}
CONTENT_MARKER = re.compile(r"^Markdown Content:\r?\n?", re.MULTILINE)


def google_redirect(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return (host == "google.com" or host.endswith(".google.com")) and parsed.path.rstrip("/") in {"/goto", "/url"}


def contains_source(value, predicate):
    if isinstance(value, list):
        return any(contains_source(item, predicate) for item in value)
    if isinstance(value, dict):
        return any((key in SOURCE_FIELDS and isinstance(item, str) and predicate(item))
                   or contains_source(item, predicate) for key, item in value.items())
    return False


def restricted(url):
    if blocked_url(url) or google_redirect(url):
        return True
    parsed = urlsplit(url)
    if (parsed.hostname or "").lower().rstrip(".") == "r.jina.ai":
        return True  # A nested Reader URL hides the destination supplied to the worker.
    return False


def filter_results(data):
    filtered = {}
    for key, value in data.items():
        if isinstance(value, list):
            filtered[key] = [row for row in value if not contains_source(row, restricted)]
        elif not contains_source(value, restricted):
            filtered[key] = value
    return filtered


def reader_page(raw, url):
    page = {"url": url, "title": "", "raw": raw, "content": raw}
    marker = CONTENT_MARKER.search(raw) if raw.startswith("Title: ") else None
    if marker:
        # The browse client passes content verbatim to the terminal, including Reader metadata.
        for line in raw[:marker.start()].splitlines():
            if line.startswith("Title: "):
                page["title"] = line.removeprefix("Title: ")
            elif line.startswith("URL Source: "):
                page["resolved_url"] = line.removeprefix("URL Source: ").strip()
    return page


class WebSearchServer(SearchServer):
    async def execute(self, request: SearchRequest) -> SearchResponse:
        started = time.monotonic()

        def unavailable(message):
            return SearchResponse(success=False, mode=request.mode, error=message,
                                  execution_time=time.monotonic() - started)

        if request.mode == "url" and restricted(request.url):
            return unavailable("This source is unavailable.")
        try:
            if request.mode == "query":
                result = await super().execute(request)
                if result.success and isinstance(result.data, dict):
                    data = result.data
                    if contains_source(data, google_redirect):
                        resolver = urlsplit(self.config.search_api_url)._replace(path="/resolve", query="", fragment="")
                        async with self.session.post(resolver.geturl(), json=data,
                                                     headers=self.config.upstream_headers) as response:
                            if response.status == 200:
                                resolved = await response.json(content_type=None)
                                if isinstance(resolved, dict):
                                    data = resolved
                    result.data = filter_results(data)
                elif not result.success:
                    result.data = None
                return result

            endpoint = self.config.fetch_api_url.rstrip("/") + "/" + request.url
            headers = {"Authorization": "Bearer " + self.config.jina_api_key}
            async with self.session.get(endpoint, headers=headers) as response:
                if response.status != 200:
                    return unavailable(f"Jina Reader returned HTTP {response.status}")
                page = reader_page(await response.text(), request.url)
            if restricted(page.get("resolved_url", request.url)):
                return unavailable("This source is unavailable.")
            return SearchResponse(success=True, mode="url", data=page, upstream_status=200,
                                  execution_time=time.monotonic() - started)
        except asyncio.TimeoutError as exc:
            raise HTTPException(504, "Upstream request timed out") from exc
        except aiohttp.ClientError as exc:
            raise HTTPException(502, "Upstream request failed") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1214)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--cache_ttl", type=int, default=0)
    args = parser.parse_args()
    config = SearchServerConfig(**vars(args), search_api_url=os.getenv("SEARCH_API_URL", "https://google.serper.dev/search"),
                                fetch_api_url=os.getenv("JINA_READER_URL", "https://r.jina.ai/"),
                                upstream_headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
                                jina_api_key=os.environ["JINA_API_KEY"])
    uvicorn.run(WebSearchServer(config).app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
