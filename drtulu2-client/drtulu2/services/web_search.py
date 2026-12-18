"""LiteRegistry live-web worker with the BrowseComp source and Reader settings."""
import argparse
import asyncio
import json
import os
import re
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp
import uvicorn
from fastapi import HTTPException
from literegistry.services.search_server import SearchRequest, SearchResponse, SearchServer, SearchServerConfig

from drtulu2.services.domains import blocked_url


SOURCE_FIELDS = {"link", "url", "website", "resolved_url", "pdfUrl", "sourceLink"}
CONTENT_MARKER = re.compile(r"^Markdown Content:\r?\n?", re.MULTILINE)

# You.com opt-in backend: POST v1/search and POST v1/extract, auth via X-API-Key.
# A single YDC_API_KEY replaces the separate SERPER_API_KEY + JINA_API_KEY pair.
YOUCOM_SEARCH_URL = "https://ydc-index.io/v1/search"
YOUCOM_EXTRACT_URL = "https://ydc-index.io/v1/extract"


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


def map_youcom_search(data):
    """Map a You.com Search response into the DR-Tulu2 search-compatible shape.

    The documented You.com Search response places web results under
    ``results.web``. Each result carries ``url``, ``title``, ``description`` and
    optional ``snippets``/``highlights``/``favicon_url``/``page_age``.

    Per the official You.com API documentation, the ``results`` object is
    optional. A valid JSON object without a ``results`` object, with an empty
    ``results.web`` list, or with ``results`` but no ``web`` key is a legitimate
    zero-result search and returns ``{"organic": []}``. Only a non-dict root
    (invalid JSON shape) or a malformed ``results``/``web`` type is treated as
    an invalid upstream response rather than silently hiding malformed data.

    The DR-Tulu2 consumer (``drtulu2/environment.py:_search_results``) reads
    ``data["organic"]`` or ``data["results"]``, so the mapped shape uses
    ``{"organic": [...]}`` with ``url``, ``title`` and ``snippet`` fields per
    result. ``snippet`` is taken from the first entry of the ``snippets`` array
    when present, falling back to ``description``. ``highlights`` is never used
    as a substitute snippet unless the search explicitly requested extraction.
    """
    if not isinstance(data, dict):
        # Non-object JSON root: invalid upstream response, never silently empty.
        raise ValueError("You.com Search response is not a JSON object")
    results = data.get("results")
    if results is None:
        # ``results`` object is optional per the API docs; no results object is
        # a legitimate zero-result search.
        return {"organic": []}
    if not isinstance(results, dict):
        raise ValueError("You.com Search response.results is not an object")
    web = results.get("web")
    if web is None:
        # results present but no web key: legitimate zero-result search.
        return {"organic": []}
    if not isinstance(web, list):
        raise ValueError("You.com Search response.results.web is not an array")
    organic = []
    for item in web:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not url:
            continue
        snippets = item.get("snippets")
        snippet = ""
        if isinstance(snippets, list) and snippets:
            snippet = str(snippets[0]) if snippets[0] is not None else ""
        if not snippet:
            snippet = item.get("description", "") or ""
        organic.append({
            "url": url,
            "title": item.get("title", "") or "",
            "snippet": snippet,
            "description": item.get("description", "") or "",
            "highlights": item.get("highlights"),
            "favicon_url": item.get("favicon_url"),
            "page_age": item.get("page_age"),
        })
    return {"organic": organic}


def map_youcom_extract(data, request_url):
    """Map a You.com Extract response into the reader_page-compatible page shape.

    Returns ``None`` when the response contains no extractable content (empty
    response, missing ``contents``/``full_page``/markdown). The caller must
    treat ``None`` as an unsuccessful extraction, never as a successful empty
    page. The documented Extract response places Markdown under
    ``contents.full_page.markdown`` and may echo the URL at the top level or
    inside ``contents``.
    """
    if not isinstance(data, dict):
        return None
    contents = data.get("contents")
    if not isinstance(contents, dict):
        return None
    full_page = contents.get("full_page")
    if not isinstance(full_page, dict):
        return None
    markdown = full_page.get("markdown") or ""
    if not markdown:
        markdown = data.get("markdown") or data.get("content") or ""
    if not markdown:
        return None
    title = data.get("title") or ""
    # The Extract API may echo the requested URL at the top level or inside
    # ``contents``; check both before falling back to the requested URL. The API
    # does not document that this URL is the post-redirect destination, so it is
    # treated as advisory and checked alongside the originally requested URL.
    resolved = data.get("url") or contents.get("url") or request_url
    return {
        "url": request_url,
        "title": title,
        "raw": markdown,
        "content": markdown,
        "resolved_url": resolved,
    }


class WebSearchServer(SearchServer):
    def __init__(self, config: SearchServerConfig | None = None,
                 youcom_api_key: str | None = None):
        super().__init__(config)
        # ``youcom_api_key`` is held on the worker instance, never attached to
        # the external SearchServerConfig dataclass (see finding D1).
        self._youcom_api_key = youcom_api_key
        self._use_youcom = bool(youcom_api_key)

    def _metadata(self) -> dict[str, Any]:
        """Return provider-aware metadata.

        ``SearchServerConfig.provider`` is typed as ``Literal["serper",
        "generic"]``, so we cannot store ``"youcom"`` on it. Instead we keep the
        config's declared provider and override the reported value here based on
        the worker's ``_use_youcom`` state.
        """
        metadata = super()._metadata()
        if self._use_youcom:
            metadata["extra_kwargs"]["provider"] = "youcom"
        return metadata

    def _install_routes(self):
        super()._install_routes()
        # Replace the inherited /health GET route with a provider-aware one.
        # The base route reports ``jina_reader_configured`` which is meaningless
        # when You.com Extract is operational. The replacement keeps the Serper/
        # Jina behaviour unchanged and adds You.com-specific fields when the
        # You.com backend is active.
        self.app.router.routes = [
            r for r in self.app.router.routes
            if not (
                getattr(r, "path", None) == "/health"
                and getattr(r, "methods", None)
                and "GET" in r.methods
            )
        ]
        self._install_provider_health_route()

    def _install_provider_health_route(self):
        @self.app.get("/health")
        async def health() -> dict[str, Any]:
            base = {
                "status": "healthy",
                "service": "search",
                "modes": ["query", "url"],
                "provider": "youcom" if self._use_youcom else self.config.provider,
            }
            if self._use_youcom:
                base["youcom_configured"] = bool(self._youcom_api_key)
                base["search_endpoint"] = self.config.search_api_url
                base["extract_endpoint"] = self.config.fetch_api_url
            else:
                base["jina_reader_configured"] = bool(
                    self.config.fetch_api_url and self.config.jina_api_key
                )
            return base

    async def execute(self, request: SearchRequest) -> SearchResponse:
        started = time.monotonic()

        def unavailable(message):
            return SearchResponse(success=False, mode=request.mode, error=message,
                                  execution_time=time.monotonic() - started)

        if request.mode == "url" and restricted(request.url):
            return unavailable("This source is unavailable.")

        if self._use_youcom:
            if request.mode == "query":
                return await self._fetch_youcom_search(request, started, unavailable)
            return await self._fetch_youcom_extract(request, started, unavailable)

        try:
            if request.mode == "query":
                result = await super().execute(request)
                if result.success and isinstance(result.data, dict):
                    data = result.data
                    if contains_source(data, google_redirect):
                        # Redirect resolution is a Serper-specific behaviour;
                        # it is derived from the Serper search endpoint only.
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
        except asyncio.TimeoutError as exc:
            raise HTTPException(504, "Upstream request timed out") from exc
        except aiohttp.ClientError as exc:
            raise HTTPException(502, "Upstream request failed") from exc
        if restricted(page.get("resolved_url", request.url)):
            return unavailable("This source is unavailable.")
        return SearchResponse(success=True, mode="url", data=page, upstream_status=200,
                              execution_time=time.monotonic() - started)

    async def _fetch_youcom_search(self, request: SearchRequest, started: float,
                                   unavailable) -> SearchResponse:
        """Query You.com Search (POST v1/search, X-API-Key).

        Sends the documented You.com body ``{"query", "count"}`` -- never the
        Serper-specific ``q``/``num`` fields. You.com results are run through
        the same ``restricted()`` / ``filter_results()`` checks as Serper.
        You.com lookups bypass the ``SearchServer`` cache (documented, D3).
        """
        endpoint = self.config.search_api_url
        headers = {"X-API-Key": self._youcom_api_key,
                   "Content-Type": "application/json"}
        payload = {"query": request.query, "count": request.num_results}
        try:
            async with self.session.post(endpoint, json=payload, headers=headers) as response:
                if response.status != 200:
                    return unavailable(f"You.com Search returned HTTP {response.status}")
                body = await response.text()
                try:
                    data = json.loads(body)
                except (json.JSONDecodeError, ValueError):
                    return unavailable("You.com Search returned malformed JSON")
        except asyncio.TimeoutError as exc:
            raise HTTPException(504, "Upstream request timed out") from exc
        except aiohttp.ClientError as exc:
            raise HTTPException(502, "Upstream request failed") from exc
        try:
            mapped = map_youcom_search(data)
        except ValueError as exc:
            return unavailable(f"You.com Search returned malformed response: {exc}")
        mapped = filter_results(mapped) if isinstance(mapped, dict) else mapped
        return SearchResponse(success=True, mode="query", data=mapped,
                              upstream_status=response.status,
                              execution_time=time.monotonic() - started)

    async def _fetch_youcom_extract(self, request: SearchRequest, started: float,
                                    unavailable) -> SearchResponse:
        """Fetch one URL via You.com Extract (POST v1/extract, X-API-Key).

        Uses the documented Extract body. Markdown is taken from
        ``contents.full_page.markdown``. The result is mapped into the same
        page shape as ``reader_page()`` so the rest of the worker
        (restricted-source checks, terminal browsing) is backend-agnostic.
        An empty or incomplete extraction is reported as unsuccessful -- it is
        never returned as ``success=True`` with an empty page.
        You.com lookups bypass the ``SearchServer`` cache (documented, D3).
        """
        endpoint = self.config.fetch_api_url
        headers = {"X-API-Key": self._youcom_api_key,
                   "Content-Type": "application/json"}
        payload = {
            "url": request.url,
            "full_page": {"extraction_formats": ["markdown"]},
            "extraction_source": "blend",
        }
        try:
            async with self.session.post(endpoint, json=payload, headers=headers) as response:
                if response.status != 200:
                    return unavailable(f"You.com Extract returned HTTP {response.status}")
                body = await response.text()
                try:
                    data = json.loads(body)
                except (json.JSONDecodeError, ValueError):
                    return unavailable("You.com Extract returned malformed JSON")
        except asyncio.TimeoutError as exc:
            raise HTTPException(504, "Upstream request timed out") from exc
        except aiohttp.ClientError as exc:
            raise HTTPException(502, "Upstream request failed") from exc
        page_data = map_youcom_extract(data, request.url)
        if page_data is None:
            return unavailable("You.com Extract returned no content")
        # Check the URL the API reports as the extraction destination, when one
        # is provided, alongside the originally requested URL. The API does not
        # document that this field is the post-redirect destination, so the
        # caller's URL remains the authoritative safety check.
        if restricted(page_data.get("resolved_url", request.url)):
            return unavailable("This source is unavailable.")
        return SearchResponse(success=True, mode="url", data=page_data,
                              upstream_status=response.status,
                              execution_time=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1214)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--cache_ttl", type=int, default=0)
    args = parser.parse_args()
    ydc_api_key = os.environ.get("YDC_API_KEY")
    if ydc_api_key:
        # Opt-in You.com backend: a single YDC_API_KEY serves both live-web
        # search (POST v1/search) and page extraction (POST v1/extract).
        # Serper + Jina remain the default when YDC_API_KEY is unset.
        config = SearchServerConfig(
            **vars(args),
            search_api_url=os.getenv("SEARCH_API_URL", YOUCOM_SEARCH_URL),
            fetch_api_url=os.getenv("YDC_EXTRACT_URL", YOUCOM_EXTRACT_URL),
            upstream_headers={"Content-Type": "application/json"},
            jina_api_key=None,
        )
        worker = WebSearchServer(config, youcom_api_key=ydc_api_key)
    else:
        config = SearchServerConfig(**vars(args), search_api_url=os.getenv("SEARCH_API_URL", "https://google.serper.dev/search"),
                                    fetch_api_url=os.getenv("JINA_READER_URL", "https://r.jina.ai/"),
                                    upstream_headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
                                    jina_api_key=os.environ["JINA_API_KEY"])
        worker = WebSearchServer(config)
    uvicorn.run(worker.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
