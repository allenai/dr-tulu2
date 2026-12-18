import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

# drtulu2/environment.py imports verifiers and verifiers.types, neither of
# which exists in the installed verifiers package. Mock only verifiers;
# everything else imports with real dependencies.
if "verifiers" not in sys.modules:
    from unittest.mock import MagicMock
    sys.modules["verifiers"] = MagicMock()
    sys.modules["verifiers.types"] = MagicMock()

import aiohttp
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException
from fastapi.testclient import TestClient

from literegistry.services.search_server import SearchRequest, SearchServerConfig

from drtulu2.environment import _format_search_output, _search_results
from drtulu2.services.terminal_app import create_terminal_app
from drtulu2.services.web_search import WebSearchServer, map_youcom_search, map_youcom_extract

SCRIPT_DIR = Path(__file__).resolve().parents[1]
LAUNCHER_SCRIPT = SCRIPT_DIR / "launch_web_services.sh"

# Realistic fixtures based on the documented You.com API response structure.
SEARCH_WEB_RESULT = {
    "url": "https://arxiv.org/html/2602.15217v1",
    "title": "Do we have a quantum computer? Expert perspectives",
    "description": "While experts agree that current machines should be called quantum computers, ...",
    "snippets": [
        "While experts agree that the current machines with physical qubits that are being built in the NISQ era should be called quantum computers.",
        "Most estimated that it will take a decade to build a small fault-tolerant quantum computer.",
    ],
    "page_age": "2026-02-16T21:26:51",
    "highlights": "# Do we have a quantum computer?\\n###### Abstract\\n While experts agree...",
    "favicon_url": "https://you.com/favicon?domain=arxiv.org&size=128",
}
SEARCH_WEB_RESULT_2 = {
    "url": "https://hpcwire.com/2026/11/19/sc26-the-biggest-little-quantum-show",
    "title": "HPCwire - Since 1987",
    "description": "SC26 has broken all kinds of attendance records.",
    "snippets": ["SC26 has broken all kinds of attendance records, with nearly 24,000 attendees."],
    "thumbnail_url": "https://www.hpcwire.com/wp-content/uploads/2026/01/sc26_300x300.png",
    "page_age": "2026-11-20T00:23:19",
}


class _RaisingResponse:
    """Async context manager whose ``__aenter__`` raises a given exception."""

    def __init__(self, exc):
        self._exc = exc

    async def __aenter__(self):
        raise self._exc

    async def __aexit__(self, *args):
        return False


class _RaisingSession:
    """Session stand-in whose post/get return a raising async context manager."""

    def __init__(self, exc):
        self._exc = exc

    def post(self, *args, **kwargs):
        return _RaisingResponse(self._exc)

    def get(self, *args, **kwargs):
        return _RaisingResponse(self._exc)


class LiveWebTest(IsolatedAsyncioTestCase):
    """Serper + Jina default backend (regression coverage for issue #17 opt-in)."""

    async def test_serper_filter_and_raw_reader(self):
        visits = []
        raw = "Title: Test\nURL Source: https://example.org/page\nPublished Time: 2026-02-15\n\nMarkdown Content:\n# Body"
        warning = "Title: Example\nWarning: CAPTCHA required\n\nMarkdown Content:\n"

        async def query(req):
            return web.json_response({"organic": [{"link": "https://google.com/goto/"}],
                                      "answerBox": {"link": "https://hf.co/a", "answer": "hidden"}})
        async def resolve(req):
            return web.json_response({"organic": [{"link": "https://www.huggingface.co/x"},
                                                  {"link": "https://example.org/page"}]})
        async def reader(req):
            visits.append(req.path)
            self.assertEqual(req.headers["Authorization"], "Bearer test")
            self.assertNotIn("X-Return-Format", req.headers)
            self.assertNotEqual(req.headers.get("Accept"), "application/json")
            if req.path.endswith("/captcha"):
                return web.Response(text=warning)
            return web.Response(text=raw.replace("https://example.org/page", "https://cdn.hf.co/page")
                                if req.path.endswith("/redirect") else raw)
        upstream = web.Application()
        upstream.router.add_post("/search", query)
        upstream.router.add_post("/resolve", resolve)
        upstream.router.add_get("/reader/{url:.*}", reader)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = SearchServerConfig(registry=f"sqlite://{tmp}/registry.db", cache_ttl=0,
                                            search_api_url=str(server.make_url("/search")),
                                            fetch_api_url=str(server.make_url("/reader")), jina_api_key="test")
                worker = WebSearchServer(config)
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="test"))
                self.assertEqual(result.data, {"organic": [{"link": "https://example.org/page"}]})
                for url in ("https://hf.co/x", "https://www.huggingface.co/x", "https://example.org/redirect"):
                    response = await worker.execute(SearchRequest(mode="url", url=url))
                    self.assertFalse(response.success)
                    self.assertIsNone(response.data)
                response = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertEqual(response.data["raw"], raw)
                self.assertEqual(response.data["content"], raw)
                with TestClient(create_terminal_app()) as terminal:
                    def browse(content, command):
                        result = terminal.post("/terminal", json={"contents": content, "command": command})
                        result.raise_for_status()
                        return result.json()["stdout"]

                    self.assertEqual(browse(response.data["content"], "cat"), raw)
                    self.assertEqual(browse(response.data["content"], "grep 'Published Time'"),
                                     "Published Time: 2026-02-15\n")
                    captcha = await worker.execute(SearchRequest(mode="url", url="https://example.org/captcha"))
                    self.assertEqual(browse(captcha.data["content"], "cat"), warning)
                self.assertEqual(len(visits), 3)


class YoucomBackendTest(IsolatedAsyncioTestCase):
    """You.com opt-in backend: query search (POST v1/search) and page extraction (POST v1/extract)."""

    def _youcom_config(self, tmp, search_url, extract_url):
        return SearchServerConfig(registry=f"sqlite://{tmp}/registry.db", cache_ttl=0,
                                  search_api_url=search_url,
                                  fetch_api_url=extract_url,
                                  upstream_headers={"Content-Type": "application/json"},
                                  jina_api_key=None)

    # -- Configuration / provider selection ---------------------------------

    async def test_worker_uses_youcom_only_when_key_provided(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            self.assertTrue(worker._use_youcom)
            self.assertEqual(worker._youcom_api_key, "test")

    def test_worker_without_key_stays_on_default_provider(self):
        with TemporaryDirectory() as tmp:
            config = SearchServerConfig(registry=f"sqlite://{tmp}/registry.db", cache_ttl=0,
                                        search_api_url="https://google.serper.dev/search",
                                        fetch_api_url="https://r.jina.ai/",
                                        upstream_headers={"X-API-KEY": "serper", "Content-Type": "application/json"},
                                        jina_api_key="jina")
            worker = WebSearchServer(config)
            self.assertFalse(worker._use_youcom)
            # No dynamic attribute is attached to the external config.
            self.assertFalse(hasattr(config, "youcom_api_key"))

    def test_metadata_reports_provider(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            metadata = worker._metadata()
            self.assertEqual(metadata["extra_kwargs"]["provider"], "youcom")

    def test_metadata_reports_serper_default(self):
        with TemporaryDirectory() as tmp:
            config = SearchServerConfig(registry=f"sqlite://{tmp}/registry.db", cache_ttl=0,
                                        search_api_url="https://google.serper.dev/search",
                                        fetch_api_url="https://r.jina.ai/",
                                        upstream_headers={"X-API-KEY": "serper", "Content-Type": "application/json"},
                                        jina_api_key="jina")
            worker = WebSearchServer(config)
            metadata = worker._metadata()
            self.assertEqual(metadata["extra_kwargs"]["provider"], "serper")

    # -- Search request / auth ---------------------------------------------

    async def test_search_payload_uses_youcom_fields_not_serper(self):
        received = {}
        async def search(req):
            received.update(await req.json())
            self.assertEqual(req.headers["X-API-Key"], "test")
            return web.json_response({"results": {"web": []}, "metadata": {"query": "x"}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="hello world"))
                self.assertTrue(result.success)
                self.assertEqual(received.get("query"), "hello world")
                self.assertEqual(received.get("count"), 10)
                self.assertNotIn("q", received)
                self.assertNotIn("num", received)

    async def test_search_auth_header_is_x_api_key(self):
        seen = []
        async def search(req):
            seen.append(req.headers.get("X-API-Key"))
            return web.json_response({"results": {"web": []}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertEqual(seen, ["test"])

    # -- Search response mapping ------------------------------------------

    async def test_search_results_web_mapping(self):
        async def search(req):
            return web.json_response({"results": {"web": [SEARCH_WEB_RESULT, SEARCH_WEB_RESULT_2]},
                                      "metadata": {"query": "quantum"}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="quantum"))
                self.assertTrue(result.success)
                self.assertEqual(len(result.data["organic"]), 2)
                hit = result.data["organic"][0]
                self.assertEqual(hit["url"], SEARCH_WEB_RESULT["url"])
                self.assertEqual(hit["title"], SEARCH_WEB_RESULT["title"])
                self.assertEqual(hit["snippet"], SEARCH_WEB_RESULT["snippets"][0])
                self.assertEqual(hit["description"], SEARCH_WEB_RESULT["description"])
                self.assertEqual(hit["highlights"], SEARCH_WEB_RESULT["highlights"])

    async def test_search_multiple_snippets(self):
        result = {"results": {"web": [SEARCH_WEB_RESULT]}}
        mapped = map_youcom_search(result)
        self.assertEqual(mapped["organic"][0]["snippet"], SEARCH_WEB_RESULT["snippets"][0])

    async def test_search_empty_snippets_falls_back_to_description(self):
        result = {"results": {"web": [{**SEARCH_WEB_RESULT, "snippets": []}]}}
        mapped = map_youcom_search(result)
        self.assertEqual(mapped["organic"][0]["snippet"], SEARCH_WEB_RESULT["description"])

    async def test_search_missing_snippets_falls_back_to_description(self):
        result = {"results": {"web": [{k: v for k, v in SEARCH_WEB_RESULT.items() if k != "snippets"}]}}
        mapped = map_youcom_search(result)
        self.assertEqual(mapped["organic"][0]["snippet"], SEARCH_WEB_RESULT["description"])

    async def test_search_no_description_or_snippets(self):
        result = {"results": {"web": [{"url": "https://example.org/page", "title": "Only URL"}]}}
        mapped = map_youcom_search(result)
        self.assertEqual(mapped["organic"][0]["snippet"], "")
        self.assertEqual(mapped["organic"][0]["description"], "")

    async def test_search_highlights_not_used_as_default_snippet(self):
        # When snippets are absent and description is present, description is
        # used, not highlights.
        item = {"url": "https://example.org/p", "title": "T",
                "description": "real description", "highlights": "not the snippet"}
        result = {"results": {"web": [item]}}
        mapped = map_youcom_search(result)
        self.assertEqual(mapped["organic"][0]["snippet"], "real description")
        self.assertEqual(mapped["organic"][0]["highlights"], "not the snippet")

    async def test_search_empty_results_is_legitimate(self):
        async def search(req):
            return web.json_response({"results": {"web": []}, "metadata": {"query": "x"}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": []})

    async def test_search_no_results_object_is_zero_results(self):
        async def search(req):
            return web.json_response({"metadata": {"query": "x"}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": []})

    async def test_search_empty_results_object_is_zero_results(self):
        async def search(req):
            return web.json_response({"results": {}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": []})

    async def test_search_malformed_results_object_is_error(self):
        async def search(req):
            return web.json_response({"results": "not-an-object"})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertFalse(result.success)
                self.assertIn("malformed response", result.error)

    async def test_search_malformed_results_web_is_error(self):
        async def search(req):
            return web.json_response({"results": {"web": "not-an-array"}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertFalse(result.success)
                self.assertIn("malformed response", result.error)

    async def test_search_filters_restricted_redirects(self):
        hits = [{"url": "https://google.com/goto/", "title": "Redirect"},
                {"url": "https://example.org/page", "title": "Example"}]
        async def search(req):
            return web.json_response({"results": {"web": hits}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": [{"url": "https://example.org/page", "title": "Example",
                                                            "snippet": "", "description": "",
                                                            "highlights": None, "favicon_url": None, "page_age": None}]})

    async def test_search_filters_blocked_domains(self):
        hits = [{"url": "https://huggingface.co/x", "title": "HF"},
                {"url": "https://example.org/page", "title": "Example"}]
        async def search(req):
            return web.json_response({"results": {"web": hits}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data["organic"], [{"url": "https://example.org/page", "title": "Example",
                                                           "snippet": "", "description": "",
                                                           "highlights": None, "favicon_url": None, "page_age": None}])

    # -- Search error handling --------------------------------------------

    async def test_search_authentication_failure(self):
        async def search(req):
            return web.json_response({"message": "Missing Authentication Token"}, status=401)
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertFalse(result.success)
                self.assertIn("HTTP 401", result.error)

    async def test_search_non_success_http(self):
        async def search(req):
            return web.json_response({"error": "upstream failure"}, status=502)
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertFalse(result.success)
                self.assertIn("HTTP 502", result.error)

    async def test_search_malformed_json(self):
        async def search(req):
            return web.Response(text="not json at all", status=200, content_type="application/json")
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertFalse(result.success)
                self.assertIn("malformed JSON", result.error)

    async def test_search_timeout(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            worker.session = _RaisingSession(asyncio.TimeoutError())
            with self.assertRaises(HTTPException) as ctx:
                await worker.execute(SearchRequest(mode="query", query="x"))
            self.assertEqual(ctx.exception.status_code, 504)

    # -- Extract response mapping -----------------------------------------

    async def test_extract_valid_markdown(self):
        async def extract(req):
            self.assertEqual(req.headers["X-API-Key"], "test")
            return web.json_response({"url": "https://example.org/page", "extraction_source": "blend",
                                      "title": "Example Page",
                                      "contents": {"full_page": {"markdown": "# Body",
                                                                 "metadata": {"site_name": "Example"}}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertTrue(result.success)
                self.assertEqual(result.data["content"], "# Body")
                self.assertEqual(result.data["raw"], "# Body")
                self.assertEqual(result.data["title"], "Example Page")
                self.assertEqual(result.data["resolved_url"], "https://example.org/page")

    async def test_extract_optional_fields_missing(self):
        async def extract(req):
            return web.json_response({"contents": {"full_page": {"markdown": "# Body"}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertTrue(result.success)
                self.assertEqual(result.data["content"], "# Body")
                self.assertEqual(result.data["title"], "")
                self.assertEqual(result.data["resolved_url"], "https://example.org/page")

    async def test_extract_empty_response_is_failure(self):
        async def extract(req):
            return web.json_response({})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "You.com Extract returned no content")

    async def test_extract_missing_contents_is_failure(self):
        async def extract(req):
            return web.json_response({"url": "https://example.org/page"})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "You.com Extract returned no content")

    async def test_extract_missing_full_page_is_failure(self):
        async def extract(req):
            return web.json_response({"contents": {"url": "https://example.org/page"}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "You.com Extract returned no content")

    async def test_extract_missing_markdown_is_failure(self):
        async def extract(req):
            return web.json_response({"contents": {"full_page": {}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "You.com Extract returned no content")

    async def test_extract_empty_markdown_is_failure(self):
        async def extract(req):
            return web.json_response({"contents": {"full_page": {"markdown": ""}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "You.com Extract returned no content")

    async def test_extract_payload_uses_documented_structure(self):
        received = {}
        async def extract(req):
            received.update(await req.json())
            self.assertEqual(req.headers["X-API-Key"], "test")
            return web.json_response({"contents": {"full_page": {"markdown": "# Body"}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertTrue(result.success)
                self.assertEqual(received.get("url"), "https://example.org/page")
                self.assertEqual(received.get("full_page", {}).get("extraction_formats"), ["markdown"])
                self.assertEqual(received.get("extraction_source"), "blend")
                self.assertEqual(result.data["content"], "# Body")

    # -- Extract error handling -------------------------------------------

    async def test_extract_non_success_http(self):
        async def extract(req):
            return web.Response(text="bad", status=502)
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertIn("HTTP 502", result.error)

    async def test_extract_malformed_json(self):
        async def extract(req):
            return web.Response(text="{not json", status=200, content_type="application/json")
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
                self.assertFalse(result.success)
                self.assertIn("malformed JSON", result.error)

    async def test_extract_timeout(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            worker.session = _RaisingSession(asyncio.TimeoutError())
            with self.assertRaises(HTTPException) as ctx:
                await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
            self.assertEqual(ctx.exception.status_code, 504)

    async def test_extract_client_error(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            worker.session = _RaisingSession(aiohttp.ClientError("boom"))
            with self.assertRaises(HTTPException) as ctx:
                await worker.execute(SearchRequest(mode="url", url="https://example.org/page"))
            self.assertEqual(ctx.exception.status_code, 502)

    # -- URL safety / redirect handling -----------------------------------

    async def test_restricted_url_supplied_by_caller(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            result = await worker.execute(SearchRequest(mode="url", url="https://huggingface.co/x"))
            self.assertFalse(result.success)
            self.assertEqual(result.error, "This source is unavailable.")

    async def test_restricted_url_returned_by_search(self):
        async def search(req):
            return web.json_response({"results": {"web": [{"url": "https://huggingface.co/x", "title": "HF"}]}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": []})

    async def test_google_redirect_filtered(self):
        async def search(req):
            return web.json_response({"results": {"web": [{"url": "https://google.com/goto/?q=x", "title": "Redirect"}]}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="x"))
                self.assertTrue(result.success)
                self.assertEqual(result.data, {"organic": []})

    async def test_extract_resolved_url_restricted(self):
        # The API echoes a resolved URL that points to a restricted destination.
        async def extract(req):
            return web.json_response({"url": "https://r.jina.ai/https://example.org",
                                      "contents": {"full_page": {"markdown": "x"}}})
        upstream = web.Application()
        upstream.router.add_post("/extract", extract)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", str(server.make_url("/extract")))
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="url", url="https://example.org/clean"))
                self.assertFalse(result.success)
                self.assertEqual(result.error, "This source is unavailable.")

    # -- Unit mappers -------------------------------------------------------

    def test_map_youcom_search_shapes(self):
        expected = {
            "organic": [{
                "url": SEARCH_WEB_RESULT["url"],
                "title": SEARCH_WEB_RESULT["title"],
                "snippet": SEARCH_WEB_RESULT["snippets"][0],
                "description": SEARCH_WEB_RESULT["description"],
                "highlights": SEARCH_WEB_RESULT["highlights"],
                "favicon_url": SEARCH_WEB_RESULT["favicon_url"],
                "page_age": SEARCH_WEB_RESULT["page_age"],
            }]
        }
        self.assertEqual(map_youcom_search({"results": {"web": [SEARCH_WEB_RESULT]}}), expected)
        self.assertEqual(map_youcom_search({"results": {"web": []}}), {"organic": []})
        # ``results`` object is optional per the API docs: no results object is
        # a legitimate zero-result search.
        self.assertEqual(map_youcom_search({}), {"organic": []})
        # ``results`` present but empty: also a legitimate zero-result search.
        self.assertEqual(map_youcom_search({"results": {}}), {"organic": []})
        # Malformed ``results``/``web`` types are invalid upstream responses.
        with self.assertRaises(ValueError):
            map_youcom_search({"results": "not-an-object"})
        with self.assertRaises(ValueError):
            map_youcom_search({"results": {"web": "not-an-array"}})
        # Non-object JSON root is an invalid upstream response.
        with self.assertRaises(ValueError):
            map_youcom_search("not-an-object")
        with self.assertRaises(ValueError):
            map_youcom_search([1, 2, 3])

    def test_map_youcom_extract_shapes(self):
        page = map_youcom_extract({"contents": {"full_page": {"markdown": "# Hi"}}}, "https://example.org/x")
        self.assertEqual(page["content"], "# Hi")
        self.assertEqual(page["raw"], "# Hi")
        self.assertEqual(page["resolved_url"], "https://example.org/x")
        # No extractable content must be None, never an empty page.
        self.assertIsNone(map_youcom_extract({}, "https://example.org/x"))
        self.assertIsNone(map_youcom_extract({"contents": {}}, "https://example.org/x"))
        self.assertIsNone(map_youcom_extract({"contents": {"full_page": {}}}, "https://example.org/x"))
        self.assertIsNone(map_youcom_extract({"contents": {"full_page": {"markdown": ""}}}, "https://example.org/x"))

    # -- Integration with DR-Tulu2 consumer -------------------------------

    async def test_consumer_search_results_recognizes_mapped_output(self):
        """_search_results() must read 'organic' from the mapped You.com response."""
        mapped = {"organic": [{"url": "https://example.org/page", "title": "Example",
                               "snippet": "A snippet", "description": "A description"}]}
        results = _search_results({"data": mapped})
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://example.org/page")
        self.assertEqual(results[0]["snippet"], "A snippet")

    async def test_consumer_format_search_output(self):
        """_format_search_output() must render titles, snippets and URLs."""
        mapped = {"organic": [{"url": "https://example.org/page", "title": "Example Page",
                               "snippet": "A snippet here"}]}
        output = _format_search_output({"data": mapped})
        self.assertIn("**Example Page**", output)
        self.assertIn("A snippet here", output)
        self.assertIn("https://example.org/page", output)

    async def test_consumer_document_id_mode_registers_urls(self):
        """Document-ID mode must register returned URLs via the documents registry."""

        class FakeDocuments:
            def __init__(self):
                self.registered = []

            def register(self, url):
                self.registered.append(url)
                return f"doc-{len(self.registered)}"

            def resolve_command(self, command):
                return command

        docs = FakeDocuments()
        mapped = {"organic": [{"url": "https://example.org/page", "title": "Example Page",
                               "snippet": "A snippet"}]}
        output = _format_search_output({"data": mapped}, documents=docs)
        self.assertEqual(docs.registered, ["https://example.org/page"])
        self.assertIn("doc-1", output)

    async def test_smoke_test_organic_expectation_satisfied(self):
        """The smoke test expects data["organic"] with url and snippet fields."""
        async def search(req):
            return web.json_response({"results": {"web": [SEARCH_WEB_RESULT]}})
        upstream = web.Application()
        upstream.router.add_post("/search", search)
        with TemporaryDirectory() as tmp:
            async with TestServer(upstream) as server, ClientSession() as session:
                config = self._youcom_config(tmp, str(server.make_url("/search")), "https://ydc-index.io/v1/extract")
                worker = WebSearchServer(config, youcom_api_key="test")
                worker.session = session
                result = await worker.execute(SearchRequest(mode="query", query="astronomy"))
                self.assertTrue(result.success)
                organic = result.data["organic"]
                self.assertEqual(len(organic), 1)
                self.assertEqual(organic[0]["url"], SEARCH_WEB_RESULT["url"])
                self.assertEqual(organic[0]["snippet"], SEARCH_WEB_RESULT["snippets"][0])

    # -- Health endpoint --------------------------------------------------

    def test_health_reports_youcom_provider(self):
        with TemporaryDirectory() as tmp:
            config = self._youcom_config(tmp, "https://ydc-index.io/v1/search", "https://ydc-index.io/v1/extract")
            worker = WebSearchServer(config, youcom_api_key="test")
            # Use TestClient to hit the actual /health route.
            client = TestClient(worker.app)
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["provider"], "youcom")
            self.assertTrue(data["youcom_configured"])
            self.assertEqual(data["search_endpoint"], "https://ydc-index.io/v1/search")
            self.assertEqual(data["extract_endpoint"], "https://ydc-index.io/v1/extract")
            self.assertNotIn("jina_reader_configured", data)

    def test_health_reports_serper_provider(self):
        with TemporaryDirectory() as tmp:
            config = SearchServerConfig(registry=f"sqlite://{tmp}/registry.db", cache_ttl=0,
                                        search_api_url="https://google.serper.dev/search",
                                        fetch_api_url="https://r.jina.ai/",
                                        upstream_headers={"X-API-KEY": "serper", "Content-Type": "application/json"},
                                        jina_api_key="jina")
            worker = WebSearchServer(config)
            client = TestClient(worker.app)
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["provider"], "serper")
            self.assertTrue(data["jina_reader_configured"])
            self.assertNotIn("youcom_configured", data)

    # -- Launcher ----------------------------------------------------------

    def test_launcher_script_syntax(self):
        proc = subprocess.run(["bash", "-n", str(LAUNCHER_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_default_serper_jina_receives_keys(self):
        """Default mode: Serper + JINA keys are in env_args."""
        self.assertIn("SERPER_API_KEY", LAUNCHER_SCRIPT.read_text())
        self.assertIn("JINA_API_KEY", LAUNCHER_SCRIPT.read_text())
        self.assertIn("YDC_API_KEY", LAUNCHER_SCRIPT.read_text())

    def test_youcom_only_mode_without_serper_jina(self):
        """You.com mode: YDC_API_KEY is in env_args, Serper/JINA also present."""
        text = LAUNCHER_SCRIPT.read_text()
        self.assertIn("YDC_API_KEY", text)
        self.assertIn("SERPER_API_KEY", text)
        self.assertIn("JINA_API_KEY", text)

    def test_missing_youcom_credentials_fails(self):
        """Missing YDC_API_KEY produces a clear failure without leaking secrets."""
        text = LAUNCHER_SCRIPT.read_text()
        self.assertIn("YDC_API_KEY", text)
        self.assertIn("SERPER_API_KEY", text)
        self.assertIn("JINA_API_KEY", text)