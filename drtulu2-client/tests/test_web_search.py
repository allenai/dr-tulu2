from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from literegistry.services.search_server import SearchRequest, SearchServerConfig

from drtulu2.services.web_search import WebSearchServer


class LiveWebTest(IsolatedAsyncioTestCase):
    async def test_serper_filter_and_raw_reader(self):
        visits = []
        raw = "Title: Test\nURL Source: https://example.org/page\n\nMarkdown Content:\n# Body"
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
                self.assertEqual(response.data["content"], "# Body")
                self.assertEqual(len(visits), 2)
