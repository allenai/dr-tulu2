import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from fastapi.testclient import TestClient

from drtulu2.services.bm25_server import create_app


class BM25DomainsTest(TestCase):
    def test_blocked_documents_are_hidden_from_search_and_fetch(self):
        urls = ["https://huggingface.co/datasets/x", "https://CDN.HF.CO./x",
                "https://nothuggingface.co/x", "https://en.wikipedia.org/x"]
        hits = [(str(i), 4 - i) for i in range(4)]
        with TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "docs.jsonl"
            corpus.write_text("".join(json.dumps(dict(id=i, url=url, text="stored Markdown"))
                                      + "\n" for (i, _), url in zip(hits, urls)))
            searcher = Mock()
            searcher.search.side_effect = lambda query, limit: hits[:limit]
            with TestClient(create_app(corpus, searcher=searcher)) as client:
                result = client.post("/search", json=dict(mode="query", query="test", num_results=2))
                self.assertEqual([row["url"] for row in result.json()["data"]["organic"]], urls[2:])
                for url in urls[:2]:
                    self.assertEqual(client.post("/get_content", json={"url": url}).status_code, 404)
                    self.assertEqual(client.post("/search", json={"mode": "url", "url": url}).status_code, 404)
                response = client.post("/get_content", json={"url": urls[2]})
                self.assertEqual(response.json()["content"], "stored Markdown")
