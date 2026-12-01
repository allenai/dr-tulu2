"""Verify document identity and byte-offset lookups across converted Parquet shards."""

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from drtulu2.services.bm25_server import Corpus
from drtulu2.services.build_hf_indexes import write_collection


class CorpusConversionTest(unittest.TestCase):
    def test_serves_original_ids_urls_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = root / "parquet"
            shards.mkdir()
            rows = [
                {"id": 0, "url": "https://example.org/zero", "contents": "Étoile\n第二行"},
                {"id": 11, "url": "https://example.org/eleven", "contents": "Another document"},
                {"id": 52, "url": "https://example.org/end", "contents": "Last document"},
            ]
            pq.write_table(pa.Table.from_pylist(rows[:2]), shards / "first.parquet")
            pq.write_table(pa.Table.from_pylist(rows[2:]), shards / "second.parquet")
            self.assertEqual(write_collection(shards, root), len(rows))
            corpus = Corpus(root / "corpus.sqlite")
            for row in rows:
                doc = corpus.by_id[str(row["id"])]
                self.assertEqual(doc.text, row["contents"])
                self.assertEqual(corpus.get_by_url(row["url"]), doc)
