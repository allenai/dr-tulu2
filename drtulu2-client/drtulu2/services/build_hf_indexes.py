"""Build BM25 indexes and URL lookups from the published DR Tulu 2 Parquet corpora."""

import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from drtulu2.services.build_index import index_collection

# Pin both the source revision and its document count so a partial Hub cache cannot pass.
RELEASES = {
    "web": ("98caa5bc7fae296311f11fa51efb276f165d313c", 258477),
    "finance": ("c87067e53aa28cf144c90dd0bb33a18b4ed88137", 3939),
    "science": ("5a5bbd634c7976f0ffed8f308df9f98177d8068e", 13501),
}


def write_collection(parquet_dir: Path, output: Path) -> int:
    documents = output / "documents"
    documents.mkdir()
    count = 0
    with closing(sqlite3.connect(output / "corpus.sqlite")) as db, db:
        db.execute("CREATE TABLE docs (id TEXT PRIMARY KEY, shard TEXT, offset INTEGER, length INTEGER, url TEXT)")
        for source in sorted(parquet_dir.glob("*.parquet")):
            shard = documents / (source.stem + ".jsonl")
            relative_shard = str(shard.relative_to(output))
            print(f"Converting {source.name}", flush=True)
            with pq.ParquetFile(source) as parquet, shard.open("wb") as stream:
                for batch in parquet.iter_batches(batch_size=128, columns=["id", "url", "contents"]):
                    locations = []
                    for row in batch.to_pylist():
                        if row["id"] is None or not row["url"] or not row["contents"]:
                            raise ValueError(f"Missing ID, URL, or contents in {source.name} at document {count + 1}")
                        row["id"] = str(row["id"])
                        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                        locations.append((row["id"], relative_shard, stream.tell(), len(line), row["url"]))
                        stream.write(line)
                        count += 1
                    db.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?)", locations)
    return count


def build(name: str, destination: Path, threads: int):
    repo = f"allenai/dr-tulu2-{name}"
    revision, expected_count = RELEASES[name]
    snapshot = Path(snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns="corpus/*.parquet"))
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as tmp:
        # Publish all three artifacts together only after Lucene's document count matches.
        staged = Path(tmp) / name
        staged.mkdir()
        count = write_collection(snapshot / "corpus", staged)
        if count != expected_count:
            raise ValueError(f"Expected {expected_count} documents in {repo}@{revision}, found {count}")
        print(f"Indexing {count} documents for {name}", flush=True)
        index_collection(staged / "documents", staged / "bm25", threads, count)
        staged.rename(destination)
    print(f"Built {destination} from {repo}@{revision} ({count} documents)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*RELEASES, "all"])
    parser.add_argument("output", type=Path, help="Parent directory for web/, finance/, or science/")
    parser.add_argument("--threads", type=int, default=4, help="Lucene indexing threads")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    names = list(RELEASES) if args.dataset == "all" else [args.dataset]
    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (args.output / name).exists():
            parser.error(f"{args.output / name} already exists. Choose a new directory or build one missing dataset.")
    for name in names:
        build(name, args.output / name, args.threads)


if __name__ == "__main__":
    main()
