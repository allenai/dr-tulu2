"""Launch DR Tulu 2 services, then exercise search, page reads, and terminal HTTP calls."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(port, route, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(f"http://127.0.0.1:{port}/{route}", data=data,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=["native", "beaker", "docker", "apptainer"],
                        help="Launch from the active Python environment or use a container launcher.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--expected-documents", type=int, default=100195)
    args = parser.parse_args()
    if (args.corpus or args.index) and args.runtime not in {"native", "beaker"}:
        parser.error("Custom corpus and index paths require native mode")
    bcp = args.repo / "corpus/browsecomp-plus"
    corpus, index = (args.corpus or bcp / "corpus.jsonl").resolve(), (args.index or bcp / "bm25").resolve()
    port = int(os.getenv("SERVICE_PORT", "1214"))
    if not corpus.is_file() or not index.is_dir():
        parser.error("Expected corpus/browsecomp-plus/{corpus.jsonl,bm25}")
    processes = []
    try:
        if args.runtime in {"native", "beaker"}:
            env = dict(os.environ, DRTULU2_CORPUS=str(corpus), DRTULU2_INDEX=str(index),
                       DRTULU2_SERVICE_PORT=str(port))
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "drtulu2.services.bm25_server:create_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(port)], cwd=args.repo / "drtulu2-client", env=env))
        else:
            launcher = args.repo / "drtulu2-client" / f"launch_services_{args.runtime}.sh"
            processes.append(subprocess.Popen([launcher, corpus, index]))
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("A service or launcher exited before readiness")
            try:
                documents = request(port, "health")["documents"]
                break
            except (URLError, TimeoutError):
                time.sleep(2)
        else:
            raise TimeoutError("Services did not become ready within 15 minutes")
        if documents != args.expected_documents:
            raise RuntimeError(f"Expected {args.expected_documents} documents, got {documents}")
        organic = request(port, "search", {"mode": "query", "query": "astronomy", "num_results": 1})["data"]["organic"]
        if len(organic) != 1 or not organic[0]["snippet"]:
            raise RuntimeError("Expected one search hit with a snippet")
        url = organic[0]["url"]
        page = request(port, "search", {"mode": "url", "url": url})["data"]
        if page["url"] != url or not page["content"].strip():
            raise RuntimeError("URL lookup failed to return the hit's page")
        result = request(port, "terminal", {"command": "head -n 1", "contents": "first\nsecond\n"})
        if not result["success"] or result["stdout"] != "first\n":
            raise RuntimeError(f"Unexpected terminal response: {result}")
        print(json.dumps(dict(status="passed", runtime=args.runtime, documents=documents,
                              hit_url=url, page_chars=len(page["content"]), terminal_stdout=result["stdout"])), flush=True)
    finally:
        for child in processes:
            child.terminate()
        for child in processes:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
