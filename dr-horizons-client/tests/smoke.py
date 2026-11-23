"""Launch DR-Horizons services, then exercise search, page reads, and terminal HTTP calls."""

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
    parser.add_argument("runtime", choices=["beaker", "docker", "apptainer"],
                        help="Use beaker inside the built service image, or test a public launcher on its host.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    bcp = args.repo / "corpus/browsecomp-plus"
    corpus, index = bcp / "corpus.jsonl", bcp / "bm25"
    port = int(os.getenv("SERVICE_PORT", "1214"))
    if not corpus.is_file() or not index.is_dir():
        parser.error("Expected corpus/browsecomp-plus/{corpus.jsonl,bm25}")
    processes = []
    try:
        if args.runtime == "beaker":
            env = dict(os.environ, DR_HORIZONS_CORPUS=str(corpus), DR_HORIZONS_INDEX=str(index),
                       DR_HORIZONS_SERVICE_PORT=str(port))
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "dr_horizons.services.bm25_server:create_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(port)], cwd=args.repo / "dr-horizons-client", env=env))
        else:
            launcher = args.repo / "dr-horizons-client" / f"launch_services_{args.runtime}.sh"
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
        if documents != 100195:
            raise RuntimeError(f"Expected the 100195-document BCP corpus, got {documents}")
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
