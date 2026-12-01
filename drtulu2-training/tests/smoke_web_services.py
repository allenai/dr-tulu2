"""Exercise training web tools through the gateway. Requires running services."""

import argparse
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(base_url, route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(f"{base_url}/{route}", data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", default="http://127.0.0.1:1212")
    base = parser.parse_args().gateway_url.rstrip("/")
    for attempt in range(60):
        try:
            terminal = request(base, "terminal", {"contents": "first\nsecond\n", "command": "head -n 1"})
            break
        except URLError:
            if attempt == 59:
                raise
            time.sleep(1)
    if not terminal["success"] or terminal["stdout"] != "first\n":
        raise RuntimeError("Terminal returned the wrong line")
    print("Gateway and terminal ready", flush=True)

    large_document = "first\n" + "x" * (3 * 1024 * 1024)
    terminal = request(base, "terminal", {"contents": large_document, "command": "head -n 1"})
    if not terminal["success"] or terminal["stdout"] != "first\n":
        raise RuntimeError("Terminal failed the large-document check")
    print("Terminal accepted a 3 MiB document", flush=True)

    result = request(base, "search", {"mode": "query", "query": "IANA example domains", "num_results": 1})
    if not result["success"] or not result["data"].get("organic"):
        raise RuntimeError(f"Serper query failed (upstream HTTP {result.get('upstream_status')})")
    print("Serper query returned search results", flush=True)

    page = request(base, "search", {"mode": "url", "url": "https://example.com"})
    if not page["success"]:
        raise RuntimeError(f"Jina fetch failed (upstream HTTP {page.get('upstream_status')})")
    content = page["data"]["content"]
    if not any(marker in content.lower() for marker in ("example domain", "documentation examples", "illustrative examples")):
        raise RuntimeError(f"Unexpected example.com response ({len(content)} characters): {content[:160]!r}")
    terminal = request(base, "terminal", {"command": "cat", "contents": content})
    if not terminal["success"] or terminal["stdout"].rstrip() != content.rstrip():
        raise RuntimeError("Fetched page failed the terminal round trip")
    print("Jina page text passed through the terminal", flush=True)


if __name__ == "__main__":
    main()
