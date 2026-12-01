"""Check that every training terminal registered in Redis is reachable."""
import asyncio
import os
from urllib.error import URLError

from literegistry import RegistryClient, get_kvstore
from smoke_web_services import request


async def main():
    expected = int(os.getenv("TERMINAL_REPLICAS", "32"))
    deadline = asyncio.get_running_loop().time() + 180
    async with RegistryClient(get_kvstore(os.environ["REGISTRY_PATH"])) as registry:
        while True:
            urls = set(await registry.get_all("terminal", force=True))
            if len(urls) == expected:
                try:
                    for i, url in enumerate(sorted(urls)):
                        line = f"worker {i}\n"
                        result = request(url, "terminal", {"command": "head -n 1", "contents": line + "extra\n"})
                        assert result["success"] and result["stdout"] == line, (url, result)
                    break
                except URLError:
                    pass
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError(f"Expected {expected} reachable workers, discovered {sorted(urls)}")
            await asyncio.sleep(1)
    print(f"Verified {expected} distinct registered terminal endpoints with real requests", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
