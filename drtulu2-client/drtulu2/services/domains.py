from urllib.parse import urlsplit


BLOCKED_DOMAINS = ("huggingface.co", "hf.co")


def blocked_url(url: str) -> bool:
    address = url if "://" in url or url.startswith("//") else "//" + url
    try:
        host = (urlsplit(address).hostname or "").lower().rstrip(".")
    except ValueError:
        return True
    return any(host == domain or host.endswith("." + domain) for domain in BLOCKED_DOMAINS)
