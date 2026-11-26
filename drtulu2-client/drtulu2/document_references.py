"""Rollout-local document aliases for the WebTerminal tool interface."""

import re


class DocumentReferenceError(ValueError):
    """An invalid model-supplied document reference or browse command."""


class DocumentReferences:
    def __init__(self, urls: dict[str, str]):
        self.urls = urls
        self._ids_by_url = {url: reference for reference, url in urls.items()}

    def register(self, url: str) -> str:
        if url not in self._ids_by_url:
            reference = f"doc{len(self.urls) + 1}"
            self.urls[reference] = url
            self._ids_by_url[url] = reference
        return self._ids_by_url[url]

    def resolve_command(self, command: str) -> str:
        # Only rewrite the browse target; regexes and pipeline arguments are literal.
        match = re.fullmatch(r"\s*browse\s+([^\s|]+)(\s*\|[^\r\n]*)?\s*", command)
        if match is None or "\n" in command or "\r" in command:
            raise DocumentReferenceError("Use browse docN, optionally followed by a single-line pipeline.")
        reference = match[1]
        if not re.fullmatch(r"doc[1-9][0-9]*", reference):
            raise DocumentReferenceError("browse requires a document ID from search (for example doc1), not a URL.")
        if reference not in self.urls:
            raise DocumentReferenceError(f"Unknown document ID {reference}. Use an ID returned by search in this rollout.")
        pipeline = match[2].strip()[1:].lstrip() if match[2] else ""
        return f"browse {self.urls[reference]}" + (f" | {pipeline}" if pipeline else "")
