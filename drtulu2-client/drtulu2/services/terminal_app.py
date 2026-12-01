"""Configure the published LiteRegistry terminal for DR Tulu 2 documents."""

import os
import socket

from literegistry.services import terminal_server
from pydantic import Field, field_validator


_BaseTerminalRequest = terminal_server.TerminalRequest


def _preserve_regex_pipes(command: str) -> str:
    """Keep a BRE backslash-pipe intact through LiteRegistry 1.0.63 tokenization."""
    result = []
    quote = None
    chars = iter(command)
    for char in chars:
        result.append(char)
        if char == "\\" and quote != "'":
            escaped = next(chars, "")
            if quote == '"' and escaped == "|":
                # shlex decodes the doubled backslash to one. LiteRegistry can
                # then recognize the following pipe as part of the quoted arg.
                result.append("\\")
            result.append(escaped)
        elif quote is None and char in ("'", '"'):
            quote = char
        elif char == quote:
            quote = None
    return "".join(result)


def create_terminal_app():
    limit = int(os.getenv("TERMINAL_MAX_INPUT_CHARS", 32 * 1024 * 1024))
    if limit < 1:
        raise ValueError("TERMINAL_MAX_INPUT_CHARS must be positive")

    class TerminalRequest(_BaseTerminalRequest):
        contents: str = Field(max_length=limit)

        @field_validator("command")
        @classmethod
        def preserve_regex_pipes(cls, command: str) -> str:
            return _preserve_regex_pipes(command)

    # LiteRegistry 1.0.63 binds this module-level model when it creates the route.
    terminal_server.TerminalRequest = TerminalRequest
    config = terminal_server.TerminalServerConfig(
        port=int(os.getenv("DRTULU2_SERVICE_PORT", "8000")),
        registry=os.getenv("DRTULU2_TERMINAL_REGISTRY", "sqlite:///tmp/terminal-registry.sqlite3"),
    )
    server = terminal_server.TerminalPipelineServer(config)
    if os.getenv("DRTULU2_ADVERTISE_CONTAINER_IP") == "1":
        server.url = f"http://{socket.gethostbyname(socket.gethostname())}"
    return server.app
