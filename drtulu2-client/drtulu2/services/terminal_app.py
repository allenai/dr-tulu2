"""Configure the published LiteRegistry terminal for DR Tulu 2 documents."""

import os
import socket

from literegistry.services import terminal_server
from pydantic import Field


def create_terminal_app():
    limit = int(os.getenv("TERMINAL_MAX_INPUT_CHARS", 32 * 1024 * 1024))
    if limit < 1:
        raise ValueError("TERMINAL_MAX_INPUT_CHARS must be positive")

    class TerminalRequest(terminal_server.TerminalRequest):
        contents: str = Field(max_length=limit)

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
