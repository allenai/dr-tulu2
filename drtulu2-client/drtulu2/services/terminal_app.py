"""Configure the published LiteRegistry terminal for DR Tulu 2 documents."""

import os
import re
import socket

from literegistry.services import terminal_server
from pydantic import Field


_BaseTerminalRequest = terminal_server.TerminalRequest


# LiteRegistry 1.0.63 restores these characters after splitting pipeline stages.
_QUOTED_CONTROLS = {
    "|": terminal_server._QUOTED_PIPE_SENTINEL,
    "<": terminal_server._QUOTED_LESS_THAN_SENTINEL,
    ">": terminal_server._QUOTED_GREATER_THAN_SENTINEL,
    ";": terminal_server._QUOTED_SEMICOLON_SENTINEL,
}


def _protect_command_arguments(command: str) -> str:
    if "\x00" in command:
        raise terminal_server.PipelineValidationError("null bytes are not permitted in a pipeline")
    if any(marker in command for marker in _QUOTED_CONTROLS.values()):
        raise terminal_server.PipelineValidationError("pipeline contains a reserved character")

    result = []
    quote = None
    escaped = False
    for char in command:
        if escaped:
            result.append(_QUOTED_CONTROLS.get(char, char))
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
        elif char in {"'", '"'}:
            if quote is None:
                quote = char
            elif quote == char:
                quote = None
        elif quote is not None:
            char = _QUOTED_CONTROLS.get(char, char)
        result.append(char)
    return "".join(result)


def _validate_head_tail(command: str, args: list[str]) -> None:
    if not args:
        return
    if len(args) == 1 and re.fullmatch(r"(?:-[0-9]+|-[nc][+-]?[0-9]+|--(?:lines|bytes)=[+-]?[0-9]+)", args[0]):
        return
    if len(args) == 2 and args[0] in {"-n", "--lines", "-c", "--bytes"} and re.fullmatch(r"[+-]?[0-9]+", args[1]):
        return
    raise terminal_server.PipelineValidationError(f"{command} only supports line or byte counts with stdin")


def create_terminal_app():
    limit = int(os.getenv("TERMINAL_MAX_INPUT_CHARS", 32 * 1024 * 1024))
    if limit < 1:
        raise ValueError("TERMINAL_MAX_INPUT_CHARS must be positive")

    class TerminalRequest(_BaseTerminalRequest):
        contents: str = Field(max_length=limit)

    # The pinned upstream server looks up these hooks when handling a request.
    terminal_server._protect_quoted_metacharacters = _protect_command_arguments
    terminal_server._validate_head_tail = _validate_head_tail
    terminal_server.TerminalRequest = TerminalRequest
    config = terminal_server.TerminalServerConfig(
        port=int(os.getenv("DRTULU2_SERVICE_PORT", "8000")),
        registry=os.getenv("DRTULU2_TERMINAL_REGISTRY", "sqlite:///tmp/terminal-registry.sqlite3"),
    )
    server = terminal_server.TerminalPipelineServer(config)
    if os.getenv("DRTULU2_ADVERTISE_CONTAINER_IP") == "1":
        server.url = f"http://{socket.gethostbyname(socket.gethostname())}"
    return server.app
