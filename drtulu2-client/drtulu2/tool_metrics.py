"""Portable tool outcome and final-turn metrics shared by search environments."""

import asyncio
import re
from collections.abc import Mapping

TOOL_FAILURE_CATEGORIES = (
    "invalid_reference", "command", "fetch", "input_limit", "output_limit",
    "timeout", "service", "execution", "unknown",
)


def tool_failure_category(result=None, error=None):
    error_type = getattr(error, "error_type", None) if error is not None else (
        result.get("error_type") if isinstance(result, Mapping) else None
    )
    if isinstance(result, Mapping) and result.get("invalid_document_reference"):
        return "invalid_reference"
    if error_type in TOOL_FAILURE_CATEGORIES:
        return error_type
    if error_type in {"command_validation", "invalid_request"}:
        return "command"
    if error_type == "command_unavailable":
        return "service"
    if error is not None:
        if isinstance(error, asyncio.TimeoutError) or isinstance(error.__cause__, asyncio.TimeoutError):
            return "timeout"
        if isinstance(error, (TypeError, ValueError)):
            return "command"
        status = getattr(error, "status", None)
        if status is None:
            # LiteRegistry 0.1.2 puts the HTTP status in the exception message.
            match = re.match(r"^[^:\n]+ failed with HTTP (\d{3}) at ", str(error))
            if match:
                status = int(match.group(1))
        if status in {408, 504}:
            return "timeout"
        if status in {400, 422}:
            return "command"
        return "service" if status != 413 else "unknown"
    return "unknown"


def retrieval_metric(tool, field):
    async def metric(state, **kwargs):
        return state.get("info", {}).get("tool_outcomes", {}).get(tool, {}).get(field, 0)

    metric.__name__ = f"{tool}_retrieval_{field}"
    return metric


async def terminal_turn_tokens(completion, state, **kwargs):
    if not completion or completion[-1].role != "assistant" or completion[-1].tool_calls:
        return 0
    trajectory = state.get("trajectory") or []
    return len((trajectory[-1].get("tokens") or {}).get("completion_ids", [])) if trajectory else 0

