"""Message access shared by reward functions."""
from __future__ import annotations
from typing import Any


def _message_content(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(getattr(message, "content", "") or "")


def _has_tool_calls(message: Any) -> bool:
    """Return whether an assistant turn invokes a tool rather than answers."""
    if isinstance(message, dict):
        return bool(message.get("tool_calls"))
    return bool(getattr(message, "tool_calls", None))


def _prompt_text(prompt: Any, question: Any) -> str:
    if isinstance(question, str) and question.strip():
        return question.strip()
    if isinstance(prompt, str):
        return prompt.strip()
    if isinstance(prompt, list):
        parts = [
            _message_content(message).strip()
            for message in prompt
            if _message_content(message).strip()
        ]
        return "\n\n".join(parts)
    return str(prompt or "").strip()
