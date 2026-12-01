"""BrowseComp judging protocol copied from Open Instruct.

Source revisions and prompt hashes are recorded in the experiment reference.json.
Keep the extraction, format gates, and validation parser faithful to that source.
"""


from __future__ import annotations


import dataclasses
import json
import re
from typing import Any


FUNCTION_CALL_MARKERS = (
    "<tool_call",
    "</tool_call",
    "<function",
    "</function",
    "<parameter",
    "</parameter",
    "<tool_response",
    "</tool_response",
)


TOOL_CALL_BLOCK_PATTERN = re.compile(r"<tool_call\b[^>]*>.*?</tool_call\s*>", re.IGNORECASE | re.DOTALL)


FUNCTION_CALL_BLOCK_PATTERN = re.compile(
    r"<function(?:\s*=\s*[^>]+|\b[^>]*)>.*?</function\s*>", re.IGNORECASE | re.DOTALL
)


def format_reference_answer(label: Any) -> str:
    if isinstance(label, str):
        return label
    return json.dumps(label, ensure_ascii=False)


def _extract_post_reasoning_response(terminal_response: str) -> tuple[str | None, str]:
    """Apply the reasoning/function-call gates shared by BrowseComp verifiers."""
    think_close_count = terminal_response.count("</think>")
    if think_close_count != 1:
        return f"think_close_count:{think_close_count}", ""
    if "<think>" in terminal_response:
        return "opening_think_tag", ""
    response = terminal_response.split("</think>", 1)[1].strip()
    if response.endswith("<|im_end|>"):
        response = response[: -len("<|im_end|>")].strip()
    if not response:
        return "empty_answer", ""
    lowered = response.lower()
    for marker in FUNCTION_CALL_MARKERS:
        if marker in lowered:
            return f"function_call_marker:{marker}", ""
    return None, response


def intermediate_qwen_reasoning_format_error(output_text: str) -> str | None:
    """Validate the reasoning boundary of one non-terminal Qwen model turn.

    The Qwen 3.5 chat template opens ``<think>`` in the generation prompt. The
    model must close that block exactly once, must not generate another opening
    tag, and must transition directly from reasoning to one or more tool calls.
    Ordinary assistant content before, between, or after complete tool-call
    blocks is the channel-mixing failure that inference serializes as an
    intermediate ``content`` message.
    """
    think_close_count = output_text.count("</think>")
    if think_close_count != 1:
        return f"think_close_count:{think_close_count}"
    if "<think>" in output_text:
        return "opening_think_tag"

    post_reasoning = output_text.split("</think>", 1)[1]
    stripped_post_reasoning = post_reasoning.rstrip()
    if stripped_post_reasoning.endswith("<|im_end|>"):
        post_reasoning = stripped_post_reasoning[: -len("<|im_end|>")]
    lowered = post_reasoning.lower()
    marker_positions = [position for marker in ("<tool_call", "<function") if (position := lowered.find(marker)) >= 0]
    if not marker_positions:
        return "missing_tool_call_after_reasoning"
    if post_reasoning[: min(marker_positions)].strip():
        return "content_before_tool_call"

    stripped_post_reasoning = post_reasoning.lstrip()
    if stripped_post_reasoning.lower().startswith("<tool_call"):
        block_pattern = TOOL_CALL_BLOCK_PATTERN
    else:
        block_pattern = FUNCTION_CALL_BLOCK_PATTERN
    complete_blocks = list(block_pattern.finditer(post_reasoning))
    if not complete_blocks:
        # Preserve the tool loop's existing malformed-call feedback and repair
        # behavior. This gate only constrains content around complete calls.
        return None

    previous_end = 0
    for block in complete_blocks:
        if post_reasoning[previous_end : block.start()].strip():
            return "content_between_tool_calls"
        previous_end = block.end()
    if post_reasoning[previous_end:].strip():
        return "content_after_tool_call"
    return None


def apply_browsecomp_format_gates(terminal_response: str) -> tuple[str | None, str]:
    """Return the LLM-judge format failure or its post-reasoning response."""
    return _extract_post_reasoning_response(terminal_response)


@dataclasses.dataclass(frozen=True)
class BrowseCompJudgeResult:
    extracted_final_answer: str | None
    reasoning: str | None
    correct: bool | None
    parse_error: bool
    error: str | None = None


def parse_browsecomp_judge_response(judge_response: str) -> BrowseCompJudgeResult:
    extracted_final_answer = None
    reasoning = None
    correct = None
    parse_error = False

    if not judge_response:
        return BrowseCompJudgeResult(
            extracted_final_answer=extracted_final_answer,
            reasoning=reasoning,
            correct=correct,
            parse_error=True,
        )

    answer_match = re.search(
        r"\*\*extracted_final_answer:\*\*\s*(.*?)(?=\n|$)",
        judge_response,
        re.IGNORECASE | re.DOTALL,
    )
    if not answer_match:
        answer_match = re.search(
            r"\*\*extracted_final_answer\*\*:\s*(.*?)(?=\n|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
    if not answer_match:
        answer_match = re.search(
            r"extracted_final_answer:\s*(.*?)(?=\n|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
    if answer_match:
        extracted_final_answer = answer_match.group(1).strip()

    reasoning_match = re.search(
        r"\*\*reasoning:\*\*\s*(.*?)(?=\n\*\*correct:\*\*|\n\*\*correct\*\*:|\ncorrect:|$)",
        judge_response,
        re.IGNORECASE | re.DOTALL,
    )
    if not reasoning_match:
        reasoning_match = re.search(
            r"\*\*reasoning\*\*:\s*(.*?)(?=\n\*\*correct:\*\*|\n\*\*correct\*\*:|\ncorrect:|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
    if not reasoning_match:
        reasoning_match = re.search(
            r"reasoning:\s*(.*?)(?=\ncorrect:|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()

    correct_match = re.search(
        r"\*\*correct:\*\*\s*(yes|no)",
        judge_response,
        re.IGNORECASE,
    )
    if not correct_match:
        correct_match = re.search(
            r"\*\*correct\*\*:\s*(yes|no)",
            judge_response,
            re.IGNORECASE,
        )
    if not correct_match:
        correct_match = re.search(
            r"correct:\s*(yes|no)",
            judge_response,
            re.IGNORECASE,
        )
    if correct_match:
        correct = correct_match.group(1).lower() == "yes"

    if correct is None:
        parse_error = True

    return BrowseCompJudgeResult(
        extracted_final_answer=extracted_final_answer,
        reasoning=reasoning,
        correct=correct,
        parse_error=parse_error,
    )
