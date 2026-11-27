"""Dataset and response contracts for the grouped pass/fail rubric judge."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any


from drtulu2.templates import load_prompt_template

TOOL_NAME = "submit_grouped_judgments"

PENALTY_CONDITION_PREFIX = (
    "This is a penalty condition. Return pass ONLY if the described error or bad behavior is present in the response; "
    "return fail if it is absent. Pass here means the penalty applies, not that the response is good. Condition:\n\n"
)


@dataclass(frozen=True)
class RubricSampling:
    temperature: float = 0.0
    enable_thinking: bool = False
    max_completion_tokens: int = 8192

    def __post_init__(self):
        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Rubric judge temperature must be finite and nonnegative")
        if type(self.enable_thinking) is not bool:
            raise ValueError("Rubric judge enable_thinking must be a boolean")
        if type(self.max_completion_tokens) is not int or self.max_completion_tokens < 1:
            raise ValueError("Rubric judge max_completion_tokens must be a positive integer")


def normalize_rubrics(value: Any) -> list[dict]:
    """Strings have equal weight; objects carry a finite nonzero signed weight."""
    if not isinstance(value, list) or not value:
        raise ValueError("Every grouped-rubric task needs a nonempty rubrics list")
    result = []
    for idx, item in enumerate(value):
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict) or set(item) - {"text", "weight", "rubric_id"}:
            raise ValueError(f"Invalid rubric at index {idx}; expected text and optional weight")
        text, weight = item.get("text"), item.get("weight", 1.0)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Rubric {idx} needs nonempty text")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight == 0:
            raise ValueError(f"Rubric {idx} needs a finite nonzero weight")
        if "rubric_id" in item and (type(item["rubric_id"]) is not int or item["rubric_id"] != idx):
            raise ValueError("rubric_id must equal its zero-based position in the complete rubric list")
        result.append({"rubric_id": idx, "text": text.strip(), "weight": float(weight)})
    if not any(item["weight"] > 0 for item in result):
        raise ValueError("Rubrics require at least one positive weight for normalization")
    if not math.isfinite(sum(abs(item["weight"]) for item in result)):
        raise ValueError("Total absolute rubric weight must be finite")
    return result


def judgment_tool(indices: list[int]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Submit exactly one pass/fail judgment for each requested rubric.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["judgments"],
                "properties": {
                    "judgments": {
                        "type": "array",
                        "minItems": len(indices),
                        "maxItems": len(indices),
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["rubric_id", "label", "feedback"],
                            "properties": {
                                "rubric_id": {"type": "integer", "enum": indices},
                                "label": {"type": "string", "enum": ["pass", "fail"]},
                                "feedback": {"type": "string", "minLength": 1},
                            },
                        },
                    }
                },
            },
        },
    }


def parse_judgments(message: dict, indices: list[int]) -> tuple[dict[int, dict], list[int]]:
    """Keep complete individual judgments; duplicates must be retried, never last-wins."""
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("type") != "function":
        raise ValueError("Grouped judge must return exactly one function call")
    function = calls[0]["function"]
    if function.get("name") != TOOL_NAME:
        raise ValueError(f"Grouped judge must call {TOOL_NAME}")
    payload = json.loads(function["arguments"])
    if not isinstance(payload, dict) or set(payload) != {"judgments"} or not isinstance(payload["judgments"], list):
        raise ValueError("Expected an object containing a judgments list")
    expected, seen, duplicates, completed = set(indices), set(), set(), {}
    for item in payload["judgments"]:
        if not isinstance(item, dict):
            continue
        idx = item.get("rubric_id")
        if type(idx) is not int or idx not in expected:
            continue
        if idx in seen:
            duplicates.add(idx)
        seen.add(idx)
        if (
            set(item) == {"rubric_id", "label", "feedback"}
            and item["label"] in ("pass", "fail")
            and isinstance(item["feedback"], str)
            and item["feedback"].strip()
        ):
            completed[idx] = item
    for idx in duplicates:
        completed.pop(idx, None)
    return completed, sorted(expected - completed.keys())


def score_rubrics(rubrics: list[dict], judgments: dict[int, dict]) -> dict:
    if set(judgments) != {r["rubric_id"] for r in rubrics}:
        raise ValueError("Cannot score an incomplete set of rubric judgments")
    positive_weight = sum(r["weight"] for r in rubrics if r["weight"] > 0)
    if positive_weight <= 0:
        raise ValueError("Rubrics require positive weight for normalization")
    passed = [r["weight"] for r in rubrics if judgments[r["rubric_id"]]["label"] == "pass"]
    credit = sum(w for w in passed if w > 0)
    penalty = -sum(w for w in passed if w < 0)
    raw_score = credit - penalty
    return {
        "raw_score": raw_score,
        "positive_weight": positive_weight,
        "positive_credit": credit / positive_weight,
        "negative_penalty": penalty / positive_weight,
        "base_score": raw_score / positive_weight,
        "fully_satisfied": all(
            judgments[r["rubric_id"]]["label"] == ("pass" if r["weight"] > 0 else "fail") for r in rubrics
        ),
    }


def weighted_score(rubrics: list[dict], judgments: dict[int, dict]) -> float:
    return score_rubrics(rubrics, judgments)["base_score"]


def rubric_contract(model: str, prompts_path: str | None = None, sampling: dict | None = None) -> dict:
    template = load_prompt_template(prompts_path)
    return {
        "mode": "grouped_rubrics",
        "version": 2,
        "model": model,
        "response_extraction": "final-content",
        "criteria": "all",
        "scoring": "signed_sum_over_positive_weight",
        "negative_criterion_prefix_sha256": hashlib.sha256(PENALTY_CONDITION_PREFIX.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(json.dumps(template, sort_keys=True).encode()).hexdigest(),
        "sampling": asdict(RubricSampling(**(sampling or {}))),
    }
