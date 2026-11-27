"""Two-stage training reward and BrowseComp validation via a registered vLLM judge."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import verifiers as vf
from openai import APIConnectionError, APIResponseValidationError, APIStatusError, AsyncOpenAI
from transformers import AutoTokenizer

from drtulu2.templates import resolve_resource_path

from .judge_health import record_judgment, request_status
from .messages import _has_tool_calls, _message_content, _prompt_text
from .protocol import (
    apply_browsecomp_format_gates,
    format_reference_answer,
    intermediate_qwen_reasoning_format_error,
    parse_browsecomp_judge_response,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _tokenizer(model: str):
    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def rollout_truncated(state: Mapping[str, Any]) -> bool:
    """Whether the final model turn was cut off by a token, context or turn limit instead of finishing."""
    if state.get("is_truncated"):
        return True
    trajectory = state.get("trajectory") or []
    if not trajectory:
        return False
    last = trajectory[-1]
    if last.get("is_truncated"):
        return True
    return _get(_get(last.get("response"), "message"), "finish_reason") != "stop"


class BrowseCompJudgeRubric(vf.Rubric):
    """Preserve Open Instruct's judge semantics while using Prime-RL trajectories."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        policy_model: str,
        mode: str = "extract_then_judge",
        timeout: float = 240,
        max_retries: int = 5,
        seed: int = 42,
        prompts_path: str,
        missing_final_answer_penalty: float = 0.0,
        format_error_penalty: float = 0.0,
    ) -> None:
        if mode not in {"extract_then_judge", "browsecomp"}:
            raise ValueError(f"Unsupported BrowseComp judge mode: {mode}")
        if max_retries < 1:
            raise ValueError("judge_max_retries must be positive")
        for name, value in (("missing_final_answer_penalty", missing_final_answer_penalty),
                            ("format_error_penalty", format_error_penalty)):
            if not math.isfinite(value) or value > 0:
                raise ValueError(f"{name} must be finite and non-positive")
        if mode != "extract_then_judge" and (missing_final_answer_penalty or format_error_penalty):
            raise ValueError("Failure penalties are only supported for training judgments")
        self.missing_final_answer_penalty = missing_final_answer_penalty
        self.format_error_penalty = format_error_penalty
        self.model = model
        self.base_url = base_url
        self.policy_model = policy_model
        self.mode = mode
        self.timeout = timeout
        self.max_retries = max_retries
        self.seed = seed
        self.client: AsyncOpenAI | None = None
        self.prompts = json.loads(resolve_resource_path(prompts_path).read_text())
        super().__init__(funcs=[self.judge_answer])

    def _raw_turn(self, step: Mapping[str, Any]) -> str:
        tokens = step.get("tokens") or _get(_get(step.get("response"), "message"), "tokens")
        ids = _get(tokens, "completion_ids")
        if ids is None:
            raise RuntimeError("BrowseComp judging requires the actual generated token IDs")
        return _tokenizer(self.policy_model).decode(ids, skip_special_tokens=False)

    @staticmethod
    def _parse_extraction(content: str) -> str:
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1]
        matches = re.findall(r"<extracted_answer>(.*?)</extracted_answer>", content, re.I | re.S)
        if not matches:
            raise ValueError("Extractor returned no complete extracted_answer tag")
        answer = matches[-1].strip()
        return "" if answer.casefold() == "none" else answer

    @staticmethod
    def _parse_verdict(content: str) -> float:
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1]
        match = re.fullmatch(
            r"<explanation>(.*?)</explanation>\s*<judgement>(.*?)</judgement>",
            content.strip(), re.I | re.S,
        )
        verdict = re.search(r"\b(yes|no)\b", match.group(2), re.I) if match else None
        if verdict is None:
            raise ValueError("Judge returned an invalid structured judgement")
        return float(verdict.group(1).casefold() == "yes")

    async def _completion_when_available(self, args: dict[str, Any], stage_trace: dict[str, Any]) -> Any:
        """Bound transport retries; exhausted requests become invalid judgments."""
        failures = 0
        while failures < 3:
            try:
                stage_trace["request_count"] = stage_trace.get("request_count", 0) + 1
                response = await self.client.chat.completions.create(**args)
            except (APIConnectionError, APIStatusError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise
                failures += 1
                now = time.time()
                availability = stage_trace.setdefault("availability", {"failures": 0, "first_error_at": now})
                availability["failures"] += 1
                availability["last_error_at"] = now
                availability["last_error"] = f"{type(exc).__name__}: {exc}"
                delay = min(30, 2 ** min(failures, 5))
                if failures == 1 or failures % 10 == 0:
                    logger.warning("Judge %s unavailable; retrying in %ss without assigning a reward (%s)",
                                   self.model, delay, type(exc).__name__)
                # Preserve the prompt, seed, and token budget. A transport failure
                # is not one of the semantic parse attempts in the judge ladder.
                if failures == 3:
                    raise
                await asyncio.sleep(delay)
                continue
            if failures:
                stage_trace["availability"]["recovered_at"] = time.time()
            return response

    async def _stage(self, prompt: str, stage: str, trace: dict[str, Any]) -> Any:
        trace["stage"] = stage
        if self.client is None:
            self.client = AsyncOpenAI(
                base_url=self.base_url, api_key="EMPTY", max_retries=0, timeout=self.timeout,
            )
        attempts: list[dict[str, Any]] = []
        trace[stage] = {"prompt": prompt, "attempts": attempts}
        # The reference validation grader makes one request; training has an
        # independent five-attempt ladder for each of extraction and verdict.
        count = 1 if self.mode == "browsecomp" else self.max_retries
        for attempt in range(count):
            budget = 1024 * (1 if attempt < 2 else 2 ** (attempt - 1))
            args: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5,
                "max_completion_tokens": budget,
                "extra_body": {
                    "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            }
            if self.mode != "browsecomp":
                args["seed"] = self.seed + attempt
            entry = {"attempt": attempt, "max_completion_tokens": budget, "seed": args.get("seed")}
            attempts.append(entry)
            try:
                trace["invoked"] = True
                with request_status() as success:
                    response = await self._completion_when_available(args, trace[stage])
                    success()
                if not response.choices:
                    raise ValueError("Judge returned no choices")
                message = response.choices[0].message
                content = message.content
                entry["content"] = content
                entry["reasoning"] = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
                entry["finish_reason"] = response.choices[0].finish_reason
                if not isinstance(content, str):
                    raise ValueError("Judge returned no text content")
                if stage == "extraction":
                    result = self._parse_extraction(content)
                elif stage == "verdict":
                    result = self._parse_verdict(content)
                else:
                    parsed = parse_browsecomp_judge_response(content)
                    entry["parse_error"] = parsed.parse_error
                    if parsed.parse_error or parsed.correct is None:
                        raise ValueError(f"Invalid validation judgement: {parsed.parse_error}")
                    result = float(parsed.correct)
                entry["result"] = result
                return result
            except (ValueError, APIResponseValidationError, APIConnectionError, APIStatusError) as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["failure_kind"] = "transport" if isinstance(exc, (APIConnectionError, APIStatusError)) else "parsing"
                if isinstance(exc, (APIConnectionError, APIStatusError)):
                    break
                if attempt < count - 1:
                    await asyncio.sleep(2 ** attempt)
        trace["score"] = None
        trace["valid"] = False
        trace["pipeline_failed"] = True
        trace["failure_stage"] = stage
        trace["failure_kind"] = attempts[-1]["failure_kind"]
        trace["error"] = attempts[-1]["error"]
        trace["status"] = "failed"
        return None

    async def judge_answer(
        self, completion: list[Any], answer: Any, prompt: Any,
        state: dict[str, Any], question: Any = "",
    ) -> float:
        trace: dict[str, Any] = {
            "mode": self.mode, "model": self.model, "score": None, "valid": False,
            "invoked": False, "status": "pending", "stage": "preparation",
            "response_extraction": "final-content",
        }
        info = dict(state.get("info") or {})
        info["judge"] = trace
        state["info"] = info
        try:
            score = await self._judge_answer(completion, answer, prompt, state, question, trace)
            if score is not None:
                if self.missing_final_answer_penalty or self.format_error_penalty:
                    missing_final_output = (
                        not completion or _has_tool_calls(completion[-1])
                        or not _message_content(completion[-1]).strip()
                    )
                    missing_penalty = self.missing_final_answer_penalty if missing_final_output else 0.0
                    format_penalty = self.format_error_penalty if str(trace.get("skipped", "")).startswith("format:") else 0.0
                    # Overlapping missing-output and format failures receive one penalty.
                    penalty = min(missing_penalty, format_penalty)
                    trace.update(base_score=float(score), failure_penalty=penalty)
                    score += penalty
                trace.update(score=float(score), valid=True, status="skipped" if trace.get("skipped") else "judged")
            return float(score or 0.0)
        except asyncio.CancelledError:
            trace["status"] = "cancelled"
            raise
        except Exception as exc:
            # The legacy rubric converts exceptions to numeric zero. Keep that
            # placeholder invalid so it cannot become a training label.
            trace.update(
                score=None, valid=False, status="failed", pipeline_failed=True,
                failure_stage=trace["stage"], failure_kind="unexpected",
                error=f"{type(exc).__name__}: {exc}",
            )
            logger.exception("Judge pipeline failed at %s; excluding reward", trace["stage"])
            return 0.0
        finally:
            record_judgment(trace)

    async def _judge_answer(self, completion, answer, prompt, state, question, trace) -> float | None:
        trajectory = state.get("trajectory") or []
        if not completion or _get(completion[-1], "role") != "assistant" or _has_tool_calls(completion[-1]) or not trajectory:
            trace["skipped"] = "no_terminal_model_text"
            return 0.0
        last = trajectory[-1]
        if state.get("error") or rollout_truncated(state):
            trace["skipped"] = "incomplete_rollout"
            return 0.0
        terminal = self._raw_turn(last)
        trace["terminal_model_text"] = terminal
        if not terminal.strip():
            trace["skipped"] = "no_terminal_model_text"
            return 0.0
        question_text = _prompt_text(prompt, question)
        if self.mode == "extract_then_judge":
            reason, _ = apply_browsecomp_format_gates(terminal)
            if reason:
                trace["skipped"] = f"format:{reason}"
                return 0.0
            for step in trajectory[:-1]:
                if step.get("extras", {}).get("compaction"):
                    continue
                reason = intermediate_qwen_reasoning_format_error(self._raw_turn(step))
                if reason:
                    trace["skipped"] = f"format:trajectory:{reason}"
                    return 0.0
        final_content = _message_content(completion[-1])
        if not final_content.strip():
            trace["skipped"] = "no_terminal_model_text"
            return 0.0
        if self.mode == "extract_then_judge":
            extraction_prompt = self.prompts["BROWSECOMP_ANSWER_EXTRACTION_PROMPT"].format(
                question=question_text, response=final_content,
            )
            extracted = await self._stage(extraction_prompt, "extraction", trace)
            if not extracted:
                trace["skipped"] = "extraction:failed" if extracted is None else "extraction:no_final_answer"
                return None if extracted is None else 0.0
            judge_prompt = self.prompts["BROWSECOMP_EXTRACTED_ANSWER_CORRECTNESS_JUDGE_PROMPT"].format(
                question=question_text, correct_answer=format_reference_answer(answer), response=extracted,
            )
            score = await self._stage(judge_prompt, "verdict", trace)
        else:
            # Validation applies no training format gates, but only grades the
            # parsed final answer. Raw tokens remain available in the trace.
            judge_prompt = self.prompts["GRADER_TEMPLATE"].format(
                question=question_text, correct_answer=format_reference_answer(answer), response=final_content,
            )
            score = await self._stage(judge_prompt, "validation", trace)
        return None if score is None else float(score)

    @vf.teardown
    async def close_judge_client(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None
