"""One grouped LLM call over final answer content and all task rubrics."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import verifiers as vf
from openai import APIConnectionError, APIResponseValidationError, APIStatusError, AsyncOpenAI

from .judge_health import record_judgment, request_status
from .messages import _has_tool_calls, _message_content
from .rubric_schema import (
    PENALTY_CONDITION_PREFIX,
    TOOL_NAME,
    judgment_tool,
    normalize_rubrics,
    parse_judgments,
    rubric_contract,
    score_rubrics,
)
from drtulu2.templates import load_prompt_template, render_chat_template

logger = logging.getLogger(__name__)


class GroupedRubricJudge(vf.Rubric):
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        prompts_path: str | None = None,
        sampling: dict | None = None,
        timeout: float = 240,
        max_retries: int = 3,
        max_concurrent_requests: int = 16,
    ):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("judge_max_retries must be a nonnegative integer")
        if type(max_concurrent_requests) is not int or max_concurrent_requests < 1:
            raise ValueError("judge_max_concurrent_requests must be a positive integer")
        self.request_slots = asyncio.Semaphore(max_concurrent_requests)
        self.contract = rubric_contract(model, prompts_path, sampling)
        self.template = load_prompt_template(prompts_path)
        # Validate the editable prompt before generating any rollouts.
        render_chat_template(self.template, inputs="", output="", indexed_rubrics="")
        self.model, self.base_url = model, base_url
        self.timeout, self.max_retries = timeout, max_retries
        self.client: AsyncOpenAI | None = None
        super().__init__(funcs=[self.judge_answer])

    async def judge_answer(
        self, completion: list[Any], answer: Any, prompt: Any, state: dict[str, Any], question: Any = ""
    ) -> float:
        info = dict(state.get("info") or {})
        trace = {
            "mode": "grouped_rubrics",
            "model": self.model,
            "contract": self.contract,
            "response_extraction": "final-content",
            "score": None,
            "valid": False,
            "invoked": False,
            "status": "pending",
            "stage": "preparation",
        }
        info["judge"], state["info"] = trace, info
        try:
            rubrics = normalize_rubrics(info.get("rubrics"))
            trace["rubrics"] = rubrics
            question = info.get("dataset_identity", {}).get("question") or question
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Grouped judging requires the task's bare question")
            final = completion[-1] if completion else None
            role = final.get("role") if isinstance(final, dict) else getattr(final, "role", None)
            content = _message_content(final) if final is not None else ""
            trajectory = state.get("trajectory") or []
            skipped = None
            if role != "assistant" or _has_tool_calls(final) or not content.strip() or not trajectory:
                skipped = "no_terminal_model_text"
            else:
                last = trajectory[-1]
                response = last.get("response")
                message = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
                finish = (
                    message.get("finish_reason")
                    if isinstance(message, dict)
                    else getattr(message, "finish_reason", None)
                )
                if state.get("error") or state.get("is_truncated") or last.get("is_truncated") or finish != "stop":
                    skipped = "incomplete_rollout"
            if skipped:
                trace.update(
                    skipped=skipped, score=0.0, base_score=0.0, raw_score=0.0,
                    positive_credit=0.0, negative_penalty=0.0,
                    fully_satisfied=False, valid=True, status="skipped"
                )
                return 0.0
            trace["stage"] = "rubrics"
            judgments = await self._judge(question, content, rubrics, trace)
            scores = score_rubrics(rubrics, judgments)
            trace.update(**scores, score=scores["base_score"], valid=True, status="judged")
            return scores["base_score"]
        except asyncio.CancelledError:
            trace["status"] = "cancelled"
            raise
        except Exception as exc:
            # Verifiers turns rubric exceptions into numeric zero; make the placeholder invalid.
            trace.update(
                valid=False,
                score=None,
                status="failed",
                pipeline_failed=True,
                failure_stage=trace["stage"],
                error=f"{type(exc).__name__}: {exc}",
            )
            trace.setdefault("failure_kind", "unexpected")
            logger.warning("Grouped judge failed; excluding reward: %s", trace["error"])
            return 0.0
        finally:
            record_judgment(trace)

    async def _judge(self, question, content, rubrics, trace):
        if self.client is None:
            self.client = AsyncOpenAI(base_url=self.base_url, api_key="EMPTY", timeout=self.timeout, max_retries=0)
        pending = list(range(len(rubrics)))
        completed = {}
        stage = trace["rubrics_stage"] = {"attempts": [], "request_count": 0}
        trace["judgments"] = []
        settings = self.contract["sampling"]
        for attempt in range(self.max_retries + 1):
            indexed = "\n\n".join(
                f"rubric_id: {idx}\nallowed_labels: pass, fail\ncriterion: "
                f"{PENALTY_CONDITION_PREFIX if rubrics[idx]['weight'] < 0 else ''}{rubrics[idx]['text']}"
                for idx in pending
            )
            messages = render_chat_template(self.template, inputs=question, output=content, indexed_rubrics=indexed)
            entry = {"attempt": attempt, "requested_rubric_ids": list(pending), "messages": messages}
            stage["attempts"].append(entry)
            stage["request_count"] += 1
            trace["invoked"] = True
            try:
                queued_at = time.monotonic()
                async with self.request_slots:
                    entry["queue_wait_seconds"] = time.monotonic() - queued_at
                    with request_status() as success:
                        response = await self.client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=settings["temperature"],
                            max_completion_tokens=settings["max_completion_tokens"],
                            tools=[judgment_tool(pending)],
                            tool_choice={"type": "function", "function": {"name": TOOL_NAME}},
                            extra_body={"chat_template_kwargs": {"enable_thinking": settings["enable_thinking"]}},
                        )
                        success()
                entry["response"] = response.model_dump(mode="json")
                if not response.choices:
                    raise ValueError("Judge returned no choices")
                choice = response.choices[0]
                if choice.finish_reason not in ("stop", "tool_calls"):
                    raise ValueError(f"Incomplete judge response: {choice.finish_reason}")
                valid, pending = parse_judgments(choice.message.model_dump(mode="json"), pending)
                completed.update(valid)
                trace["judgments"] = [completed[idx] for idx in sorted(completed)]
                entry["pending_rubric_ids"] = list(pending)
                if not pending:
                    return completed
                entry["error"] = f"Missing or invalid judgments for rubric IDs {pending}"
                entry["failure_kind"] = "parsing"
            except (ValueError, APIResponseValidationError, APIConnectionError, APIStatusError) as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["failure_kind"] = (
                    "transport" if isinstance(exc, (APIConnectionError, APIStatusError)) else "parsing"
                )
                if isinstance(exc, APIStatusError) and exc.status_code not in (408, 429, 500, 502, 503, 504):
                    break
            if attempt < self.max_retries:
                await asyncio.sleep(min(2**attempt, 16))
        trace["failure_kind"] = stage["attempts"][-1]["failure_kind"]
        raise RuntimeError(f"Unresolved rubric IDs {pending}: {stage['attempts'][-1]['error']}")

    @vf.teardown
    async def close_judge_client(self):
        if self.client is not None:
            await self.client.close()
            self.client = None
