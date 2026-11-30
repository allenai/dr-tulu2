import argparse
import dataclasses
import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from dotenv import load_dotenv

from .base import Evaluator
from .judge_client import JudgeClient, answer_schema, parse_answer

load_dotenv()


DATASET_PATH = str(
    Path(__file__).resolve().parents[1]
    / "configs/evaluations/data/text-benchmarks-20261023/hle-verified-gold-text.jsonl"
)
DEFAULT_SPLIT = "test"
DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_REASONING_EFFORT = None
JUDGE_PROMPT = (Path(__file__).resolve().parents[1] / "prompts" / "hle.txt").read_text().rstrip("\n")


@dataclasses.dataclass(frozen=True)
class HLEInstance:
    id: str
    question: str
    answer: str
    row_index: int | None = None
    image: str = ""
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    is_completed: bool = True


@dataclasses.dataclass(frozen=True)
class HLEJudgeResult:
    status: str
    correct: str | None
    is_correct: bool | None
    confidence: int | None
    extracted_final_answer: str | None
    reasoning: str | None
    parse_error: bool
    error: str | None = None
    raw_response: str | None = None
    usage: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True)
class HLEEvalResult:
    id: str
    row_index: int | None
    question: str
    response: str
    graded_response: str
    correct_answer: str
    image: str
    metadata: dict[str, Any]
    judge_prompt: str | None
    judge_response: str | None
    judge_metadata: dict[str, Any]
    judge_result: HLEJudgeResult


@dataclasses.dataclass(frozen=True)
class HLEEvalSummary:
    num_records: int
    judged_records: int
    status_counts: dict[str, int]
    correct_count: int
    accuracy: float | None
    judged_accuracy: float | None
    accuracy_percent: float | None
    accuracy_95ci_half_width_percent: float | None
    calibration_error: float | None
    calibration_error_percent: float | None
    mean_confidence: float | None


def has_image(row: dict[str, Any]) -> bool:
    image = row.get("image")
    return isinstance(image, str) and bool(image.strip())


def calibration_error(confidence: np.ndarray, correct: np.ndarray, beta: int = 100) -> float | None:
    if len(confidence) == 0:
        return None
    idxs = np.argsort(confidence)
    confidence = confidence[idxs]
    correct = correct[idxs]
    bins = [[i * beta, min((i + 1) * beta, len(confidence))] for i in range(max(1, len(confidence) // beta))]
    bins[-1][1] = len(confidence)
    cerr = 0.0
    total = len(confidence)
    for start, end in bins:
        bin_confidence = confidence[start:end]
        bin_correct = correct[start:end]
        if len(bin_confidence) == 0:
            continue
        diff = abs(float(np.nanmean(bin_confidence)) - float(np.nanmean(bin_correct)))
        cerr += len(bin_confidence) / total * diff * diff
    return math.sqrt(cerr)


class HLEEvaluator(Evaluator[HLEInstance, HLEEvalResult, HLEEvalSummary]):
    def __init__(
        self,
        dataset: str = DATASET_PATH,
        split: str = DEFAULT_SPLIT,
        text_only: bool = False,
        model: str = DEFAULT_MODEL,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        max_output_tokens: int = 4096,
        llm_max_retries: int = 1,
    ) -> None:
        self.dataset = dataset
        self.split = split
        self.text_only = text_only
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.llm_max_retries = llm_max_retries
        self.client = JudgeClient(max_retries=llm_max_retries)
        if max_output_tokens < 1 or llm_max_retries < 0:
            raise ValueError("Invalid judge token/retry limit")
        self.judge_metadata = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "llm_max_retries": self.llm_max_retries,
            "api": "chat.completions",
            "protocol": "hle-original-structured",
            "source": "https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py",
            "deviation": "Release judge model with captured text references",
            "prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
            "response_schema": answer_schema(confidence=True),
            "incomplete_policy": "incorrect_without_judge",
            "dataset": self.dataset,
            "split": self.split,
            "text_only": self.text_only,
        }

    def close(self):
        self.client.close()

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--dataset",
            "--reference-source",
            dest="reference_source",
            default=DATASET_PATH,
            help="Local HLE JSONL with id/question/answer fields.",
        )
        parser.add_argument("--split", default=DEFAULT_SPLIT)
        parser.add_argument(
            "--text-only",
            action="store_true",
            help="Skip instances whose image field is non-empty.",
        )
        parser.add_argument(
            "--model",
            default=DEFAULT_MODEL,
            help="OpenAI model used as the HLE answer-equivalence judge.",
        )
        parser.add_argument(
            "--reasoning-effort",
            choices=["none", "low", "medium", "high", "xhigh", "max"],
            default=DEFAULT_REASONING_EFFORT,
            help="Omit for the model default; not all models support every effort.",
        )
        parser.add_argument(
            "--max_output_tokens",
            "--max-output-tokens",
            type=int,
            default=4096,
            help="Maximum judge output tokens (published HLE setting).",
        )
        parser.add_argument(
            "--llm-max-retries",
            type=int,
            default=1,
            help="SDK retries for transient judge failures (published HLE setting).",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "HLEEvaluator":
        return cls(
            dataset=args.reference_source,
            split=args.split,
            text_only=args.text_only,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens,
            llm_max_retries=args.llm_max_retries,
        )

    def prepare_instances(self) -> dict[str, HLEInstance]:
        rows = [json.loads(line) for line in Path(self.dataset).read_text().splitlines() if line.strip()]
        instances: dict[str, HLEInstance] = {}
        for row_index, row in enumerate(rows):
            if self.text_only and has_image(row):
                continue
            example_id = row.get("id")
            if not isinstance(example_id, str) or not example_id.strip():
                example_id = str(row.get("row_index") if isinstance(row.get("row_index"), int) else row_index)
            question = row.get("question")
            answer = row.get("answer")
            if not isinstance(question, str) or not question.strip():
                continue
            if not isinstance(answer, str) or not answer.strip():
                continue
            image = row.get("image")
            metadata = {
                key: value
                for key, value in row.items()
                if key not in {"id", "row_index", "question", "answer", "image"}
            }
            instance = HLEInstance(
                id=example_id,
                row_index=row.get("row_index") if isinstance(row.get("row_index"), int) else row_index,
                question=question,
                answer=answer,
                image=image if isinstance(image, str) else "",
                metadata=metadata,
            )
            instances[example_id] = instance
            row_index_key = str(instance.row_index)
            if row_index_key not in instances:
                instances[row_index_key] = instance
        return instances

    def evaluate(self, instance: HLEInstance, response: str) -> HLEEvalResult:
        judge_prompt = JUDGE_PROMPT.format(
            question=instance.question,
            response=response,
            correct_answer=instance.answer,
        )

        if not instance.is_completed or not response.strip():
            error = "Response incomplete or cannot be parsed" if not instance.is_completed else "Response empty"
            judge_result = HLEJudgeResult(
                status="completed",
                correct="no",
                is_correct=False,
                confidence=100,
                extracted_final_answer="None",
                reasoning=error,
                parse_error=False,
                error=error,
                raw_response=None,
                usage=None,
            )
            return HLEEvalResult(
                id=instance.id,
                row_index=instance.row_index,
                question=instance.question,
                response=response,
                graded_response=response,
                correct_answer=instance.answer,
                image=instance.image,
                metadata=instance.metadata,
                judge_prompt=None,
                judge_response=None,
                judge_metadata=dict(self.judge_metadata),
                judge_result=judge_result,
            )

        judge_response, receipt = self.client.judge(
            judge_prompt,
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            schema=answer_schema(confidence=True),
            reasoning_effort=self.reasoning_effort,
        )
        try:
            if receipt["finish_reason"] != "stop":
                raise ValueError(f"Judge did not finish: {receipt['finish_reason']}")
            parsed = parse_answer(judge_response, confidence=True)
            judge_result = HLEJudgeResult(
                status="completed",
                correct=parsed["correct"],
                is_correct=parsed["correct"] == "yes",
                confidence=parsed["confidence"],
                extracted_final_answer=parsed["extracted_final_answer"],
                reasoning=parsed["reasoning"],
                parse_error=False,
                raw_response=judge_response,
                usage=receipt["usage"],
            )
        except ValueError as exc:
            judge_result = HLEJudgeResult(
                status="parse_error",
                correct=None,
                is_correct=None,
                confidence=None,
                extracted_final_answer=None,
                reasoning=None,
                parse_error=True,
                error=str(exc),
                raw_response=judge_response,
                usage=receipt["usage"],
            )

        return HLEEvalResult(
            id=instance.id,
            row_index=instance.row_index,
            question=instance.question,
            response=response,
            graded_response=response,
            correct_answer=instance.answer,
            image=instance.image,
            metadata=instance.metadata,
            judge_prompt=judge_prompt,
            judge_response=judge_response,
            judge_metadata={**self.judge_metadata, **receipt},
            judge_result=judge_result,
        )

    def aggregate(self, results: Sequence[HLEEvalResult]) -> HLEEvalSummary:
        status_counts = Counter(result.judge_result.status for result in results)
        correct_values: list[float] = []
        confidences: list[float] = []
        for result in results:
            judge_result = result.judge_result
            if judge_result.status != "completed":
                continue
            correct = 1.0 if judge_result.correct == "yes" else 0.0
            correct_values.append(correct)
            if isinstance(judge_result.confidence, (int, float)) and not isinstance(judge_result.confidence, bool):
                confidences.append(max(0.0, min(1.0, float(judge_result.confidence) / 100.0)))
            else:
                confidences.append(1.0)

        n = len(results)
        judged_n = len(correct_values)
        accuracy = (sum(correct_values) / n) if n and judged_n else None
        judged_accuracy = (sum(correct_values) / judged_n) if judged_n else None
        ci_half_width = None
        if n and accuracy is not None:
            ci_half_width = 1.96 * math.sqrt(accuracy * (1 - accuracy) / n)
        cal_error = None
        if judged_n:
            cal_error = calibration_error(np.array(confidences), np.array(correct_values))

        return HLEEvalSummary(
            num_records=n,
            judged_records=judged_n,
            status_counts=dict(status_counts),
            correct_count=int(sum(correct_values)),
            accuracy=accuracy,
            judged_accuracy=judged_accuracy,
            accuracy_percent=None if accuracy is None else round(100 * accuracy, 4),
            accuracy_95ci_half_width_percent=None if ci_half_width is None else round(100 * ci_half_width, 4),
            calibration_error=cal_error,
            calibration_error_percent=None if cal_error is None else round(100 * cal_error, 4),
            mean_confidence=mean(confidences) if confidences else None,
        )
