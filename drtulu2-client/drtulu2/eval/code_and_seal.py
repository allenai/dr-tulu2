"""SEAL-0 letter judgments and HSCodeComp prefix accuracy."""

import dataclasses
import re
from collections import Counter
from pathlib import Path

from .browsecomp_judge import BrowseCompEvaluator
from .judge_client import JudgeClient


@dataclasses.dataclass
class Result:
    id: str
    judge_result: dict
    judge_metadata: dict


@dataclasses.dataclass
class Summary:
    accuracy: float
    num_correct: int
    num_results: int
    details: dict


class SealEvaluator(BrowseCompEvaluator):
    def __init__(self, reference_source):
        self.reference_source = reference_source
        self.model = "gpt-4o-mini"
        self.client = JudgeClient()
        self.prompt = (Path(__file__).resolve().parents[1] / "prompts/seal0.txt").read_text().strip()
        self.judge_metadata = {"protocol": "seal0", "model": self.model, "max_output_tokens": 4096}

    def close(self):
        self.client.close()

    def evaluate(self, instance, response):
        label = "C"
        receipt = dict(self.judge_metadata)
        if instance.is_completed and response.strip():
            prompt = self.prompt.format(question=instance.question, target=instance.answer, predicted_answer=response)
            text, metadata = self.client.judge(prompt, model=self.model, max_output_tokens=4096)
            label = text.strip()
            receipt.update(metadata, prompt=prompt)
            if label not in {"A", "B", "C"} or metadata["finish_reason"] != "stop":
                raise ValueError(f"Invalid SEAL-0 verdict: {label!r}")
        return Result(instance.id, {"label": label}, receipt)

    def aggregate(self, results):
        counts = Counter(r.judge_result["label"] for r in results)
        return Summary(counts["A"] / len(results), counts["A"], len(results), dict(counts))


class HSCodeEvaluator(BrowseCompEvaluator):
    model = "exact-match"
    judge_metadata = {"protocol": "hscodecomp-exact-match", "version": 2}

    def __init__(self, reference_source):
        self.reference_source = reference_source

    def close(self):
        pass

    def evaluate(self, instance, response):
        if not re.fullmatch(r"[0-9]{10}", instance.answer):
            raise ValueError(f"Invalid HS reference for {instance.id}")
        text = response if instance.is_completed else ""
        code = r"([0-9]{4}\.?[0-9]{2}\.?[0-9]{2}\.?[0-9]{2})"
        boxed = re.findall(r"\\boxed\{\s*" + code + r"\s*\}", text)
        codes = boxed or re.findall(r"(?<!\d)" + code + r"(?!\d)", text)
        predicted = codes[-1].replace(".", "") if codes else ""
        matches = {str(n): predicted[:n] == instance.answer[:n] for n in (2, 4, 6, 8, 10)}
        return Result(instance.id, {"predicted": predicted, "matches": matches}, self.judge_metadata)

    def aggregate(self, results):
        counts = {n: sum(r.judge_result["matches"][n] for r in results) for n in ("2", "4", "6", "8", "10")}
        return Summary(
            counts["10"] / len(results),
            counts["10"],
            len(results),
            {f"acc_{n}": 100 * count / len(results) for n, count in counts.items()},
        )
