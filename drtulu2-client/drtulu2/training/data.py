"""Question loading and runtime prompt rendering."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from drtulu2.task_identity import DatasetIdentity, annotate_dataset_rows

from .rubric_schema import normalize_rubrics
from drtulu2.templates import resolve_resource_path


def _render_prompt(question: str, template_path: str) -> list[dict[str, str]]:
    template = json.loads(resolve_resource_path(template_path).read_text(encoding="utf-8"))
    messages = template.get("chat_template") if isinstance(template, dict) else None
    if not isinstance(messages, list):
        raise ValueError(f"{template_path}: expected chat_template list")
    return [
        {"role": str(message["role"]), "content": str(message["content"]).format(question=question)}
        for message in messages
        if isinstance(message, dict)
        and isinstance(message.get("role"), str)
        and isinstance(message.get("content"), str)
    ]


def _with_runtime_prompts(
    rows: list[dict[str, Any]], template_path: str, dataset_name: str | None = None, *, grouped_rubrics: bool = False
) -> list[dict[str, Any]]:
    if grouped_rubrics:
        DatasetIdentity(rows, require_ids=True)
    for row in annotate_dataset_rows(rows, dataset_name):
        if grouped_rubrics:
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Grouped-rubric tasks require a nonempty bare question")
            rubrics = normalize_rubrics(row.get("rubrics"))
            info = dict(row.get("info") or {})
            if "rubrics" in info and normalize_rubrics(info["rubrics"]) != rubrics:
                raise ValueError("Conflicting rubrics in task info")
            row["info"] = {**info, "rubrics": rubrics}
            row.pop("rubrics")
            row.setdefault("answer", "")
        if isinstance(row.get("prompt"), list) and row["prompt"]:
            continue
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("search-agent task needs prompt or non-empty question")
        row["prompt"] = _render_prompt(question.strip(), template_path)
    return rows


def _load_dataset(
    dataset: str, split: str, template_path: str, dataset_name: str | None = None, *,
    grouped_rubrics: bool = False,
) -> Dataset:
    path = Path(dataset)
    data_dir = os.getenv("DRTULU2_DATA_DIR")
    if data_dir and path.parent == Path("/opt/drtulu2/data"):
        path = (Path(data_dir) / path.name).resolve(strict=True)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        return Dataset.from_list(_with_runtime_prompts(rows, template_path, dataset_name or dataset, grouped_rubrics=grouped_rubrics))
    return Dataset.from_list(
        _with_runtime_prompts(
            list(load_dataset(dataset, split=split)), template_path, dataset_name or dataset,
            grouped_rubrics=grouped_rubrics,
        )
    )
