"""Dataset identity checks shared by trajectory writers and CPU-only readers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def normalize_question_id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError(f"Dataset question IDs must be nonempty strings or integers: {value!r}")
    return str(value)


def task_question_id(task: Mapping[str, Any]) -> str | None:
    """Read the canonical question ID, accepting the historical dataset_id alias."""
    current, old = task.get("question_id"), task.get("dataset_id")
    if current is not None and old is not None and normalize_question_id(current) != normalize_question_id(old):
        raise ValueError("Conflicting task identity fields: question_id and dataset_id")
    value = current if current is not None else old
    return normalize_question_id(value) if value is not None else None


def annotate_dataset_rows(rows: list[dict], dataset: str | None = None) -> list[dict]:
    """Carry stable question provenance through the legacy environment's info field."""
    DatasetIdentity(rows)
    for row in rows:
        info = row.get("info") or {}
        if isinstance(info, str):
            info = json.loads(info)
        if not isinstance(info, dict):
            raise ValueError("Task info must be a JSON object")
        identity = {}
        if dataset is not None:
            identity["dataset"] = dataset
        if "id" in row:
            identity["question_id"] = normalize_question_id(row["id"])
        if isinstance(row.get("question"), str) and row["question"].strip():
            identity["question"] = row["question"]
        if identity:
            if "dataset_identity" in info and info["dataset_identity"] != identity:
                raise ValueError("Conflicting dataset identity in task info")
            row["info"] = {**info, "dataset_identity": identity}
    return rows


def prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(str(m.get("content") or "") for m in prompt if isinstance(m, dict))
    return ""


def preserve_task_identity(record: dict) -> dict:
    """Restore task fields carried in info by the legacy wire bridge."""
    identity = record.get("info", {}).get("dataset_identity")
    if identity is None:
        return record
    if not isinstance(identity, Mapping):
        raise ValueError("Expected info.dataset_identity to be an object")
    task = record["task"]["data"]
    qid = task_question_id(identity)
    if task_question_id(task) is not None and qid is not None and task_question_id(task) != qid:
        raise ValueError("Conflicting task identity field: question_id")
    if qid is not None:
        task["question_id"] = qid
    for key in ("dataset", "question"):
        if identity.get(key) is None:
            continue
        value = identity[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Task {key} must be nonempty text")
        if key in task and task[key] != value:
            raise ValueError(f"Conflicting task identity field: {key}")
        task[key] = value
    return record


class DatasetIdentity:
    """Resolve saved tasks by stable ID, falling back to idx only for old records."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], *, require_ids: bool = False):
        self.rows = list(rows)
        self.by_id: dict[str, int] = {}
        has_ids = require_ids or any("id" in row for row in self.rows)
        if has_ids:
            for idx, row in enumerate(self.rows):
                qid = normalize_question_id(row.get("id"))
                if qid in self.by_id:
                    raise ValueError(f"Duplicate dataset question ID: {qid}")
                self.by_id[qid] = idx

    def resolve(self, task: Mapping[str, Any]) -> tuple[int, Mapping[str, Any]]:
        qid = task_question_id(task)
        if qid is not None:
            if qid not in self.by_id:
                raise ValueError(f"Unknown dataset question ID: {qid}")
            idx = self.by_id[qid]
        else:
            idx = task.get("idx")
            if type(idx) is not int or not 0 <= idx < len(self.rows):
                raise ValueError(f"Invalid question index: {idx}")
        row = self.rows[idx]
        if "answer" in row and str(task.get("answer", "")).strip() != str(row["answer"]).strip():
            raise ValueError(f"Reference answer mismatch at question index {idx}")
        if isinstance(row.get("question"), str):
            expected = " ".join(row["question"].split())
            if not expected:
                raise ValueError(f"Empty dataset question at index {idx}")
            if "question" in task:
                matches = isinstance(task["question"], str) and " ".join(task["question"].split()) == expected
            else:
                matches = expected in " ".join(prompt_text(task.get("prompt")).split())
            if not matches:
                raise ValueError(f"Question text mismatch at question index {idx}")
        return idx, row
