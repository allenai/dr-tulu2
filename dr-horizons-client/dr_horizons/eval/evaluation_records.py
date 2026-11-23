"""Canonical evaluation outcomes and auditable selection of recovered attempts."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import orjson
from dr_horizons.task_identity import preserve_task_identity, task_question_id


FINAL_OUTCOMES = {"answered", "budget_exhausted", "invalid_generation", "provider_rejected"}


def service_failures(info):
    return {
        name: counts["service_failures"]
        for name, counts in info.get("tool_outcomes", {}).items()
        if counts.get("service_failures", 0) > 0
    }


def tool_service_error(text):
    if not isinstance(text, str):
        return False
    if text.startswith('{'):
        try:
            result = json.loads(text)
        except ValueError:
            return False
        text = result.get('stderr', '') if isinstance(result, dict) else ''
        if not isinstance(text, str) or 'Gateway URL fetch request (' not in text:
            return False
    elif not text.startswith(('Search request failed', 'Terminal execution failed')):
        return False
    return any(word in text.lower() for word in (
        'cannot connect to host', 'connect call failed', 'connection refused',
    ))


def generation_service_failures(payload):
    failures = service_failures(payload.get("info", {}))
    # Historical API artifacts predate structured service-failure counters.
    for node in payload.get("nodes", []):
        message = node.get("message", {})
        text = message.get("content") or ""
        if message.get("role") != "tool" or not isinstance(text, str):
            continue
        if tool_service_error(text):
            failures["legacy_connection"] = failures.get("legacy_connection", 0) + 1
    return failures


def usable_generation(payload):
    if generation_service_failures(payload):
        return False
    outcome = payload.get("info", {}).get("evaluation_outcome")
    if outcome:
        return outcome["status"] in FINAL_OUTCOMES
    return bool(payload.get("ok"))


def load_recovery_manifest(root, config):
    path = Path(root) / "evaluation/recovery-manifest.json"
    if not path.exists():
        if config.get("recovery_manifest_sha256"):
            raise ValueError("Pinned evaluation recovery manifest is missing")
        return {"exclude": {}, "retain_failed": {}}
    raw = path.read_bytes()
    expected = config.get("recovery_manifest_sha256")
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Evaluation recovery manifest changed after submission")
    manifest = json.loads(raw)
    if manifest.get("version") != 1 or manifest.get("dataset_sha256") != config.get("provenance", {}).get("dataset_sha256"):
        raise ValueError("Recovery manifest does not match the captured dataset")
    if set(manifest["exclude"]) & set(manifest["retain_failed"]):
        raise ValueError("Recovery manifest both excludes and retains an attempt")
    return manifest


def select_recovery_record(record, line, manifest):
    """Return a canonical view without modifying the original artifact bytes."""
    tid = record["trajectory_id"]
    excluded = manifest["exclude"].get(tid)
    retained = manifest["retain_failed"].get(tid)
    entry = excluded or retained
    if entry and entry["sha256"] != hashlib.sha256(line).hexdigest():
        raise ValueError(f"Recovery artifact hash mismatch for {tid}")
    if excluded:
        return None
    if retained:
        if retained["status"] not in {"provider_rejected", "budget_exhausted"}:
            raise ValueError("Only explicit provider/budget outcomes can retain failed artifacts")
        payload = record["payload"]
        record = {**record, "payload": {**payload, "info": {
            **payload.get("info", {}), "evaluation_outcome": {
                "status": retained["status"], "reason": retained["reason"],
                "raw_stop_condition": payload.get("stop_condition"), "recovered_classification": True,
            },
        }}}
    return record if usable_generation(record["payload"]) else None


def write_trajectory(config, attempt, trace, seen):
    """Append one native eval record, retaining the handoff's on-disk schema."""
    if trace.id in seen:
        raise ValueError(f"Duplicate trajectory payload: {trace.id}")
    payload = preserve_task_identity(trace.to_record())
    task = payload["task"]["data"]
    kind = "eval" if trace.ok else "eval-failed"
    step = config["step"]
    record = {
        "schema": "training-observatory/v1", "type": "trajectory",
        "run_id": config["run_id"], "attempt_id": attempt, "time": time.time(),
        "trajectory_id": trace.id, "episode_id": trace.episode_id,
        "question_id": task_question_id(task), "dataset": task.get("dataset"),
        "row_index": task.get("idx"), "question_identity_version": 2,
        "group_id": str(trace.group_id), "kind": kind, "collection_step": step,
        "optimizer_step": step if trace.ok else None, "policy_version": trace.policy_version,
        "payload": payload,
    }
    path = Path(config["output_dir"]) / "artifacts" / attempt / "trajectories" / kind / f"step_{step}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
    seen.add(trace.id)
