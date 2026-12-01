#!/usr/bin/env python3
"""Grade canonical trajectories from a standalone PrimeRL benchmark output."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from dotenv import load_dotenv
from drtulu2.eval.evaluation_records import load_recovery_manifest, select_recovery_record
from drtulu2.task_identity import DatasetIdentity
from tqdm import tqdm

from drtulu2.eval.code_and_seal import HSCodeEvaluator, SealEvaluator, Result
from drtulu2.eval.hle_evaluator import HLEEvaluator, HLEEvalResult
from drtulu2.eval.deepsearchqa_evaluator import DeepSearchQAEvaluator, DeepSearchQAEvalResult
from drtulu2.eval.widesearch import grade_widesearch
from drtulu2.eval.browsecomp_judge import BrowseCompEvalResult, BrowseCompEvaluator
from drtulu2.eval.finsearchcomp_evaluator import FinSearchCompEvaluator, FinSearchCompEvalResult
from drtulu2.eval.frontierscience_evaluator import FrontierScienceEvaluator, FrontierScienceEvalResult
from drtulu2.eval.grading_io import average_tool_counts, dataclass_from_dict, evaluation_cache_matches, write_json_atomic

load_dotenv()


def saved_path(value):
    """Resolve the worker's Weka mount on either a worker or the development host."""
    path = Path(value).expanduser()
    if path.exists():
        return path
    if path.is_relative_to("/weka") and not path.is_relative_to("/weka/oe-adapt-default"):
        host = Path("/weka/oe-adapt-default") / path.relative_to("/weka")
        if host.exists():
            return host
    raise FileNotFoundError(f"Saved evaluation input is unavailable: {path}")


def output_root(path):
    path = Path(path).expanduser().resolve()
    if path.name == "evaluation" and (path / "config.json").is_file():
        path = path.parent
    if not (path / "evaluation/config.json").is_file():
        raise ValueError(f"Expected a PrimeRL benchmark directory containing evaluation/config.json: {path}")
    return path


def terminal_response(trace):
    """Extract the actual last sampled assistant turn; never fall back to an earlier answer."""
    nodes = trace.get("nodes") or []
    sampled = [(i, n) for i, n in enumerate(nodes) if n.get("sampled")]
    index, node = sampled[-1] if sampled else (None, {})
    message = node.get("message") or {}
    calls = [c for c in trace.get("calls", []) if index is not None and c.get("node") == index]
    call = calls[-1] if calls else {}
    finish = call.get("finish_reason")
    final_turn = bool(sampled and message.get("role") == "assistant" and not message.get("tool_calls"))
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Expected text content in a saved assistant message")
    clean_end = bool(
        final_turn
        and trace.get("ok")
        and not trace.get("errors")
        and not call.get("error")
        and finish == "stop"
        and trace.get("stop_condition") in {"no_tools_called", "max_turns_reached"}
    )
    response = content if final_turn else ""
    counts = Counter()
    for n in nodes:
        for tool in (n.get("message") or {}).get("tool_calls") or []:
            counts[(tool.get("function") or tool).get("name", "unknown")] += 1
    return {
        "response": response,
        "is_completed": bool(clean_end and response.strip()),
        "finish_reason": finish,
        "stop_condition": trace.get("stop_condition"),
        "tool_call_counts": dict(counts),
        "step_count": len(sampled),
        "final_content": content if final_turn else "",
        "response_extraction": "final-content",
        "evaluation_outcome": trace.get("info", {}).get("evaluation_outcome"),
    }


def compatible_run_ids(root, config):
    """Accept renamed attempts only from sealed submissions with identical generation settings.

    An attempt generated from another source snapshot counts only when
    `evaluation/accepted-earlier-sources.json` maps that snapshot's source ID to the reason its
    trajectories remain valid.
    """
    declared = root / "evaluation/accepted-earlier-sources.json"
    accepted_sources = set(json.loads(declared.read_text())) if declared.is_file() else set()

    def generation_settings(value, any_source=False):
        # Submission names and manifest locations change when a job is resumed, and a resume may use
        # a different number of GPUs or a different API spending or request cap. The manifest digest
        # depends on its key order; the source and every input carry their own digests.
        ignored = {
            "run_id", "name", "experiment_name", "evaluation_fingerprint", "input_manifest", "provenance",
            "concurrency", "execution",
        }
        settings = {key: item for key, item in value.items() if key not in ignored}
        settings["execution"] = {key: item for key, item in value.get("execution", {}).items() if key != "gpu_count"}
        for provider in ("openai", "glm"):
            if isinstance(value.get(provider), dict):
                caps = {"max_cost_usd", "max_requests"}
                settings[provider] = {key: item for key, item in value[provider].items() if key not in caps}
        source = {"commit", "source_id"} if any_source else set()
        settings["provenance"] = {
            key: item
            for key, item in value.get("provenance", {}).items()
            if key not in {"source_manifest", "source_manifest_sha256"} | source
        }
        if any_source:
            settings.pop("root", None)
        return settings

    accepted = {config["run_id"]}
    for path in sorted((root / "submissions").glob("*/config.json")):
        saved_bytes = path.read_bytes()
        previous = json.loads(saved_bytes)
        any_source = previous.get("provenance", {}).get("source_id") in accepted_sources
        if previous["run_id"] == config["run_id"] or (
            generation_settings(previous, any_source) != generation_settings(config, any_source)
        ):
            continue
        receipt_path = path.with_name("receipt.json")
        if not receipt_path.is_file():
            continue
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") != "submitted":
            continue
        if receipt.get("config_sha256") != hashlib.sha256(saved_bytes).hexdigest():
            raise ValueError(f"Submission config hash mismatch at {path}")
        accepted.add(previous["run_id"])
    return accepted


def load_native_records(root, *, allow_partial=False):
    config_path = root / "evaluation/config.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if config.get("evaluation_kind") != "benchmark":
        raise ValueError("This adapter expects a standalone benchmark, not a training-validation directory")
    dataset_path = saved_path(config["dataset"])
    data = dataset_path.read_bytes()
    # Older FinSearchComp and FrontierScience runs recorded no dataset hash.
    dataset_hash = config.get("provenance", {}).get("dataset_sha256")
    if dataset_hash is not None and dataset_hash != hashlib.sha256(data).hexdigest():
        raise ValueError("Captured dataset changed after inference preparation")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    count = config["count"]
    if not isinstance(count, int) or count <= 0 or count > len(rows):
        raise ValueError("Invalid configured question count")
    rows = rows[:count]
    dataset = DatasetIdentity(rows, require_ids=True)
    records = {}
    accepted_run_ids = compatible_run_ids(root, config)
    step = config["step"]
    complete_path = root / "evaluation/complete.json"
    completed = json.loads(complete_path.read_text()) if complete_path.exists() else None
    paths = sorted((root / "artifacts").glob(f"eval-{step}-*/trajectories/eval/step_{step}.jsonl"))
    recovery = load_recovery_manifest(root, config)
    if recovery["retain_failed"]:
        paths += sorted((root / "artifacts").glob(f"eval-{step}-*/trajectories/eval-failed/step_{step}.jsonl"))
    # Bound each read before scanning so a live writer cannot extend this grading batch.
    snapshots = [(path, path.stat().st_size) for path in paths]
    with tqdm(total=count, desc="Reading trajectories", unit="trajectory", dynamic_ncols=True) as progress:
        for path, size in snapshots:
            with path.open("rb") as stream:
                while stream.tell() < size:
                    offset = stream.tell()
                    line = stream.readline(size - offset)
                    if not line:
                        raise ValueError(f"Artifact shrank while reading {path}:{offset}")
                    if not line.endswith(b"\n"):
                        if allow_partial and completed is None:
                            break
                        raise ValueError(f"Incomplete artifact line at {path}:{offset}; generation may still be active")
                    record = json.loads(line)
                    trace = record["payload"]
                    if (
                        record.get("kind") != path.parent.name
                        or record.get("run_id") not in accepted_run_ids
                        or (record.get("optimizer_step") if path.parent.name == "eval" else record.get("policy_version")) != step
                    ):
                        raise ValueError(f"Foreign trajectory at {path}:{offset}")
                    if trace.get("run") != {"type": "eval", "id": record["run_id"], "step": step}:
                        raise ValueError(f"Trajectory run identity does not match config at {path}:{offset}")
                    selected = select_recovery_record(record, line, recovery)
                    if selected is None:
                        continue
                    record, trace = selected, selected["payload"]
                    tid = record["trajectory_id"]
                    if trace.get("id") != tid:
                        raise ValueError("Canonical trajectory ID does not match payload")
                    task = trace["task"]["data"]
                    idx, row = dataset.resolve(task)
                    if idx in records:
                        raise ValueError(f"Duplicate successful trajectory for question ID {row['id']}")
                    extracted = terminal_response(trace)
                    records[idx] = {
                        **extracted,
                        "query_id": str(row["id"]),
                        "question_idx": idx,
                        "question": row["question"],
                        "reference_answer": row["answer"],
                        "trajectory_id": tid,
                        "trajectory_run_id": record["run_id"],
                        "artifact_path": str(path),
                        "artifact_offset": offset,
                        "evaluation_outcome": trace.get("info", {}).get("evaluation_outcome"),
                    }
                    progress.update(1)
    if len(records) != count and not allow_partial:
        missing = sorted(set(range(count)) - records.keys())
        raise ValueError(
            f"Generation incomplete: {len(records)}/{count} questions; missing indices {missing[:20]}. "
            "Use --allow-partial to grade the saved trajectories now."
        )
    if completed is not None:
        if (
            completed["step"] != step
            or completed["checkpoint"] != config["checkpoint"]
            or completed["expected"] != count
            or len(records) != count
            or set(completed["trajectory_ids"]) != {r["trajectory_id"] for r in records.values()}
        ):
            raise ValueError("Saved completion manifest does not match the canonical trajectories")
    context = {
        "input_path": str(root),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "dataset_path": str(dataset_path),
        "checkpoint": config["checkpoint"],
        "step": step,
        "run_id": config["run_id"],
        "trajectory_run_ids": sorted({r["trajectory_run_id"] for r in records.values()}),
        "benchmark": config["benchmark"],
        "search_backend": config["search_backend"],
        "inference_mode": config.get("inference_mode", "agent"),
        "scope": config["scope"],
        "sampling": config["sampling"],
        "expected_count": count,
        "num_generated_records": len(records),
        "num_missing_trajectories": count - len(records),
        "generation_complete": len(records) == count,
        "response_extraction": "final-content",
    }
    if config.get("benchmark_split") is not None:
        context["benchmark_split"] = config["benchmark_split"]
    if dataset_hash is not None:
        context["dataset_sha256"] = dataset_hash
    return [records[idx] for idx in sorted(records)], context


def grading_fingerprint(record, instance, evaluator, context):
    payload = {
        "record": {
            k: record.get(k)
            for k in (
                "query_id",
                "question",
                "reference_answer",
                "response",
                "is_completed",
                "trajectory_id",
            )
        },
        "instance": dataclasses.asdict(instance),
        "judge": getattr(evaluator, "judge_metadata", {}),
        "config_sha256": context["config_sha256"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def judge_parse_error(saved):
    verdict = saved.get("judge_result") or {}
    return bool(verdict.get("parse_error") or verdict.get("status") == "parse_error")


def judge_failure(saved):
    # Incomplete actor outputs are scored as incorrect without calling a judge.
    if not saved.get("is_completed", True) or not saved.get("response", "").strip():
        return None
    rating = saved.get("item_rating") or {}
    if rating.get("invalid_auto_rater_response") or rating.get("empty_auto_rater_response"):
        return rating.get("error_message") or "Invalid DeepSearchQA judge response"
    verdict = saved.get("judge_result") or {}
    # Flag-only verdicts, such as BrowseComp's, retain their evaluator's scoring rules.
    if verdict.get("status") in {"error", "failed", "parse_error"}:
        return verdict.get("error") or "Judge returned an invalid result"
    return None


def cache_matches(saved, record, evaluator, context, fingerprint):
    if (judge_failure(saved) and not judge_parse_error(saved)) or not evaluation_cache_matches(saved, evaluator):
        return False
    if "input_fingerprint" in saved:
        return saved["input_fingerprint"] == fingerprint
    # Validate older receipts that predate input fingerprints.
    return (
        all(
            saved.get(k) == record.get(k)
            for k in (
                "query_id",
                "question",
                "reference_answer",
                "response",
                "is_completed",
                "trajectory_id",
            )
        )
        and saved.get("source", {}).get("config_sha256") == context["config_sha256"]
    )


def archive_receipt(directory, qid, saved, kind):
    path = directory / kind / f"id_{quote(qid, safe='')}_{uuid4().hex}.json"
    write_json_atomic(path, saved)


def grade_records(records, instances, evaluator, directory, context, num_threads=1, force=False):
    """Keep per-question receipts; a partial run never receives a complete aggregate score."""
    directory.mkdir(parents=True, exist_ok=True)
    result_type = {
        BrowseCompEvaluator: BrowseCompEvalResult, FinSearchCompEvaluator: FinSearchCompEvalResult,
        FrontierScienceEvaluator: FrontierScienceEvalResult, HLEEvaluator: HLEEvalResult,
        DeepSearchQAEvaluator: DeepSearchQAEvalResult, SealEvaluator: Result, HSCodeEvaluator: Result,
    }[type(evaluator)]
    results, pending, failures = [], [], []
    cached = 0

    def add_result(result, saved):
        if error := judge_failure(saved):
            failures.append({"query_id": saved["query_id"], "trajectory_id": saved["trajectory_id"], "error": error})
        else:
            results.append((result, saved))

    for record in records:
        qid = record["query_id"]
        if qid not in instances:
            raise KeyError(f"No evaluator reference instance for question ID {qid}")
        instance = dataclasses.replace(instances[qid], is_completed=record["is_completed"])
        # Prevent selecting a different reference question under the same ID.
        if " ".join(instance.question.split()) != " ".join(record["question"].split()):
            raise ValueError(f"Evaluator reference question differs for ID {qid}")
        for field in ("answer", "response_reference"):
            if (
                hasattr(instance, field)
                and str(getattr(instance, field)).strip() != str(record["reference_answer"]).strip()
            ):
                raise ValueError(f"Evaluator reference answer differs for ID {qid}")
        path = directory / "judge_results" / f"id_{quote(qid, safe='')}_eval.json"
        fingerprint = grading_fingerprint(record, instance, evaluator, context)
        if path.exists():
            saved = json.loads(path.read_text())
            if not force and cache_matches(saved, record, evaluator, context, fingerprint):
                add_result(dataclass_from_dict(result_type, saved), saved)
                cached += 1
                continue
            if not force and judge_parse_error(saved):
                raise ValueError(
                    f"Saved parse-error receipt for {qid} has different inputs or judge settings; "
                    "use --force to regrade or choose a new output directory"
                )
            archive_receipt(directory, qid, saved, "judge_history")
            path.unlink()
        pending.append((record, instance, path, fingerprint))

    def evaluate_one(item):
        record, instance, path, fingerprint = item
        result = evaluator.evaluate(instance, record["response"])
        saved = {**dataclasses.asdict(result), **record, "source": context, "input_fingerprint": fingerprint}
        if (error := judge_failure(saved)) and not judge_parse_error(saved):
            archive_receipt(directory, record["query_id"], saved, "judge_failures")
            raise ValueError(error)
        write_json_atomic(path, saved)
        return result, saved

    with (
        closing(evaluator),
        ThreadPoolExecutor(max_workers=num_threads) as executor,
        tqdm(total=len(records), initial=cached, desc="Grading", unit="response", dynamic_ncols=True) as progress,
    ):
        progress.set_postfix(cached=cached, failed=len(failures), refresh=False)
        futures = {executor.submit(evaluate_one, item): item[0] for item in pending}
        for future in as_completed(futures):
            record = futures[future]
            try:
                add_result(*future.result())
            except Exception as exc:
                failures.append(
                    {
                        "query_id": record["query_id"],
                        "trajectory_id": record["trajectory_id"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                archive_receipt(
                    directory,
                    record["query_id"],
                    {
                        **record,
                        "source": context,
                        "judge_metadata": getattr(evaluator, "judge_metadata", {}),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    "judge_failures",
                )
                tqdm.write(f"Judge failed for {record['query_id']}: {exc}", file=sys.stderr)
            progress.set_postfix(cached=cached, failed=len(failures), refresh=False)
            progress.update(1)
    results.sort(key=lambda r: r[1]["question_idx"])
    saved = [r[1] for r in results]
    aggregate = dataclasses.asdict(evaluator.aggregate([r[0] for r in results])) if results else {}
    complete = context["generation_complete"] and len(records) == context["expected_count"] and not failures
    summary = {
        **(aggregate if complete else {"partial_aggregate": aggregate}),
        **context,
        "complete": complete,
        "grading_complete": not failures,
        "judge_metadata": getattr(evaluator, "judge_metadata", {}),
        "full_benchmark": complete and len(records) == context["expected_count"] and context["scope"] == "full",
        "num_input_records": context["expected_count"],
        "num_selected_records": len(records),
        "num_evaluated_records": len(results),
        "num_skipped_existing": cached,
        "num_failed_records": len(failures),
        "num_missing_instances": 0,
        "avg_complete_rate": sum(r["is_completed"] for r in records) / len(records),
        "avg_tool_call_counts": average_tool_counts(saved),
        "failures": failures,
    }
    combined = directory / "evaluation_results.jsonl"
    temporary = combined.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in saved))
    temporary.replace(combined)
    write_json_atomic(directory / "evaluation_summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--input-dir", required=True, help="PrimeRL benchmark output root, or its evaluation/ directory"
    )
    parser.add_argument(
        "--output-dir", help="Separate grading output; defaults to <run>/posthoc/<evaluator>/<model>/final-content"
    )
    parser.add_argument("--num-threads", type=int, default=1, help="Number of parallel judge worker threads")
    parser.add_argument("--limit", type=int, help="Grade only the first N available trajectories in dataset order")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Grade saved trajectories before generation finishes; report partial coverage and scores",
    )
    parser.add_argument("--force", action="store_true", help="Regrade selected questions even when saved results exist")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check and extract inputs without loading references remotely or calling a judge",
    )
    parser.set_defaults(dataset="browsecomp")
    args = parser.parse_args(argv)
    if args.num_threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("num-threads and limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = output_root(args.input_dir)
    records, context = load_native_records(root, allow_partial=args.allow_partial)
    benchmark = context["benchmark"]
    records = records[: args.limit]
    if args.dry_run:
        print(
            json.dumps(
                {
                    **context,
                    "selected": len(records),
                    "completed_responses": sum(r["is_completed"] for r in records),
                    "total_response_characters": sum(len(r["response"]) for r in records),
                    "sample_question_ids": [r["query_id"] for r in records[:5]],
                    "judge_calls": 0,
                },
                indent=2,
            )
        )
        return
    if not records:
        raise ValueError("No saved trajectories are ready for grading; rerun after inference makes progress")
    args.dataset = benchmark
    reference = context["dataset_path"]
    if benchmark in {"widesearch-en", "widesearch-zh"}:
        grade_widesearch(root, records, context, args)
        return
    if benchmark in {"browsecomp", "browsecomp-plus", "browsecomp-plus-bm25-ranked"}:
        args.dataset = "browsecomp"
        evaluator = BrowseCompEvaluator(reference_source=reference)
    elif benchmark == "finsearchcomp":
        evaluator = FinSearchCompEvaluator()
    elif benchmark == "frontierscience":
        evaluator = FrontierScienceEvaluator(split=context["benchmark_split"], reference_source=reference)
    elif benchmark in {"seal0", "seal0-revised"}:
        evaluator = SealEvaluator(reference)
    elif benchmark in {"hscodecomp", "hscodecomp-random100"}:
        evaluator = HSCodeEvaluator(reference)
    elif benchmark == "gaia-text":
        evaluator = HLEEvaluator(dataset=reference, model="gpt-4.1")
        evaluator.judge_metadata.update(protocol="gaia-hle-semantic", deviation="HLE judge applied to GAIA text")
    elif benchmark in {"hle-text", "hle-text-remaining1584", "hle-verified-gold-text"}:
        evaluator = HLEEvaluator(dataset=reference)
    elif benchmark == "deepsearchqa":
        evaluator = DeepSearchQAEvaluator(reference)
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    instances = evaluator.prepare_instances()
    for row in list(instances.values())[:context["expected_count"]]:
        if not getattr(row, "answer", getattr(row, "response_reference", "")).strip():
            raise ValueError(f"Question {row.id} has no reference answer for grading")
    directory = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (
            root
            / "posthoc"
            / args.dataset
            / quote(str(getattr(evaluator, "model", "default")), safe="")
            / "final-content"
        )
    )
    if directory in {root, root / "evaluation"} or directory.is_relative_to(root / "artifacts"):
        raise ValueError("Grading output must be separate from native inference artifacts and evaluation state")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".grading.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = grade_records(records, instances, evaluator, directory, context, args.num_threads, args.force)
    print(json.dumps(summary, indent=2))
    if summary["num_failed_records"]:
        raise SystemExit(
            "Some judge requests failed. Resume retries missing grades; cached parse errors require --force."
        )


if __name__ == "__main__":
    main()
