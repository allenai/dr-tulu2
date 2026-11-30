#!/usr/bin/env python3
"""Execute the official WideSearch scorer on the selected task IDs with the OpenAI API."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import openai
from datasets import load_dataset
from huggingface_hub import snapshot_download

OFFICIAL_COMMIT = "9825ba7"
DATASET = "ByteDance-Seed/WideSearch"


def git(scorer: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(scorer), *arguments], check=True, capture_output=True, text=True).stdout


def check_scorer(scorer: Path) -> None:
    if not git(scorer, "rev-parse", "HEAD").startswith(OFFICIAL_COMMIT):
        raise SystemExit(f"{scorer} is not at commit {OFFICIAL_COMMIT}")
    if git(scorer, "status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit(f"{scorer} has modified files")


def check_reference(rows: list[dict]) -> None:
    """The gold tables and scoring rules the official loader will read must be the ones captured at inference."""

    gold = Path(snapshot_download(repo_id=DATASET, repo_type="dataset")) / "widesearch_gold"
    rules = {item["instance_id"]: json.loads(item["evaluation"]) for item in load_dataset(DATASET)["full"]}
    changed = [
        row["id"]
        for row in rows
        if (gold / f"{row['id']}.csv").read_text(encoding="utf-8") != row["answer"]
        or rules[row["id"]] != json.loads(row["evaluation"])
    ]
    if changed:
        raise SystemExit(
            f"The published dataset differs from the reference file for {len(changed)} tasks: {changed[:5]}"
        )


def openai_client(*, api_version, azure_endpoint, api_key, **options):

    return openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"], **options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scorer", required=True, help="Checkout of the official repository")
    parser.add_argument("--reference", required=True, help="The run's captured WideSearch input JSONL")
    parser.add_argument("--responses", required=True, help="Directory written by export_widesearch_responses.py")
    parser.add_argument("--results", required=True, help="Directory for the official per-task results and summary")
    parser.add_argument("--label", required=True, help="Label the responses were exported under")
    parser.add_argument("--threads", type=int, default=4, help="The official script's --thread_num")
    args = parser.parse_args()
    scorer = Path(args.scorer).expanduser().resolve()
    check_scorer(scorer)
    reference = Path(args.reference).read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in reference if line.strip()]
    check_reference(rows)

    openai.AzureOpenAI = openai_client
    sys.path.insert(0, str(scorer))
    script = scorer / "scripts/run_infer_and_eval_batching.py"
    sys.argv = [
        str(script), "--stage", "eval", "--trial_num", "1", "--model_config_name", args.label,
        "--response_root", str(Path(args.responses).expanduser().resolve()),
        "--result_save_root", str(Path(args.results).expanduser().resolve()),
        "--instance_id", ",".join(row["id"] for row in rows), "--thread_num", str(args.threads),
    ]  # fmt: skip
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
