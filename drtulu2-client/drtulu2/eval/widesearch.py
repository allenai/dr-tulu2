"""Run the pinned WideSearch table scorer in its own uv environment."""

import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .grading_io import write_json_atomic

SCORER_REPO = "https://github.com/ByteDance-Seed/WideSearch.git"
SCORER_REVISION = "9825ba7b140b71d81b364793f86dabe4cfed6749"


def grade_widesearch(root, records, context, args):
    directory = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else root / "posthoc" / context["benchmark"]
    )
    if directory in {root, root / "evaluation"} or directory.is_relative_to(root / "artifacts"):
        raise ValueError("Choose a separate grading output directory")
    directory.mkdir(parents=True, exist_ok=True)
    rows = (json.loads(line) for line in Path(context["dataset_path"]).read_text().splitlines() if line.strip())
    references = {str(row["id"]): row for row in rows}
    with TemporaryDirectory(dir=directory) as temp:
        work = Path(temp)
        responses = work / "responses"
        responses.mkdir()
        selected = []
        for record in records:
            qid = record["query_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", qid):
                raise ValueError(f"Invalid WideSearch task ID: {qid!r}")
            selected.append(references[qid])
            if record["is_completed"]:
                answer = {"instance_id": qid, "response": record["response"], "messages": None, "trial_idx": 0}
                (responses / f"drtulu2_{qid}_0_response.jsonl").write_text(json.dumps(answer) + "\n")
        reference = work / "selected.jsonl"
        reference.write_text("".join(json.dumps(row) + "\n" for row in selected))
        scorer = work / "scorer"
        subprocess.run(["git", "init", "-q", str(scorer)], check=True)
        subprocess.run(["git", "-C", str(scorer), "fetch", "-q", "--depth=1", SCORER_REPO, SCORER_REVISION], check=True)
        subprocess.run(["git", "-C", str(scorer), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        results = work / "scores"
        results.mkdir()
        subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(scorer),
                "--frozen",
                "python",
                str(Path(__file__).with_name("widesearch_official.py")),
                "--scorer",
                str(scorer),
                "--reference",
                str(reference),
                "--responses",
                str(responses),
                "--results",
                str(results),
                "--label",
                "drtulu2",
                "--threads",
                str(args.num_threads),
            ],
            cwd=scorer,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(work / "venv")},
            check=True,
        )
        metrics = json.loads((results / "drtulu2_trial_num_1_summary.json").read_text())
        for result in results.iterdir():
            result.replace(directory / result.name)
        complete = context["generation_complete"] and len(records) == context["expected_count"]
        summary = {
            **context,
            "complete": complete,
            "full_benchmark": complete and context["scope"] == "full",
            "num_evaluated_records": len(records),
            "scorer_revision": SCORER_REVISION,
            "aggregate" if complete else "partial_aggregate": metrics,
        }
        write_json_atomic(directory / "evaluation_summary.json", summary)
        print(json.dumps(summary, indent=2))
