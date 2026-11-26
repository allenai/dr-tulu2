"""Compare the first model request for shared question IDs in two native BCP runs."""

import argparse
import json
from pathlib import Path


def first_prompts(run, wanted=None):
    step = json.loads((run / "evaluation/config.json").read_text())["step"]
    for path in sorted((run / "artifacts").glob(f"eval-{step}-*/trajectories/eval/step_{step}.jsonl")):
        with path.open() as stream:
            for line in stream:
                trace = json.loads(line)["payload"]
                qid = str(trace["task"]["data"]["question_id"])
                if wanted is not None and qid not in wanted:
                    continue
                node = trace["nodes"][trace["calls"][0]["node"]]
                yield qid, node["token_ids"][:node["mask"].index(True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    pending = {}
    for qid, tokens in first_prompts(args.candidate):
        if qid in pending:
            raise ValueError(f"Duplicate question {qid}")
        pending[qid] = tokens
        if len(pending) == args.count:
            break
    if len(pending) != args.count:
        raise ValueError(f"Expected {args.count} candidate questions, found {len(pending)}")
    for qid, expected in first_prompts(args.reference, pending):
        if pending.pop(qid) != expected:
            raise ValueError(f"First request differs for question {qid}")
        if not pending:
            print(f"Matched first-request token IDs for {args.count} questions.")
            return
    raise ValueError(f"Missing reference questions: {sorted(pending)}")


if __name__ == "__main__":
    main()
