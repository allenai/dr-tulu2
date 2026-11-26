"""Generate search-agent trajectories using the native Qwen token renderer."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
from urllib.parse import urlsplit

from prime_rl.configs.orchestrator import EvalSourceConfig
from prime_rl.orchestrator.envs import EvalEnv
from verifiers.v1 import EvalRunInfo
from verifiers.v1.clients.config import TrainClientConfig

from drtulu2.environment import ASSETS, BROWSECOMP_CONFIG, environment_args
from drtulu2.eval.evaluation_records import service_failures, write_trajectory
from drtulu2.task_identity import DatasetIdentity

FULL_DATASETS = {
    "browsecomp-plus": ("6844b317f0e5fd9218738a8aacf1a1a1fe8d571917c8eea7e9fcf9184d4828eb", 830),
    "browsecomp": ("ced9acf39df07763d57322e93ebff836a51ee786307b074f0509de2881c3a559", 1266),
    "finsearchcomp": ("2c2fe8380cb6d21e7e0e607e5da9af43d28eb3561d5b124ed34eab7d2e02aa76", 391),
    "frontierscience-research": ("e23d05748450113d6b06712ae3133eb63572eb6d0b6d13420e6ef4d3be15cded", 59),
}


def server_root(value):
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path.strip("/") or parsed.query or parsed.fragment:
        raise argparse.ArgumentTypeError("Use a server root such as http://127.0.0.1:8000")
    return value.rstrip("/")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


async def generate(config):
    env_config = EvalSourceConfig.model_validate({
        "name": config["benchmark"],
        "num_examples": config["count"],
        "legacy": config["environment"],
        "sampling": config["sampling"],
    })
    client = TrainClientConfig(
        base_url=config["model_url"] + "/v1",
        api_key_var="VLLM_API_KEY",
        renderer=config["renderer"],
        renderer_model_name=config["checkpoint"],
        pool_size=config["execution"]["client_pool_size"],
    )
    env = EvalEnv(env_config)
    state = Path(config["state"])
    attempt_id = f"eval-{config['step']}-{os.getenv('BEAKER_JOB_ID', 'local')}"
    seen = set()
    semaphore = asyncio.Semaphore(config.get("concurrency", 16))
    recovering = asyncio.Event()

    async def one(example):
        idx = example["task_idx"]
        async with semaphore:
            if recovering.is_set():
                raise RuntimeError("Tool service recovery is pending")
            for attempt in range(3):
                traces = await env.run(client, config["checkpoint"], None, **example)
                if len(traces) != 1:
                    raise ValueError("BrowseComp evaluation requires one trace per question")
                trace = traces[0]
                trace.rewards.clear()
                trace.kind, trace.policy_version = "eval", config["step"]
                trace.record_run(EvalRunInfo(id=config["run_id"], step=config["step"]))
                failures = service_failures(trace.info)
                if failures:
                    recovering.set()
                    trace.record_error(RuntimeError(f"Tool service failures: {failures}"))
                write_trajectory(config, attempt_id, trace, seen)
                print(
                    f"EVAL_GENERATED step={config['step']} question={idx} attempt={attempt} "
                    f"ok={trace.ok} errors={trace.errors}",
                    flush=True,
                )
                if failures:
                    raise RuntimeError(f"Question {idx}: tool service failures {failures}")
                if trace.ok:
                    return
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
            raise RuntimeError(f"Evaluation generation failed three times for question {idx}")

    tasks = []
    try:
        await env.start(state / "environment-logs")
        tasks = [asyncio.create_task(one(example)) for example in env.examples]
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        process = env._env_server_process
        env.shutdown()
        if process is not None:
            process.join(timeout=25)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", choices=("browsecomp-plus", "browsecomp", "finsearchcomp", "frontierscience-research"), default="browsecomp-plus")
    cli.add_argument("--questions", required=True, type=Path, help="JSONL rows with id, question, and optional answer for grading")
    cli.add_argument("--output", required=True, type=Path, help="New run directory")
    cli.add_argument("--model", default="s42chen/DR-horizons-4B", help="Served model name and matching tokenizer path or Hugging Face ID")
    cli.add_argument("--model-url", type=server_root, default="http://127.0.0.1:8000")
    cli.add_argument("--search-url", type=server_root, default="http://127.0.0.1:1214",
                     help="Combined search and terminal service root (default: %(default)s)")
    cli.add_argument("--terminal-url", type=server_root, help="Optional separate terminal root; defaults to --search-url")
    cli.add_argument("--limit", type=positive, help="Generate only the first N questions")
    cli.add_argument("--concurrency", type=positive, default=8, help="Maximum questions in flight")
    args = cli.parse_args()
    terminal_url = args.terminal_url or args.search_url

    raw = args.questions.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or (args.limit and args.limit > len(rows)):
        cli.error("Question count must be positive and --limit must fit the dataset")
    DatasetIdentity(rows, require_ids=True)
    allowed_fields = {"id", "question", "answer"}
    if args.benchmark == "frontierscience-research":
        allowed_fields.add("subject")
    for row in rows:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            cli.error("Each row needs a nonempty question")
        if unexpected := set(row) - allowed_fields:
            cli.error(f"Unexpected question fields: {sorted(unexpected)}")
        if "answer" in row and not isinstance(row["answer"], str):
            cli.error("Expected a text answer")
    count = args.limit or len(rows)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    shutil.copytree(ASSETS / "prompts", inputs)
    dataset = inputs / "questions.jsonl"
    if all("answer" in r for r in rows):
        dataset.write_bytes(raw)
    else:
        dataset.write_text("".join(json.dumps({"answer": "", **r}, ensure_ascii=False) + "\n" for r in rows))
    state = out / "evaluation"
    state.mkdir()
    config = json.loads(BROWSECOMP_CONFIG.read_text())
    env = environment_args(inputs)
    env.update(dataset=str(dataset), search_server_url=args.search_url + "/search",
               terminal_server_url=terminal_url + "/terminal")
    if args.benchmark != "browsecomp-plus":
        config["benchmark"] = args.benchmark
        config["search_backend"] = "web"
        env["local_search_model_path"] = None
    if args.benchmark == "frontierscience-research":
        config.update(benchmark="frontierscience", benchmark_split="research")
    config["environment"]["args"] = env
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    config.update(dataset=str(dataset), output_dir=str(out), state=str(state), run_id=uuid.uuid4().hex,
                  checkpoint=args.model, model=args.model, step=0, count=count, concurrency=args.concurrency,
                  scope="full" if (digest, count) == FULL_DATASETS[args.benchmark] else "subset",
                  model_url=args.model_url, provenance={"dataset_sha256": digest})
    (state / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    os.environ.setdefault("VLLM_API_KEY", "local")
    asyncio.run(generate(config))
    print(f"Generated {count} trajectories in {out}")


if __name__ == "__main__":
    main()
