"""Run one node of a dedicated trainer/inference deployment in the Prime-RL image."""

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import tomllib
import uuid

from prime_rl.configs.rl import RLConfig
from prime_rl.entrypoints.rl import write_subconfigs
from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS, DEFAULT_TRAINER_ENV_VARS


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value)
    tmp.replace(path)


def main():
    output = Path(sys.argv[1])
    train, nodes, gpus = map(int, sys.argv[2:])
    rank = int(os.environ["HORIZONS_NODE_RANK"])
    if not 0 <= rank < nodes:
        raise ValueError("Missing or invalid scheduler node rank")
    launch = output / "launch"
    raw = tomllib.loads((launch / "rl.toml").read_text())
    # The pinned schema uses the slurm field to enable multi-node normalization.
    raw.update(output_dir=output, slurm=raw.get("slurm", {}))
    cfg = RLConfig.model_validate(raw)
    infer = cfg.inference
    tp = infer.parallel.tp
    if (gpus % tp or infer.enable_expert_parallel or infer.router.type != "vllm-router"
            or infer.deployment.type == "disaggregated" or cfg.deployment.orchestrator_on_inference):
        raise ValueError("This launcher supports dedicated trainer nodes and non-EP, node-local TP inference")
    configs = output / "configs"
    ip = socket.gethostbyname(os.environ["HORIZONS_NODE_HOST"])
    publish(launch / f"host-{rank}", ip)
    if rank == 0:
        write_subconfigs(cfg, configs)
        publish(launch / "run-id", uuid.uuid4().hex)
    deadline = time.monotonic() + int(os.environ.get("RENDEZVOUS_TIMEOUT_SECONDS", "900"))
    hosts = [launch / f"host-{i}" for i in range(nodes)]
    while not all(p.exists() for p in [*hosts, launch / "run-id"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for all nodes on the shared filesystem")
        time.sleep(1)
    addresses = [p.read_text() for p in hosts]
    if len(set(addresses)) != nodes:
        raise ValueError(f"Expected exclusive, separately addressable nodes: {addresses}")
    master = addresses[0]
    router_port = infer.server.port
    backend = infer.backend_port
    workers = [f"http://{host}:{backend+i}" for host in addresses[train:] for i in range(gpus // tp)]
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    common = {**os.environ, **DEFAULT_COMMON_ENV_VARS, **cfg.env_vars,
              "WANDB_SHARED_MODE": "1", "WANDB_SHARED_RUN_ID": (launch / "run-id").read_text()}
    children = {}
    logs = output / "logs"
    logs.mkdir(exist_ok=True)

    def start(name, command, env):
        with (logs / f"{name}-node-{rank}.log").open("w") as log:
            children[name] = subprocess.Popen(list(map(str, command)), env={**common, **env}, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        if rank == 0:
            start("router", ["vllm-router", "--host", "0.0.0.0", "--port", router_port,
                             "--policy", infer.router.policy, "--request-id-headers", "x-session-id",
                             "--worker-startup-timeout-secs", 4200, "--worker-urls", *workers], {})
            args = ["orchestrator", "@", configs / "orchestrator.toml", "--model.client.base-url",
                    f"http://{master}:{router_port}/v1", "--model.client.admin-base-url",
                    *[url + "/v1" for url in workers]]
            if cfg.orchestrator.weight_broadcast.type == "nccl":
                args.extend(["--weight_broadcast.host", master])
            if cfg.orchestrator.rollout_transport.type == "zmq":
                args.extend(["--rollout_transport.host", master])
            start("orchestrator", args, {**cfg.orchestrator.env_vars, "WANDB_SHARED_LABEL": "orchestrator"})
        if rank < train:
            args = ["torchrun", f"--nnodes={train}", f"--nproc-per-node={gpus}", f"--node-rank={rank}",
                    f"--master-addr={master}", "--master-port=29500", "-m", "prime_rl.trainer.rl.train",
                    "@", configs / "trainer.toml"]
            if cfg.trainer.rollout_transport.type == "zmq":
                args.extend(["--rollout_transport.host", master])
            start("trainer", args, {**DEFAULT_TRAINER_ENV_VARS, **cfg.trainer.env_vars, "WANDB_SHARED_LABEL": "trainer"})
        else:
            devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpus)))).split(",")
            if len(devices) < gpus:
                raise ValueError("Fewer visible GPUs than requested")
            for i in range(gpus // tp):
                start(f"inference-{i}", ["inference", "@", configs / "inference.toml", "--server.host", "0.0.0.0",
                      "--server.port", backend+i, "--parallel.dp", 1, "--data-parallel-size-local", 1,
                      "--api-server-count", 1], {**DEFAULT_INFERENCE_ENV_VARS, **infer.env_vars,
                      "CUDA_VISIBLE_DEVICES": ",".join(devices[i*tp:(i+1)*tp])})
        while True:
            for name, child in children.items():
                code = child.poll()
                if code is not None and (code != 0 or name not in {"trainer", "orchestrator"}):
                    raise RuntimeError(f"{name} on rank {rank} exited with status {code}. See {logs}")
            if rank < train and children["trainer"].poll() == 0:
                (launch / f"trained-{rank}").touch(exist_ok=True)
                if rank == 0 and children["orchestrator"].poll() == 0 and all(
                    (launch / f"trained-{i}").exists() for i in range(train)
                ):
                    (launch / "complete").touch()
            if (launch / "complete").exists():
                return
            time.sleep(1)
    finally:
        for child in children.values():
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for child in children.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    main()
