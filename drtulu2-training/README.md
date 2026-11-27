# DR Tulu 2 training

## Training image

Run from `drtulu2-training/`. Each script builds the training and gateway images. Both training images include the run configs under `/opt/drtulu2/configs`.

**Docker**

```bash
./install_scripts/build_docker.sh
docker run --rm --gpus all drtulu2-training:local trainer --help
```

**Apptainer** (1.5+). On the build host the `dockerfile` bootstrap needs `buildctl` with a running BuildKit daemon, or Docker with BuildKit. Copy the resulting SIFs to the runtime cluster.

```bash
./install_scripts/build_apptainer.sh
apptainer exec --nv drtulu2-training.sif /app/.venv/bin/trainer --help
```

## Run Steven’s BrowseComp recipe on one node

The [two-GPU recipe](configs/testing/two-gpu.toml) runs two optimizer steps of [Steven’s BrowseComp training run](configs/browsecomp.toml). One GPU serves Qwen3.5-4B and one trains it. Each batch has two questions and two rollouts per question, with an 8,192-token context. The recipe uses the release training questions, webterminal prompt, search tools, and model-judged reward.

Start the [training services](#training-services) on the node and register the BrowseComp search worker (`localsearch:bc-rl-v1`) and judge (`Qwen/Qwen3.8-27B`) with the gateway on port 1212. The two GPUs are for policy training and inference. The judge needs its own endpoint.

From `drtulu2-training/`, point `HANDOFF` to Steven’s Prime-RL checkout at `47e090f99` including its bundled LiteRegistry tool client. The examples mount the checkout at the path used by the release recipe for the questions and prompts.

```bash
export HANDOFF=/absolute/path/to/stevens/prime-rl
handoff_mount=/weka/stevenc/prime-rl
env_path="$handoff_mount/environments/search_agent:$handoff_mount/packages/prime-rl-common/src:$handoff_mount/deps/literegistry/literegistry_tool_client/src"
run_dir=$(mktemp -d "$PWD/browsecomp-run.XXXXXX")
```

**Docker** (GPUs 0 and 1 on the allocated node)

```bash
docker run --rm --gpus '"device=0,1"' --ipc=host --network=host \
  --user "$(id -u):$(id -g)" -e HOME=/runs -e WANDB_MODE=disabled \
  -e PYTHONPATH="$env_path" -v "$HANDOFF:$handoff_mount:ro" \
  -v "$run_dir:/runs" drtulu2-training:local \
  run_training.sh /opt/drtulu2/configs/testing/two-gpu.toml /runs/output
```

**Apptainer** (inside a two-GPU allocation)

```bash
apptainer run --nv --pwd /app --env WANDB_MODE=disabled --env PYTHONPATH="$env_path" \
  --bind "$HANDOFF:$handoff_mount:ro,$run_dir:/runs" drtulu2-training.sif \
  run_training.sh /opt/drtulu2/configs/testing/two-gpu.toml /runs/output
```

Append `--dry-run` to either command to resolve the component configs. Use a fresh output directory for training. The trainer, inference, and orchestrator logs are under `$run_dir/output/logs/`.

## Submit multi-node training

Run the launchers from `drtulu2-training/` with Bash on the submission host. Slurm uses Taplo and jq. Beaker uses the Beaker CLI and Mike Farah’s yq v4. Start with [the two-node test recipe](configs/testing/two-node.toml): the same BrowseComp workload with one trainer GPU on one node and one inference GPU on the other. Provide the same handoff environment, tools, and judge as in the single-node example. The Beaker workload YAML declares the allocation. Slurm reads it from the TOML. Add `--dry-run` to preview the allocation and command. Remove it to submit.

**Slurm with Apptainer**

```bash
./deploy_slurm.sh configs/testing/two-node.toml "$SHARED/runs/browsecomp-01" \
  --image "$SHARED/images/drtulu2-training.sif" --partition "$PARTITION" --time 01:00:00
```

Set `SHARED` to a filesystem visible at the same absolute path on all nodes. Slurm runs one Apptainer process per node with GPU access and binds the output directory. Include additional shared datasets and checkpoints in `APPTAINER_BINDPATH` when the recipe uses them.

**Beaker**

```bash
export BEAKER_TRAINING_IMAGE='your-built-image-id'
./deploy_beaker.sh configs/testing/two-node.toml "/weka/$USER/runs/browsecomp-01" --dry-run
```

The Beaker training defaults follow [Steven’s release manifest](https://github.com/wu-ming233/prime-rl/blob/47e090f99/configs/experiments/search-agent-science100-legacy-bf16-mask400-sec200/run.yaml): Holmes, workspace `ai2/oe-agents-holmes`, budget `ai2/oe-omai`, urgent priority, eight-hour minimum runtime, and `oe-adapt-default` at `/weka`. For online W&B logging, add your workspace secret reference to the workload YAML. The standalone training task expects separately deployed tool and judge services. Steven’s coupled service recovery and three-retry policy require a lifecycle controller; this launcher uses fresh runs with automatic resume disabled.

Each workload has its own Beaker experiment: [BrowseComp](deployment/beaker/browsecomp.yaml), [SEC100](deployment/beaker/sec100.yaml), [Science100](deployment/beaker/science100.yaml), and [two-node smoke](deployment/beaker/two-node.yaml). The Bash launcher selects the YAML matching the TOML filename, saves the rendered experiment to `launch/beaker-experiment.yaml`, and calls `beaker experiment create`. Edit that workload file to change its scheduling or allocation.

Beaker starts one synchronized replica per node and mounts the named Weka volume at `/weka`. Use an output directory writable by the training image user. The training image on both schedulers must contain the pinned Prime-RL installation.

Both launchers take a fresh shared output path, snapshot the recipe and worker in `launch/`, and write component configs to `configs/` and per-node logs to `logs/`. The first trainer node hosts the orchestrator and inference router. The inference nodes serve the policy. Nodes must be able to reach each other over the job network.

For a release recipe, provide its Verifiers environment, datasets, starting checkpoints, judge, and tool services first. Its loopback tool URLs require the gateway on the orchestrator node or a config edited to use a reachable gateway URL.

## Training services

The release configs call the gateway at `http://127.0.0.1:1212`. LiteRegistry 1.0.63 publishes the active Redis address in a SQLite head registry. The gateway and workers resolve Redis through that file. Redis stores their registrations and heartbeats. The terminal runs commands on supplied text, and the web search worker uses Serper for queries and Jina for page fetches. Export `SERPER_API_KEY` and `JINA_API_KEY` before starting web search.

Training starts 32 terminal workers by default. Set `TERMINAL_REPLICAS` to change the count. Native and Apptainer workers use consecutive ports starting at 1220 (1220–1251 by default). Docker gives each worker its own container address on port 1213.

### Native CPU services with uv

Run from `drtulu2-training/` on a Linux machine. The host needs Redis and the terminal commands used by your workloads. On Debian or Ubuntu, install them with `sudo apt-get install redis-server redis-tools ripgrep jq pandoc gawk`. If the package starts a system Redis, choose a free port for this deployment.

Install uv if needed, then create the service environment:

```bash
python3 -m pip install --user 'uv==0.12.22'  # if uv is missing
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-services.txt
```

Run this block in one shell on a private job network. The workers advertise the machine hostname, which must resolve locally. Export your web credentials in that shell first.

```bash
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
mkdir -p -m 700 head-state
export HEAD_REGISTRY="sqlite://$PWD/head-state/head.sqlite3"
export REGISTRY_PATH="head+$HEAD_REGISTRY"
.venv/bin/literegistry redis --runtime=local --foreground=True --port=6379 \
  --advertise_host=127.0.0.1 --head_registry="$HEAD_REGISTRY" & redis_pid=$!
.venv/bin/uvicorn gateway:create_app --factory --host 127.0.0.1 --port 1212 & gateway_pid=$!
PATH="$PWD/.venv/bin:$PATH" DRTULU2_TERMINAL_REGISTRY="$REGISTRY_PATH" \
  ./launch_terminals.sh & terminal_pid=$!
.venv/bin/python -m literegistry.services.search_server --host=0.0.0.0 --port=1214 \
  --registry="$REGISTRY_PATH" --cache_ttl=0 & search_pid=$!
.venv/bin/python tests/smoke_web_services.py
```

Stop these processes with `kill "$search_pid" "$terminal_pid" "$gateway_pid" "$redis_pid"`.

**Docker**. Build the CPU service image and launch the stack from this directory. The service containers mount the same named volume at `/state`. Set `HEAD_REGISTRY` to choose a SQLite filename inside that volume.

```bash
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
export HEAD_REGISTRY=sqlite:///state/head.sqlite3
docker compose build gateway
docker compose --profile web up -d
docker compose exec redis literegistry summary --head_registry="$HEAD_REGISTRY"
```

Stop the stack with `docker compose --profile web down`.

**Apptainer**. Build the CPU image with `apptainer build --fakeroot drtulu2-gateway.sif gateway.def`. Run the following commands in separate shells on the same node from the same directory. Choose a job-private writable directory for the shared head file and Redis persistence. The workers advertise the node hostname, so it must resolve to an interface reachable by the gateway. Restrict worker ports to the job network.

```bash
mkdir -p -m 700 head-state
apptainer exec --bind "$PWD/head-state:/state" drtulu2-gateway.sif literegistry redis \
  --runtime=local --foreground=True --port=6379 --advertise_host=127.0.0.1 \
  --head_registry=sqlite:///state/head.sqlite3
```

```bash
REGISTRY_PATH=head+sqlite:///state/head.sqlite3 TIMEOUT=800 JUDGE_TIMEOUT=800 \
  apptainer run --bind "$PWD/head-state:/state" drtulu2-gateway.sif --host 127.0.0.1 --port 1212
```

```bash
DRTULU2_TERMINAL_REGISTRY=head+sqlite:///state/head.sqlite3 \
  apptainer exec --bind "$PWD/head-state:/state" drtulu2-gateway.sif bash /app/launch_terminals.sh /app
```

```bash
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
apptainer exec --bind "$PWD/head-state:/state" drtulu2-gateway.sif python -m literegistry.services.search_server \
  --host=0.0.0.0 --port=1214 --registry=head+sqlite:///state/head.sqlite3 --cache_ttl=0
```

Check the gateway and terminal with either runtime.

```bash
curl -fsS http://127.0.0.1:1212/health
curl -fsS http://127.0.0.1:1212/terminal -H 'Content-Type: application/json' \
  -d '{"command":"head -n 1","contents":"first\nsecond\n"}'
```

Run `python3 tests/smoke_web_services.py` to verify a live query, page fetch, and terminal round trip through the gateway.

For model grading, register a judge worker under the recipe’s `judge_model_path`. For local corpus retrieval, register the matching corpus worker and set `LOCAL_SEARCH_SERVICE_NAME` on the gateway.

## Run configs

The three release recipes run in checkpoint order: [BrowseComp](configs/browsecomp.toml) → [SEC100](configs/sec100.toml) → [Science100](configs/science100.toml).

The training build uses the fork’s `Dockerfile.cuda` at [Prime-RL `171c669da`](https://github.com/goncalorafaria/prime-rl/commit/171c669dac1c83b35559b4adbedf113569eb5579).

The port drops unsupported settings, including prompt-group preservation, checkpoint retention extensions, and the optional DPPO ratio cap. Original learning rates, KL coefficients, DPPO mask thresholds, environment arguments, and paths are preserved wherever specified.

All recipes specify multi-node deployment. Supply your cluster’s Slurm configuration and dataset, checkpoint, and environment paths before launching.

[Evaluation recipes and checkpoint sequence](../drtulu2-client/drtulu2/configs/README.md)
