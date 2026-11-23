# DR-Horizons eval client

Run the following commands from `dr-horizons-client/`. The GPU image serves the model with vLLM. The CPU image runs search, the terminal, the Verifiers rollout driver, and the grader. [Training and evaluation configs](dr_horizons/configs/README.md)

## Prepare the images

Choose one runtime. Build on a Linux host and copy the images to the cluster if compute nodes lack internet access.

**Docker**

```bash
docker build -f Dockerfile.inference -t dr-horizons-inference .
docker build -t dr-horizons-services:local .
```

**Apptainer** (build on a host with fakeroot or administrator privileges)

```bash
apptainer pull dr-horizons-inference.sif docker://vllm/vllm-openai:v0.26.0-cu129
apptainer build --fakeroot dr-horizons.sif services.def
```

## Start the model

Set `CHECKPOINT` to the absolute path of the weights directory. Steven’s BrowseComp-Plus eval used `search-agent-science100-legacy-bf16-mask400-sec200/weights/step_100`. This starts vLLM 0.26.0+cu129 on one GPU at `127.0.0.1:8000`.

```bash
docker run --rm --gpus device=0 --network host --ipc=host \
  -v "${CHECKPOINT:?Set CHECKPOINT}:/model:ro" dr-horizons-inference /model
```

For Apptainer, run in your GPU allocation with the same launcher:

```bash
apptainer exec --nv --bind "${CHECKPOINT:?}:/model:ro,$PWD/serve.sh:/serve.sh:ro" \
  dr-horizons-inference.sif bash /serve.sh /model
```

The examples assume the actor, services and driver share a Linux node with a compatible NVIDIA driver. Across nodes, bind the servers to a reachable interface and pass their addresses with `--model-url`, `--search-url` and `--terminal-url`.

## Start search and terminal

**BrowseComp-Plus corpus.** In another shell, pass the corpus file and its matching BM25 index directory, in that order. Both tools listen on port 1214.

```bash
./launch_services_docker.sh ../corpus/browsecomp-plus/corpus.jsonl ../corpus/browsecomp-plus/bm25
```

For Apptainer:

```bash
./launch_services_apptainer.sh ../corpus/browsecomp-plus/corpus.jsonl ../corpus/browsecomp-plus/bm25
```

**Live web.** Export `SERPER_API_KEY` for search and `JINA_API_KEY` for page fetches in the shell that launches the worker. Use these services when running against the web:

```bash
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
docker run -d --rm --name dr-web-search -p 127.0.0.1:1214:8000 \
  -e SERPER_API_KEY -e JINA_API_KEY dr-horizons-services:local \
  literegistry.services.search_server --host=0.0.0.0 --port=8000 \
  --registry=sqlite:///tmp/web-search.sqlite3 --cache_ttl=0
docker run -d --rm --name dr-web-terminal -p 127.0.0.1:1215:8000 \
  dr-horizons-services:local uvicorn dr_horizons.services.terminal_app:create_terminal_app \
  --factory --host 0.0.0.0 --port 8000
```

With Apptainer, export the same keys and run each worker in its own shell:

```bash
apptainer exec dr-horizons.sif python -m literegistry.services.search_server \
  --host=127.0.0.1 --port=1214 --registry=sqlite:///tmp/web-search.sqlite3 --cache_ttl=0
apptainer exec dr-horizons.sif python -m uvicorn dr_horizons.services.terminal_app:create_terminal_app \
  --factory --host 127.0.0.1 --port 1215
```

For live web, append `--terminal-url http://127.0.0.1:1215` to the generation command below. Stop the workers with `docker stop dr-web-search dr-web-terminal`.

## Generate and grade

Set `CHECKPOINT` to the same weights directory, `QUESTIONS` to the absolute path of a JSONL file with `id`, `question`, and `answer` fields, and `RUNS` to an absolute directory writable by the container user (UID 10001 with Docker, your own UID with Apptainer). This example runs the first 32 questions. Use a fresh output directory for each run.

```bash
docker run --rm --network host --entrypoint /app/eval.sh \
  -v "${CHECKPOINT:?}:/model:ro" -v "${QUESTIONS:?}:/questions.jsonl:ro" -v "${RUNS:?}:/runs" \
  dr-horizons-services:local generate --model /model --questions /questions.jsonl \
  --output /runs/bcp32 --limit 32 --concurrency 8
```

Export `OPENAI_API_KEY` for GPT-4.1 grading:

```bash
: "${OPENAI_API_KEY:?Export OPENAI_API_KEY}"
docker run --rm -e OPENAI_API_KEY -v "${RUNS:?}:/runs" --entrypoint /app/eval.sh \
  dr-horizons-services:local grade --input-dir /runs/bcp32
cat "$RUNS/bcp32/posthoc/browsecomp/gpt-4.1/final-content/evaluation_summary.json"
```

With Apptainer, use the same inputs and exported grading key:

```bash
apptainer exec --bind "${CHECKPOINT:?}:/model:ro,${QUESTIONS:?}:/questions.jsonl:ro,${RUNS:?}:/runs" \
  dr-horizons.sif /app/eval.sh generate --model /model --questions /questions.jsonl \
  --output /runs/bcp32 --limit 32 --concurrency 8
apptainer exec --bind "${RUNS:?}:/runs" dr-horizons.sif /app/eval.sh grade --input-dir /runs/bcp32
```

## Local Python install

The fork installer pins `goncalorafaria/prime-rl@171c669da`, Verifiers `0.2.2.dev49`, and renderers `0.1.9.dev10`. The Dockerfile uses the same installer and [requirements](requirements.txt).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
./install_scripts/install_prime_rl_fork.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements.txt .
```

Use `./eval.sh generate --help` and `./eval.sh grade --help` for CLI options, or import the harness with `from dr_horizons import load_environment`.

## Build an index and test the services

To index your own corpus, mount its directory and choose a new output path:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/../corpus/browsecomp-plus:/bcp" \
  dr-horizons-services:local dr_horizons.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt
```

For Apptainer, use `apptainer exec --bind "$PWD/../corpus/browsecomp-plus:/bcp" dr-horizons.sif python -m dr_horizons.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt`.

Run `python3 tests/smoke.py docker` or `python3 tests/smoke.py apptainer` to check search, page retrieval, and terminal output.
