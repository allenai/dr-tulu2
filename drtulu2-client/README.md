# DR Tulu 2 eval client

Run the following commands from `drtulu2-client/`. The GPU image serves the model with vLLM. The CPU image runs search, the terminal, the Verifiers rollout driver, and the grader. [Training and evaluation configs](drtulu2/configs/README.md)

## Prepare the images

Choose one runtime. Build on a Linux host and copy the images to the cluster if compute nodes lack internet access.

**Docker**

```bash
docker build -f Dockerfile.inference -t drtulu2-inference .
docker build -t drtulu2-services:local .
```

**Apptainer** (build on a host with fakeroot or administrator privileges)

```bash
apptainer pull drtulu2-inference.sif docker://vllm/vllm-openai:v0.26.0-cu129
apptainer build --fakeroot drtulu2.sif services.def
```

## Start the model

Set `CHECKPOINT` to the absolute path of the weights directory. Steven’s BrowseComp-Plus eval used `search-agent-science100-legacy-bf16-mask400-sec200/weights/step_100`. This starts vLLM 0.26.0+cu129 on one GPU at `127.0.0.1:8000`.

```bash
docker run --rm --gpus device=0 --network host --ipc=host \
  -v "${CHECKPOINT:?Set CHECKPOINT}:/model:ro" drtulu2-inference /model
```

For Apptainer, run in your GPU allocation with the same launcher:

```bash
apptainer exec --nv --bind "${CHECKPOINT:?}:/model:ro,$PWD/serve.sh:/serve.sh:ro" \
  drtulu2-inference.sif bash /serve.sh /model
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
  -e SERPER_API_KEY -e JINA_API_KEY drtulu2-services:local \
  literegistry.services.search_server --host=0.0.0.0 --port=8000 \
  --registry=sqlite:///tmp/web-search.sqlite3 --cache_ttl=0
docker run -d --rm --name dr-web-terminal -p 127.0.0.1:1215:8000 \
  drtulu2-services:local uvicorn drtulu2.services.terminal_app:create_terminal_app \
  --factory --host 0.0.0.0 --port 8000
```

With Apptainer, export the same keys and run each worker in its own shell:

```bash
apptainer exec drtulu2.sif python -m literegistry.services.search_server \
  --host=127.0.0.1 --port=1214 --registry=sqlite:///tmp/web-search.sqlite3 --cache_ttl=0
apptainer exec drtulu2.sif python -m uvicorn drtulu2.services.terminal_app:create_terminal_app \
  --factory --host 127.0.0.1 --port 1215
```

For live web, append `--terminal-url http://127.0.0.1:1215` to the generation command below. Stop the workers with `docker stop dr-web-search dr-web-terminal`.

## Generate and grade

Set `CHECKPOINT` to the same weights directory, `QUESTIONS` to the absolute path of a JSONL file with `id`, `question`, and `answer` fields, and `RUNS` to an absolute directory writable by the container user (UID 10001 with Docker, your own UID with Apptainer). This example runs the first 32 questions. Use a fresh output directory for each run.

```bash
docker run --rm --network host --entrypoint /app/eval.sh \
  -v "${CHECKPOINT:?}:/model:ro" -v "${QUESTIONS:?}:/questions.jsonl:ro" -v "${RUNS:?}:/runs" \
  drtulu2-services:local generate --model /model --questions /questions.jsonl \
  --output /runs/bcp32 --limit 32 --concurrency 8
```

Export `OPENAI_API_KEY` for GPT-4.1 grading:

```bash
: "${OPENAI_API_KEY:?Export OPENAI_API_KEY}"
docker run --rm -e OPENAI_API_KEY -v "${RUNS:?}:/runs" --entrypoint /app/eval.sh \
  drtulu2-services:local grade --input-dir /runs/bcp32
cat "$RUNS/bcp32/posthoc/browsecomp/gpt-4.1/final-content/evaluation_summary.json"
```

With Apptainer, use the same inputs and exported grading key:

```bash
apptainer exec --bind "${CHECKPOINT:?}:/model:ro,${QUESTIONS:?}:/questions.jsonl:ro,${RUNS:?}:/runs" \
  drtulu2.sif /app/eval.sh generate --model /model --questions /questions.jsonl \
  --output /runs/bcp32 --limit 32 --concurrency 8
apptainer exec --bind "${RUNS:?}:/runs" drtulu2.sif /app/eval.sh grade --input-dir /runs/bcp32
```

For live-web evaluation, pass `--benchmark browsecomp`, `--benchmark finsearchcomp`, or `--benchmark frontierscience-research` to `generate` along with the matching [bundled question file](drtulu2/configs/README.md#live-web-evaluation-questions) and tool endpoints. The `grade` command selects GPT-4.1 for BrowseComp and FinSearchComp and the GPT-5 rubric judge for FrontierScience-Research. FinSearchComp and FrontierScience grading also require their Hugging Face reference splits or a populated datasets cache. The handoff uses 1,266 BrowseComp questions, 391 FinSearchComp questions, and 59 FrontierScience Research questions across five independently served engine seeds (42–46). [Question sources and builders](https://github.com/wu-ming233/prime-rl/blob/47e090f99/configs/evaluations/data/README.md)

## Local Python install

The fork installer pins `goncalorafaria/prime-rl@171c669da`, Verifiers `0.2.2.dev49`, and renderers `0.1.9.dev10`. The Dockerfile uses the same installer and [requirements](requirements.txt).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
./install_scripts/install_prime_rl_fork.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements.txt .
```

Use `./eval.sh generate --help` and `./eval.sh grade --help` for CLI options, or import the harness with `from drtulu2 import load_environment`.

## Build an index and test the services

To index your own corpus, mount its directory and choose a new output path:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/../corpus/browsecomp-plus:/bcp" \
  drtulu2-services:local drtulu2.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt
```

For Apptainer, use `apptainer exec --bind "$PWD/../corpus/browsecomp-plus:/bcp" drtulu2.sif python -m drtulu2.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt`.

Run `python3 tests/smoke.py docker` or `python3 tests/smoke.py apptainer` to check search, page retrieval, and terminal output.
