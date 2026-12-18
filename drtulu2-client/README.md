# DR Tulu 2 eval client

Run the following commands from `drtulu2-client/`. The GPU image serves the released model, [allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B), with vLLM. The CPU image runs search, the terminal, the Verifiers rollout driver, and the grader. [Training and evaluation configs](drtulu2/configs/README.md)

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

## Run an evaluation

Run these commands from `drtulu2-client/` on the same Linux node. Choose `docker` or `apptainer` and set `CHECKPOINT` to your local weights directory. The examples use Docker; use the same runtime in all three shells.

**1. Start the model on a GPU.** Leave this running. It serves vLLM at `127.0.0.1:8000`.

```bash
./launch_model.sh docker "$CHECKPOINT"
```

**2. Start the tools in a second shell.** Choose the backend for your benchmark.

| Benchmark | Docker | Apptainer |
| --- | --- | --- |
| All other benchmarks (live web) | `./launch_web_services.sh docker` | `./launch_web_services.sh apptainer` |
| BrowseComp-Plus (local BM25) | `./launch_services_docker.sh "$CORPUS" "$INDEX"` | `./launch_services_apptainer.sh "$CORPUS" "$INDEX"` |

For live web, export `SERPER_API_KEY` and `JINA_API_KEY` in the tools shell. Serper + Jina remain the default live-web backend.

To use the You.com backend instead, set `YDC_API_KEY` (a single key for both search and page fetching). The launcher detects `YDC_API_KEY` and automatically selects the You.com backend; Serper and Jina keys are not required in that case:

```bash
export YDC_API_KEY=<your You.com API key>
./launch_web_services.sh docker      # or apptainer
```

Optional endpoint overrides (only needed when pointing at a non-production endpoint):

```bash
export SEARCH_API_URL=https://ydc-index.io/v1/search
export YDC_EXTRACT_URL=https://ydc-index.io/v1/extract
```

These variables are forwarded to the service container by the launcher. Never echo API keys in shell output.

Live-web search filters Hugging Face sources. Page reads use Jina Reader’s default plain-text response (Serper backend) or You.com Extract (You.com backend), including the reported source URL, and check the destination before returning content. You.com Extract returns Markdown under `contents.full_page.markdown`; an empty or unsuccessful extraction is reported as unavailable rather than as an empty page.
Local BM25 serves the stored corpus text. It excludes documents hosted on `huggingface.co`, `hf.co`, and their subdomains from search and document reads.

**3. Generate and grade in a third shell.** This example runs 32 BrowseComp questions. The launcher selects the bundled question file and tool endpoints. Give each run a fresh directory. Omit `--limit` to run the full benchmark.

```bash
./run_eval.sh docker generate browsecomp "$CHECKPOINT" runs/bc32 --limit 32
# Export OPENAI_API_KEY in this shell before grading.
./run_eval.sh docker grade runs/bc32
```

With Apptainer, use `./launch_model.sh apptainer "$CHECKPOINT"` and `./run_eval.sh apptainer …`. Select a bundled benchmark or split from the config guide. Scores are written to `RUN_DIR/posthoc/`. Set `OPENAI_API_KEY` for model-judged benchmarks. FinSearchComp also reads its judge templates from Hugging Face. [Question files and release configs](drtulu2/configs/README.md)

For services on other nodes, pass reachable server roots with `--model-url`, `--search-url`, and `--terminal-url` after the generation arguments. The launchers default to loopback. The model launcher accepts vLLM options after the checkpoint, including `--host`, `--port`, and `--seed`.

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

Build the Web, Finance, and Science indexes from their released Hugging Face Parquet corpora. From `drtulu2-client/`, after building the services image:

```bash
./build_hf_indexes.sh docker all ../datastores
./launch_services_docker.sh ../datastores/web/corpus.sqlite ../datastores/web/bm25
```

Choose `web`, `finance`, or `science` to build one datastore. Use `apptainer` with the service SIF or `python` in a Java 21 service environment with `literegistry[bm25]==1.0.63`, `pyarrow`, and `huggingface-hub`. Export `HF_TOKEN` if access requires authentication. Each output directory contains the rebuilt `bm25/` index, the JSONL document shards, and `corpus.sqlite` for looking up document text by ID or URL. Keep these files together. Each build reads the pinned release’s `corpus/*.parquet` and needs a fresh destination for that dataset.

To index your own corpus, mount its directory and choose a new output path:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/../corpus/browsecomp-plus:/bcp" \
  drtulu2-services:local drtulu2.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt
```

For Apptainer, use `apptainer exec --bind "$PWD/../corpus/browsecomp-plus:/bcp" drtulu2.sif python -m drtulu2.services.build_index /bcp/corpus.jsonl /bcp/bm25-rebuilt`.

Run `python3 tests/smoke.py docker` or `python3 tests/smoke.py apptainer` to check search, page retrieval, and terminal output.
