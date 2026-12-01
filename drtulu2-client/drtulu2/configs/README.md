# DR Tulu 2 configs

[browsecomp-plus.json](browsecomp-plus.json) supplies the defaults for the installed Verifiers environment and `eval.sh generate`.

The released checkpoint for evaluation is [allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B).

## Live-web evaluation questions

| Benchmark | Questions | Question file | Source split |
| --- | ---: | --- | --- |
| BrowseComp | 1,266 | [browsecomp-1266.jsonl](evaluations/data/browsecomp-1266.jsonl) | [rl-rag-2/browsecomp](https://huggingface.co/datasets/rl-rag-2/browsecomp), train |
| FinSearchComp | 391 | [finsearchcomp.jsonl](evaluations/data/finsearchcomp.jsonl) | [rl-rag-2/finsearchcomp](https://huggingface.co/datasets/rl-rag-2/finsearchcomp), train (T2 and T3) |
| FrontierScience-Research | 59 | [frontierscience-research.jsonl](evaluations/data/frontierscience-research.jsonl) | [rl-rag-2/frontierscience](https://huggingface.co/datasets/rl-rag-2/frontierscience), research |

## Additional benchmarks

| Benchmark | Questions | Data | Released checkpoint eval config |
| --- | ---: | --- | --- |
| BrowseComp-Plus | 830 | [JSONL](evaluations/data/browsecomp-plus-830.jsonl) | [YAML](evaluations/horizons-1117-20261117/bcp-legacy-bm25.yaml) |
| SEAL-0 | 111 | [JSONL](evaluations/data/text-benchmarks-20261023/seal0.jsonl) | [YAML](evaluations/horizons-1117-20261117/seal0.yaml) |
| GAIA (text) | 127 | [JSONL](evaluations/data/text-benchmarks-20261023/gaia-text.jsonl) | [YAML](evaluations/horizons-1117-20261117/gaia-text.yaml) |
| DeepSearchQA | 900 | [JSONL](evaluations/data/text-benchmarks-20261109/deepsearchqa.jsonl) | [YAML](evaluations/horizons-1117-20261117/deepsearchqa.yaml) |
| HLE (text) | 2,158 | [JSONL](evaluations/data/text-benchmarks-20261113/hle-text.jsonl) | [YAML](evaluations/horizons-1117-20261117/hle-text.yaml) |
| HSCodeComp | 632 | [JSONL](evaluations/data/text-benchmarks-20261115/hscodecomp.jsonl) | [YAML](evaluations/horizons-1117-20261117/hscodecomp-full.yaml) |
| HSCodeComp sample | 100 | [JSONL](evaluations/data/text-benchmarks-20261115/hscodecomp-random100.jsonl) | [YAML](evaluations/horizons-1117-20261117/hscodecomp-random100.yaml) |
| WideSearch English | 100 | [JSONL](evaluations/data/text-benchmarks-20261113/widesearch-en.jsonl) | [YAML](evaluations/horizons-1117-20261117/widesearch-en.yaml) |
| WideSearch Chinese | 100 | [JSONL](evaluations/data/text-benchmarks-20261113/widesearch-zh.jsonl) | [YAML](evaluations/horizons-1117-20261117/widesearch-zh.yaml) |

GAIA also has a [request that blocks benchmark copies](evaluations/horizons-1117-20261117/gaia-text-copies-blocked.yaml). SEAL-0 has [revised grading references](evaluations/data/seal0-20261104/README.md) for the same 111 questions. The HLE baseline uses a verified-gold split and a remaining-question split; their score denominators differ from the full HLE request.

Use the benchmark name with `eval.sh generate --benchmark NAME` or `run_eval.sh docker generate NAME …`. The client selects the bundled questions, and grading reads the benchmark from the run. Use `--questions FILE` with the Python CLI to supply a matching JSONL instead.

| Benchmark | CLI names |
| --- | --- |
| BrowseComp and BrowseComp-Plus | `browsecomp`, `browsecomp-plus` |
| FinSearchComp | `finsearchcomp` |
| FrontierScience | `frontierscience-research`, `frontierscience-olympiad` |
| SEAL-0 | `seal0` (October references), `seal0-revised` (November references) |
| GAIA and DeepSearchQA | `gaia-text`, `deepsearchqa` |
| HLE | `hle-text`, `hle-verified-gold-text`, `hle-text-remaining1584` |
| HSCodeComp | `hscodecomp`, `hscodecomp-random100` |
| WideSearch | `widesearch-en`, `widesearch-zh` |

HSCodeComp scores HS code prefixes at 2, 4, 6, 8, and 10 digits. GAIA uses the release’s GPT-4.1 semantic judge. DeepSearchQA grades answer sets. WideSearch grades tables with the official scorer at commit `9825ba7` and its pinned GPT-4.1 judge. Its first grading run needs Git, uv, and network access to GitHub, Hugging Face, and OpenAI. Each WideSearch grading invocation scores the selected questions afresh.

## Training recipe

The release followed the BrowseComp mask step 400 → SEC100 v2 step 200 → Science100 step 100 checkpoint sequence.

| Stage | Training | Evaluation |
| --- | --- | --- |
| BrowseComp | [Mask training](../../../drtulu2-training/configs/browsecomp.toml) | [Released policy on BrowseComp-Plus BM25](evaluations/horizons-1117-20261117/bcp-legacy-bm25.yaml) |
| SEC100 v2 | [SEC training from BC step 400](../../../drtulu2-training/configs/sec100.toml) | [SEC step 200 on FinSearchComp, BrowseComp, and FrontierScience Research](evaluations/sec100-mask400-web-rawjina-20261114/) |
| Science100 | [Science training from SEC step 200](../../../drtulu2-training/configs/science100.toml) | [Science step 100 on the three web benchmarks](evaluations/science100-mask400-sec200-web-rawjina-20261116/) |
| FrontierScience | [Initial and R2 training](experiments/search-agent-frontier-science-001/) | R2 step 140 on [Olympiad](evaluations/frontier-science-001-r2-step140-frontierscience-olympiad-web-256k.yaml) and [Research](evaluations/frontier-science-001-r2-step140-frontierscience-research-web-256k.yaml) |

The three release TOMLs run with the trainer in this repository. The BrowseComp questions are included. Supply the stage checkpoints and external datasets at the paths in each recipe. The published training environments are [General Web](https://huggingface.co/datasets/allenai/dr-tulu2-web), [Finance](https://huggingface.co/datasets/allenai/dr-tulu2-finance), and [Science](https://huggingface.co/datasets/allenai/dr-tulu2-science). See the [training guide](../../../drtulu2-training/README.md) for launch commands.
