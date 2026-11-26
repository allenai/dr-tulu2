# DR Tulu 2 configs

[browsecomp-plus.json](browsecomp-plus.json) supplies the defaults for the installed Verifiers environment and `eval.sh generate`.

## Live-web evaluation questions

| Benchmark | Questions | Handoff JSONL | Source split |
| --- | ---: | --- | --- |
| BrowseComp | 1,266 | [browsecomp-1266.jsonl](evaluations/data/browsecomp-1266.jsonl) | [rl-rag-2/browsecomp](https://huggingface.co/datasets/rl-rag-2/browsecomp), train |
| FinSearchComp | 391 | [finsearchcomp.jsonl](evaluations/data/finsearchcomp.jsonl) | [rl-rag-2/finsearchcomp](https://huggingface.co/datasets/rl-rag-2/finsearchcomp), train (T2 and T3) |
| FrontierScience-Research | 59 | [frontierscience-research.jsonl](evaluations/data/frontierscience-research.jsonl) | [rl-rag-2/frontierscience](https://huggingface.co/datasets/rl-rag-2/frontierscience), research |

## Additional handoff benchmarks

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

These YAMLs preserve the handoff evaluation settings. The client CLI currently supports BrowseComp, BrowseComp-Plus, FinSearchComp, and FrontierScience-Research.

## Handoff recipes

The release followed the BrowseComp mask step 400 → SEC100 v2 step 200 → Science100 step 100 checkpoint sequence.

| Stage | Training | Evaluation |
| --- | --- | --- |
| BrowseComp | [Mask training](experiments/search-agent-001-3-mask/rl.toml) | [Released policy on BrowseComp-Plus BM25](evaluations/horizons-1117-20261117/bcp-legacy-bm25.yaml) |
| SEC100 v2 | [SEC training from BC step 400](experiments/search-agent-sec100-v2-legacy-bf16-lr4e-6-mask400/rl.toml) | [SEC step 200 on FinSearchComp, BrowseComp, and FrontierScience Research](evaluations/sec100-mask400-web-rawjina-20261114/) |
| Science100 | [Science training from SEC step 200](experiments/search-agent-science100-legacy-bf16-mask400-sec200/rl.toml) | [Science step 100 on the three web benchmarks](evaluations/science100-mask400-sec200-web-rawjina-20261116/) |
| FrontierScience | [Initial and R2 training](experiments/search-agent-frontier-science-001/) | R2 step 140 on [Olympiad](evaluations/frontier-science-001-r2-step140-frontierscience-olympiad-web-256k.yaml) and [Research](evaluations/frontier-science-001-r2-step140-frontierscience-research-web-256k.yaml) |

The TOML and YAML recipes use the handoff’s trainer and Beaker launcher. To reproduce a run, supply its datasets, checkpoints, tool services, and credentials, and adapt the original Weka paths to your deployment. Supporting prompt files and saved evaluation configs retain the handoff directory layout.
