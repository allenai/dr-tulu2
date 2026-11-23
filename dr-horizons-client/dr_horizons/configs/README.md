# DR-Horizons configs

[browsecomp-plus.json](browsecomp-plus.json) supplies the defaults for the installed Verifiers environment and `eval.sh generate`.

## Handoff recipes

The files under `experiments/` and `evaluations/` preserve Steven’s configs from [prime-rl at 47e090f99](https://github.com/wu-ming233/prime-rl/tree/47e090f9991892b3cd271abf4dc9c7732e857a01/configs). The release followed the BrowseComp mask step 400 → SEC100 v2 step 200 → Science100 step 100 checkpoint sequence.

| Stage | Training | Evaluation |
| --- | --- | --- |
| BrowseComp | [Mask training](experiments/search-agent-001-3-mask/rl.toml) | [Released policy on BrowseComp-Plus BM25](evaluations/horizons-1117-20261117/bcp-legacy-bm25.yaml) |
| SEC100 v2 | [SEC training from BC step 400](experiments/search-agent-sec100-v2-legacy-bf16-lr4e-6-mask400/rl.toml) | [SEC step 200 on FinSearchComp, BrowseComp, and FrontierScience Research](evaluations/sec100-mask400-web-rawjina-20261114/) |
| Science100 | [Science training from SEC step 200](experiments/search-agent-science100-legacy-bf16-mask400-sec200/rl.toml) | [Science step 100 on the three web benchmarks](evaluations/science100-mask400-sec200-web-rawjina-20261116/) |
| FrontierScience | [Initial and R2 training](experiments/search-agent-frontier-science-001/) | R2 step 140 on [Olympiad](evaluations/frontier-science-001-r2-step140-frontierscience-olympiad-web-256k.yaml) and [Research](evaluations/frontier-science-001-r2-step140-frontierscience-research-web-256k.yaml) |

The TOML and YAML recipes use the handoff’s trainer and Beaker launcher. To reproduce a run, supply its datasets, checkpoints, tool services, and credentials, and adapt the original Weka paths to your deployment. Supporting prompt files and saved evaluation configs retain the handoff directory layout.
