"""Packaged question sets used for generation and dataset identity checks."""

from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "configs" / "evaluations" / "data"
QUESTIONS = {
    "browsecomp": "browsecomp-1266.jsonl",
    "browsecomp-plus": "browsecomp-plus-830.jsonl",
    "deepsearchqa": "text-benchmarks-20261109/deepsearchqa.jsonl",
    "finsearchcomp": "finsearchcomp.jsonl",
    "frontierscience-olympiad": "frontierscience-olympiad.jsonl",
    "frontierscience-research": "frontierscience-research.jsonl",
    "gaia-text": "text-benchmarks-20261023/gaia-text.jsonl",
    "hle-text": "text-benchmarks-20261113/hle-text.jsonl",
    "hle-text-remaining1584": "text-benchmarks-20261113/hle-text-remaining1584.jsonl",
    "hle-verified-gold-text": "text-benchmarks-20261023/hle-verified-gold-text.jsonl",
    "hscodecomp": "text-benchmarks-20261115/hscodecomp.jsonl",
    "hscodecomp-random100": "text-benchmarks-20261115/hscodecomp-random100.jsonl",
    "seal0": "text-benchmarks-20261023/seal0.jsonl",
    "seal0-revised": "seal0-20261104/seal0.jsonl",
    "widesearch-en": "text-benchmarks-20261113/widesearch-en.jsonl",
    "widesearch-zh": "text-benchmarks-20261113/widesearch-zh.jsonl",
}
