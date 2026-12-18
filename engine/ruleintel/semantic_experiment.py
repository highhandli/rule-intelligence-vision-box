"""Compatibility entry point for the retired r9 experiment.

r9's single-guess semantic induction violated the r10 no-prior-smuggling
constraint.  The executable experiment is therefore the r10 oracle-selection
harness; this wrapper keeps the old import path explicit about the supersession.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .hypothesis_experiment import WHOLE_SHA256, run_r10_experiment


def verify_whole_corpus(path: str | Path = "r8_corpus.json") -> bool:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == WHOLE_SHA256


def run_r9_experiment(corpus_path: str = "r8_corpus.json", **oracle_and_validation: Any) -> dict[str, Any]:
    result = run_r10_experiment(corpus_path, **oracle_and_validation)
    result["supersession_notice"] = "r9 hard-coded formulas retired; output uses r10 hypothesis spaces plus oracle selection"
    return result
