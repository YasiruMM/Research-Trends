"""P03. Hopfield's binary recurrent network (1982).

Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/
"""

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT / "shared"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from coursework_recall import Method, run_recall
from coursework_runner import run
from recall_models import _bipolar_rows, recall_classical
from run_benchmark import SWEEPS


def fit_hebbian(patterns):
    """Sum stored-pattern outer products and remove self-connections."""
    patterns = _bipolar_rows(patterns, "patterns")
    dimension = patterns.shape[1]
    weights = (patterns.T @ patterns) / dimension
    np.fill_diagonal(weights, 0.0)
    return weights


def recall(weights, cues, order):
    """Update individual neurons in the shared benchmark order."""
    return recall_classical(weights, cues, order, SWEEPS)


def experiment(output_dir):
    method = Method(fit_hebbian, recall, {
        "learning_rule": "hebbian", "max_sweeps": SWEEPS,
    })
    return run_recall("P03", "Binary Hopfield", method, output_dir)


if __name__ == "__main__":
    run("P03", experiment)
