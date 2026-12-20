"""P07. Storkey's incremental learning rule (1997).

Paper: https://doi.org/10.1007/BFb0020196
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


def fit_storkey(patterns):
    """Add one pattern at a time, correcting each weight with local fields."""
    patterns = _bipolar_rows(patterns, "patterns")
    dimension = patterns.shape[1]
    weights = np.zeros((dimension, dimension), dtype=np.float64)
    for pattern in patterns:
        field = np.einsum("ij,j->i", weights, pattern)
        # Storkey's local field excludes both endpoints of the weight.
        # The diagonal is zero. Expanding the other exclusion at both
        # endpoints adds 2 * weights because the pattern entries are ±1.
        correction = np.outer(pattern, field)
        weights += (
            np.outer(pattern, pattern) - (correction + correction.T) + 2.0 * weights
        ) / dimension
        np.fill_diagonal(weights, 0.0)
    return weights


def recall(weights, cues, order):
    """Use the shared binary update so only the learning rule changes."""
    return recall_classical(weights, cues, order, SWEEPS)


def experiment(output_dir):
    method = Method(fit_storkey, recall, {
        "learning_rule": "storkey", "max_sweeps": SWEEPS,
    })
    return run_recall("P07", "Storkey rule", method, output_dir)


if __name__ == "__main__":
    run("P07", experiment)
