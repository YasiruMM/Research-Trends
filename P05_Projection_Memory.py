"""P05. Kanter and Sompolinsky's projection memory (1987).

Paper: https://doi.org/10.1103/PhysRevA.35.380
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


def fit_projection(patterns):
    """Build a projector onto the stored-pattern row space, then zero its diagonal.

    For independent rows X the projector is X.T @ inv(X @ X.T) @ X. SVD
    computes the same row-space projector using an orthonormal basis and
    supports the pseudoinverse extension when rows are dependent.
    """
    patterns = _bipolar_rows(patterns, "patterns")
    _, singular_values, directions = np.linalg.svd(patterns, full_matrices=False)
    tolerance = np.finfo(patterns.dtype).eps * max(patterns.shape) * singular_values[0]
    row_basis = directions[singular_values > tolerance]
    weights = row_basis.T @ row_basis
    np.fill_diagonal(weights, 0.0)
    return weights


def recall(weights, cues, order):
    """Use the shared asynchronous binary update with projection weights."""
    return recall_classical(weights, cues, order, SWEEPS)


def experiment(output_dir):
    method = Method(fit_projection, recall, {
        "projection": "SVD row-space projector with zero diagonal", "max_sweeps": SWEEPS,
    })
    return run_recall("P05", "Projection memory", method, output_dir)


if __name__ == "__main__":
    run("P05", experiment)
