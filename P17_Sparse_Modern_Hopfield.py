"""P17. Sparse modern Hopfield retrieval, Hu et al. (2023).

Paper: https://arxiv.org/abs/2309.12673 (On Sparse Modern Hopfield Model)
Same update as P12, but softmax is replaced by sparsemax. Sparsemax projects
the scores onto the probability simplex, so weak matches get exactly zero
weight and only a few memories contribute to the retrieved state.
"""

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT / "shared"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from coursework_modern import tune_scale
from coursework_recall import Method, run_recall
from coursework_runner import run
from recall_models import _bipolar_rows
from run_benchmark import MODERN_STEPS


def sparsemax_rows(scores):
    """Euclidean projection of each score row onto the probability simplex."""
    ordered = np.sort(scores, axis=1)[:, ::-1]
    totals = np.cumsum(ordered, axis=1)
    ranks = np.arange(1, scores.shape[1] + 1)
    support = np.sum(1.0 + ranks * ordered > totals, axis=1)
    threshold = (totals[np.arange(len(scores)), support - 1] - 1.0) / support
    return np.maximum(scores - threshold[:, None], 0.0)


def fit_memory(patterns):
    """Like P12, the memory simply stores the patterns."""
    return _bipolar_rows(patterns, "patterns").copy()


def make_recall(beta_scale):
    def recall(memories, cues, order):
        """Repeat xi <- X^T sparsemax(beta X xi) for a fixed number of updates."""
        states = _bipolar_rows(cues, "cues")
        beta = beta_scale / memories.shape[1]
        for _ in range(MODERN_STEPS):
            similarities = states @ memories.T
            shifted = similarities - np.max(similarities, axis=1, keepdims=True)
            weights = sparsemax_rows(beta * shifted)
            states = weights @ memories
        return states
    return recall


def experiment(output_dir):
    print("Tuning the sparsemax scale on the MNIST training split.", flush=True)
    scale = tune_scale(sparse=True)
    print(f"Chosen scale: {scale:g} (beta = {scale:g} / 784)", flush=True)
    method = Method(fit_memory, make_recall(scale), {
        "update": "sparsemax", "updates": MODERN_STEPS, "score_scale": scale,
        "beta": scale / 784,
    })
    return run_recall("P17", "Sparse modern Hopfield", method, output_dir)


if __name__ == "__main__":
    run("P17", experiment)
