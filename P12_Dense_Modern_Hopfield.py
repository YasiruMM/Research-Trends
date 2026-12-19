"""P12. Continuous (dense) modern Hopfield retrieval, Ramsauer et al. (2021).

Paper: https://arxiv.org/abs/2008.02217 (Hopfield Networks is All You Need)
The stored patterns are kept as the memory matrix. Each update scores the
current state against every memory, turns the scores into softmax weights and
moves the state to the weighted sum of the memories (the attention update).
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


def softmax_rows(scores):
    """Row-wise softmax of scores that are already shifted to a maximum of 0."""
    unnormalised = np.exp(scores)
    return unnormalised / np.sum(unnormalised, axis=1, keepdims=True)


def fit_memory(patterns):
    """Modern Hopfield memory has no learning step: it stores the patterns."""
    return _bipolar_rows(patterns, "patterns").copy()


def make_recall(beta_scale):
    def recall(memories, cues, order):
        """Repeat xi <- X^T softmax(beta X xi) for a fixed number of updates."""
        states = _bipolar_rows(cues, "cues")
        beta = beta_scale / memories.shape[1]
        for _ in range(MODERN_STEPS):
            similarities = states @ memories.T
            # Centre each row before scaling so the exponentials cannot overflow.
            shifted = similarities - np.max(similarities, axis=1, keepdims=True)
            weights = softmax_rows(beta * shifted)
            states = weights @ memories
        return states
    return recall


def experiment(output_dir):
    print("Tuning the softmax scale on the MNIST training split.", flush=True)
    scale = tune_scale(sparse=False)
    print(f"Chosen scale: {scale:g} (beta = {scale:g} / 784)", flush=True)
    method = Method(fit_memory, make_recall(scale), {
        "update": "softmax", "updates": MODERN_STEPS, "score_scale": scale,
        "beta": scale / 784,
    })
    return run_recall("P12", "Dense modern Hopfield", method, output_dir)


if __name__ == "__main__":
    run("P12", experiment)
