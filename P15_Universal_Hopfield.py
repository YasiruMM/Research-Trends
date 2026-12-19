"""P15. Universal Hopfield retrieval with Manhattan similarity, Millidge et al. (2022).

Paper: https://proceedings.mlr.press/v162/millidge22a.html
Recall is split into three stages: similarity (score each memory), separation
(sharpen the scores) and projection (turn the weights back into an image).
Here similarity is reciprocal Manhattan distance and separation is softmax.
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
from nonlinear_universal import _matching_rows


# The scores in each row add up to 1, so the gaps between them are tiny and
# the softmax needs a large scale. This is the value used for the coursework.
BETA = 30_000.0


def fit_memory(patterns):
    """There is no learning step: the stored patterns are the memory."""
    return np.asarray(patterns, dtype=np.float64)


def manhattan_similarity(query, memory):
    """Stage 1: score each memory by 1 / distance, then normalise each row."""
    # For +/-1 pixels the Manhattan distance equals width - dot product.
    distance = query.shape[1] - (query @ memory.T)
    exact = distance == 0
    inverse = np.divide(1.0, distance, out=np.zeros_like(distance), where=~exact)
    # An identical memory has distance 0, so it takes all of the score.
    matches = exact.any(axis=1)
    inverse[matches] = exact[matches]
    return inverse / inverse.sum(axis=1, keepdims=True)


def softmax_separation(similarity):
    """Stage 2: sharpen the scores so the best match stands out."""
    weights = np.exp(BETA * (similarity - similarity.max(axis=1, keepdims=True)))
    return weights / weights.sum(axis=1, keepdims=True)


def recall_universal(patterns, cues, order):
    """Apply similarity, separation and projection once."""
    memory, query = _matching_rows(patterns, cues)
    weights = softmax_separation(manhattan_similarity(query, memory))
    return weights @ memory  # Stage 3: projection


def experiment(output_dir):
    method = Method(fit_memory, recall_universal, {
        "similarity": "normalised reciprocal Manhattan distance",
        "separation": "softmax", "updates": 1, "beta": BETA,
    })
    return run_recall("P15", "Universal Hopfield (Manhattan)", method, output_dir)


if __name__ == "__main__":
    run("P15", experiment)
