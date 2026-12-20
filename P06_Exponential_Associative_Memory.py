"""P06. Chiueh and Goodman's ideal exponential associative memory (1988).

Paper: https://doi.org/10.1109/ICNN.1988.23843
Parallel update in Equation 2 of the follow-up circuit paper:
https://papers.neurips.cc/paper_files/paper/1989/file/63dc7ed1010d3c3b8269faf0ba7491d4-Paper.pdf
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
from run_benchmark import MODERN_STEPS


def store_patterns(bank):
    """Retain each stored pattern for computing overlaps during recall."""
    return np.asarray(bank, dtype=np.float64)


def recall_ecam(patterns, cues, _order):
    """Weight memories by 2 raised to their overlap and update all bits at once."""
    memory, states = _matching_rows(patterns, cues)
    for _ in range(MODERN_STEPS):
        overlap = states @ memory.T
        # Scaling every weight of a cue by the same positive factor keeps
        # the threshold decisions identical and prevents exponential overflow.
        shifted = overlap - overlap.max(axis=1, keepdims=True)
        weights = np.exp2(shifted)
        new_states = np.where(weights @ memory >= 0, 1.0, -1.0)
        if np.array_equal(states, new_states):
            return new_states
        states = new_states
    return states


def experiment(output_dir):
    method = Method(store_patterns, recall_ecam, {
        "exponential_base": 2, "synchronous_steps": MODERN_STEPS,
    })
    return run_recall("P06", "Exponential associative memory", method, output_dir)


if __name__ == "__main__":
    run("P06", experiment)
