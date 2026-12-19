"""P09. Demircigil et al.'s exponential dense memory (2017).

Paper and exponential update: https://arxiv.org/abs/1702.01929
The coursework tests finite MNIST banks and matched shuffled controls.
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
from run_benchmark import SWEEPS


def store_patterns(bank):
    """Retain the individual memory patterns used in the exponential energy."""
    return np.asarray(bank, dtype=np.float64)


def dominant_memories(overlap):
    """Find cases in which one memory determines every bit in the next sweep."""
    best = overlap.argmax(axis=1)
    if overlap.shape[1] == 1:
        return best, np.ones(len(overlap), dtype=bool)
    runner_up = np.partition(overlap, -2, axis=1)[:, -2]
    gap = overlap[np.arange(len(overlap)), best] - runner_up
    # Dropping the bit about to change reduces the gap by at most two. A
    # sufficiently large remaining gap makes the top exponential term
    # outweigh all others. Assigning that memory then equals the full sweep.
    return best, gap > 2 + np.log(overlap.shape[1] - 1)


def signed_exponential_field(excluded_overlaps, column):
    """Evaluate the sign of the exponential local field stably."""
    scores = excluded_overlaps - excluded_overlaps.max(axis=1, keepdims=True)
    field = np.einsum("ij,j->i", np.exp(scores), column)
    # If the largest terms cancel, group equal overlaps before rescaling.
    for row in np.flatnonzero(np.abs(field) < 1e-13):
        values, inverse = np.unique(excluded_overlaps[row], return_inverse=True)
        coefficients = np.bincount(inverse, weights=column)
        remaining = coefficients != 0
        if remaining.any():
            values = values[remaining]
            field[row] = np.exp(values - values[-1]) @ coefficients[remaining]
        else:
            field[row] = 0
    return field


def recall_exponential_dam(patterns, cues, order):
    """Minimise the F(x)=exp(x) energy in successive single-bit updates."""
    memory, initial = _matching_rows(patterns, cues)
    order = np.asarray(order)
    width = initial.shape[1]
    if (order.shape != (width,) or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(width))):
        raise ValueError("order must permute the coordinate indices")

    states = initial.copy()
    active = np.arange(len(states))
    for _ in range(SWEEPS):
        if not active.size:
            break
        trial = states[active]
        overlap = trial @ memory.T
        winner, certified = dominant_memories(overlap)
        states[active[certified]] = memory[winner[certified]]
        active = active[~certified]
        if not active.size:
            break
        trial = trial[~certified]
        overlap = overlap[~certified]
        before = trial.copy()
        for coordinate in order:
            column = memory[:, coordinate]
            old_bit = trial[:, coordinate]
            # Remove the current bit's contribution before comparing the
            # two possible new values. An exact field tie keeps the bit.
            without_bit = overlap - old_bit[:, None] * column
            field = signed_exponential_field(without_bit, column)
            new_bit = np.where(field > 0, 1., np.where(field < 0, -1., old_bit))
            overlap = without_bit + new_bit[:, None] * column
            trial[:, coordinate] = new_bit
        states[active] = trial
        active = active[np.any(trial != before, axis=1)]
    return states


def experiment(output_dir):
    method = Method(store_patterns, recall_exponential_dam, {
        "exponential_energy": "F(x)=exp(x)", "max_asynchronous_sweeps": SWEEPS,
    })
    return run_recall("P09", "Exponential dense memory", method, output_dir)


if __name__ == "__main__":
    run("P09", experiment)
