"""P25 recalls many stored images in turn with constrained sparsemax.

Local coursework implementation of free recall (Algorithm 1) from
Santos et al. (2025), Hopfield-Fenchel-Young Networks.
https://www.jmlr.org/papers/v26/24-1961.html
"""

from pathlib import Path
import sys

import numpy as np


SHARED = Path(__file__).resolve().parent / 'shared'
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

from coursework_circuits_visible import run_circuit
from coursework_runner import run
from run_benchmark import corrupted, flip_mask
from run_circuits_structure import DATASETS, emit, generated_banks


BETA = 0.1
INNER_STEPS = 20
MEMORY_LOADS = (12, 24, 48)


def constrained_sparsemax(scores, allowance):
    """Project onto 0 <= weight <= allowance with the weights adding up to 1."""
    if allowance.sum() < 1.0 - 1e-10:
        raise ValueError('The remaining allowance is less than 1')
    scores = scores - np.max(scores)
    low = (scores - allowance).min()
    high = scores.max()
    for _ in range(60):
        threshold = (low + high) / 2
        if np.clip(scores - threshold, 0, allowance).sum() > 1.0:
            low = threshold
        else:
            high = threshold
    return np.clip(scores - (low + high) / 2, 0, allowance)


def free_recall(memory, query, constrained):
    """Recall one memory per outer step; track the distinct IDs seen so far."""
    allowance = np.ones(len(memory))
    observed = set()
    for step in range(1, len(memory) + 1):
        for _ in range(INNER_STEPS):
            weights = constrained_sparsemax(BETA * (memory @ query), allowance)
            next_query = weights @ memory
            settled = np.max(np.abs(next_query - query)) < 1e-11
            query = next_query
            if settled:
                break
        if constrained:
            # Used-up memories lose their allowance, so recall moves on to others.
            allowance = np.maximum(allowance - weights, 0)
        peak = weights.max()
        tied = np.flatnonzero(peak - weights < 1e-7)
        picked = int(tied[0])
        observed.add(picked)
        yield step, {
            'unique_memory_ratio': len(observed) / len(memory),
            'unique_recall_count': len(observed),
            'positive_weights': np.count_nonzero(weights > 1e-7),
            'dominant_memory_index': picked,
            'dominant_memory_weight': peak,
            'dominant_weight_tie_count': len(tied),
        }


def simulate_free_recall(images, rows):
    """Compare constrained sparsemax with ordinary sparsemax from the same cue."""
    task = 'Constrained sparsemax free recall'
    for size, bank, pair, rng in generated_banks(images, MEMORY_LOADS):
        masks = {noise: flip_mask((1, 784), noise, rng)[0] for noise in (0.0, 0.2)}
        for data, memories in zip(DATASETS, pair):
            memory = memories.astype(float)
            for noise, mask in masks.items():
                initial = corrupted(memory[0], mask)
                for variant, constrained in (('bounded_sparsemax', True), ('ordinary_sparsemax', False)):
                    for step, metrics in free_recall(memory, initial.copy(), constrained):
                        emit(rows, 'P25', task, data, variant, bank, noise, size, step, metrics)


def experiment(output_dir):
    return run_circuit('P25', simulate_free_recall, output_dir, group='structured')


if __name__ == '__main__':
    run('P25', experiment)
