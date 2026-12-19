"""P22 recalls a pair of stored images from one mixed cue with SparseMAP.

Local coursework implementation of the k-subsets case (k = 2) from
Santos et al. (2024), Sparse and Structured Hopfield Networks.
https://proceedings.mlr.press/v235/santos24a.html
"""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np


SHARED = Path(__file__).resolve().parent / 'shared'
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

from coursework_circuits_visible import run_circuit
from coursework_runner import run
from run_benchmark import corrupted, flip_mask
from run_circuits_structure import DATASETS, dot_rows, emit, generated_banks


BETA = 0.1
UPDATES = 5
MEMORY_LOADS = (12, 24, 48)


def pair_weights(scores):
    """Project each row onto 0 <= weight <= 1 with the weights adding up to 2."""
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    low = (scores - 1.0).min(axis=-1, keepdims=True)
    high = scores.max(axis=-1, keepdims=True)
    for _ in range(60):
        threshold = (low + high) / 2
        too_much = np.clip(scores - threshold, 0, 1.0).sum(axis=-1, keepdims=True) > 2.0
        low = np.where(too_much, threshold, low)
        high = np.where(too_much, high, threshold)
    return np.clip(scores - (low + high) / 2, 0, 1.0)


def recall_pair(memory, query):
    """Yield the memory weights after each structured retrieval update."""
    for step in range(1, UPDATES + 1):
        weights = pair_weights(BETA * (query @ memory.T))
        query = weights @ memory
        yield step, weights


def simulate_pairs(images, rows):
    """Cue with the sum of two stored images and test whether both are recovered."""
    task = 'SparseMAP 2-subset recovery from a corrupted sum'
    for size, bank, pair, rng in generated_banks(images, MEMORY_LOADS):
        candidates = np.asarray(list(combinations(range(size), 2)))
        pairs = candidates[rng.choice(len(candidates), size=min(30, len(candidates)), replace=False)]
        target = np.zeros((len(pairs), size))
        np.put_along_axis(target, pairs, 1.0, axis=1)
        masks = {noise: flip_mask((len(pairs), 784), noise, rng) for noise in (0.0, 0.1, 0.2, 0.3)}
        for data, memories in zip(DATASETS, pair):
            memory = memories.astype(float)
            for noise, mask in masks.items():
                cue = corrupted(memory[pairs].sum(axis=1), mask)
                for step, weights in recall_pair(memory, cue):
                    if step not in (1, UPDATES):
                        continue
                    top_two = np.argsort(-weights, axis=1, kind='stable')[:, :2]
                    metrics = {
                        'exact_binary_pair_fraction': np.mean(np.max(np.abs(weights - target), axis=1) < 1e-7),
                        'top_two_pair_fraction': np.mean((np.sort(top_two, axis=1) == pairs).all(axis=1)),
                        'mean_positive_weights': np.mean(np.count_nonzero(weights > 1e-7, axis=1)),
                        'mean_weight_on_correct_pair': np.mean(dot_rows(weights, target)) / 2,
                        'queries': len(pairs),
                    }
                    emit(rows, 'P22', task, data, 'sparsemap_k=2', bank, noise, size, step, metrics)


def experiment(output_dir):
    return run_circuit('P22', simulate_pairs, output_dir, group='structured')


if __name__ == '__main__':
    run('P22', experiment)
