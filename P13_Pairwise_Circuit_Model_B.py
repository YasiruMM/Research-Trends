"""P13 compares a two-population circuit with its fast-hidden approximation.

Local coursework simulation from the Model B equations in Krotov and Hopfield
(2021), Large Associative Memory Problem in Neurobiology and Machine Learning.
https://arxiv.org/abs/2008.06996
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
from run_circuits_structure import (
    DATASETS, dot_rows, generated_banks, integrate, logsumexp, report_circuit, softmax,
)


def integrate_model_b(weights, visible, hidden_tau=None):
    """Integrate equations (1), (2), and (11)–(14) with zero input current."""
    if hidden_tau is None:
        # Fast-hidden limit. The hidden state follows the visible state instantly.
        def rhs(state):
            x, = state
            logits = x @ weights.T
            return softmax(logits, axis=1) @ weights - x,

        def diagnostics(state):
            x, = state
            return 0.5 * dot_rows(x, x) - logsumexp(x @ weights.T, axis=1), x

        initial = (visible,)
    else:
        # Full Model B. Visible and hidden states evolve at finite rates.
        def rhs(state):
            x, h = state
            return softmax(h, axis=1) @ weights - x, (x @ weights.T - h) / hidden_tau

        def diagnostics(state):
            x, h = state
            p = softmax(h, axis=1)
            energy = (0.5 * dot_rows(x, x) + dot_rows(h, p)
                      - logsumexp(h, axis=1) - dot_rows(x @ weights.T, p))
            return energy, x

        initial = (visible, np.zeros((len(visible), len(weights))))
    return integrate(rhs, diagnostics, initial)


def simulate_model_b(images, rows):
    """Compare the full circuit at three relaxation times with the same reduced circuit."""
    task = 'Full Model B versus fast-hidden limit'
    scale = 4 / np.sqrt(784)
    for size, bank, pair, rng in generated_banks(images, (8,)):
        masks = {noise: flip_mask(pair[0].shape, noise, rng) for noise in (0.0, 0.2)}
        for data, patterns in zip(DATASETS, pair):
            weights = scale * patterns
            for noise, mask in masks.items():
                initial = scale * corrupted(patterns, mask)
                reduced = integrate_model_b(weights, initial)
                report_circuit(rows, 'P13', task, data, 'reduced', bank, noise, size,
                               reduced, weights, scale)
                for tau in (1.0, 0.2, 0.05):
                    full = integrate_model_b(weights, initial, tau)
                    report_circuit(rows, 'P13', task, data, f'full_tau_h={tau:g}', bank, noise,
                                   size, full, weights, scale, reference=reduced)


def experiment(output_dir):
    return run_circuit('P13', simulate_model_b, output_dir)


if __name__ == '__main__':
    run('P13', experiment)
