"""P14 compares patch assembly with and without top-down feedback.

Local coursework simulation from the hierarchical circuit equations in
Krotov (2021), Hierarchical Associative Memory.
https://arxiv.org/abs/2107.06446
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


def to_patches(patterns):
    """Split each image into four non-overlapping 14 by 14 patches."""
    return patterns.reshape(-1, 2, 14, 2, 14).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 196)


def design_patch_weights(patches, scale):
    """Use distinct stored patches as filters and supply one assembly rule per image."""
    flat = patches.reshape(-1, patches.shape[-1])
    primitives, labels = np.unique(flat, axis=0, return_inverse=True)
    filters = scale * primitives
    rules = np.eye(len(primitives))[labels].reshape(len(patches), -1)
    return filters, 1.75 * rules


def integrate_ham(visible, filters, rules):
    """Integrate the locally connected hierarchy with equations (20)–(21)."""
    beta_middle, beta_top = 2.0, 2.0
    tau_middle, tau_top = 0.2, 0.05
    batch, patches, _ = visible.shape
    channels = len(filters)

    def activities(middle, top):
        return softmax(beta_middle * middle, axis=-1), softmax(beta_top * top, axis=-1)

    def rhs(state):
        x, y, z = state
        f, p = activities(y, z)
        feedback = (p @ rules).reshape(y.shape)
        return (f @ filters - x, (x @ filters.T + feedback - y) / tau_middle,
                (f.reshape(batch, -1) @ rules.T - z) / tau_top)

    def diagnostics(state):
        x, y, z = state
        f, p = activities(y, z)
        base = 0.5 * np.sum(x * x, axis=(1, 2))
        middle = np.sum(dot_rows(y, f) - logsumexp(beta_middle * y, axis=-1) / beta_middle, axis=1)
        top = dot_rows(z, p) - logsumexp(beta_top * z, axis=-1) / beta_top
        low_pair = np.sum(dot_rows(f, x @ filters.T), axis=1)
        high_pair = dot_rows(p, f.reshape(batch, -1) @ rules.T)
        return base + middle + top - low_pair - high_pair, x

    return integrate(rhs, diagnostics, (visible, np.zeros((batch, patches, channels)),
                                        np.zeros((batch, len(rules)))))


def simulate_hierarchy(images, rows):
    """Compare the full hierarchy with the upper connections zeroed."""
    task = 'Patch assembly with top-layer connection ablation'
    scale = 3 / np.sqrt(196)
    for size, bank, pair, rng in generated_banks(images, (8,)):
        masks = {noise: flip_mask(pair[0].shape, noise, rng) for noise in (0.0, 0.2)}
        for data, patterns in zip(DATASETS, pair):
            clean = to_patches(patterns)
            filters, assembly_rules = design_patch_weights(clean, scale)
            for noise, mask in masks.items():
                initial = scale * to_patches(corrupted(patterns, mask))
                for variant, rules in (('full_hierarchy', assembly_rules),
                                       ('top_connections_zero', np.zeros_like(assembly_rules))):
                    result = integrate_ham(initial, filters, rules)
                    report_circuit(rows, 'P14', task, data, variant, bank, noise, size,
                                   result, scale * clean, scale)


def experiment(output_dir):
    return run_circuit('P14', simulate_hierarchy, output_dir)


if __name__ == '__main__':
    run('P14', experiment)
