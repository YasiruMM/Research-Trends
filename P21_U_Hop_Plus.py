"""P21. U-Hop+ fits a spherical similarity geometry for memory retrieval.

Paper: https://arxiv.org/abs/2410.23126
The coursework fits a compact projection on each clean bank, then retrieves
the original patterns using softmax over similarities on the unit sphere.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'shared'))

from coursework_recall import DATA_DIR, SEED, Method, run_recall
from coursework_runner import run
from geometry_efficient import (
    GEOMETRY_FEATURE_DIM, GEOMETRY_FIT_STEPS, UHOP_PLUS_LEARNING_RATE, UHOP_PLUS_TAU,
    fit_geometry, recall_geometry,
)
from run_benchmark import DEFAULT_LOADS, MODERN_STEPS, corrupted, load_mnist_images, make_trials, scores


SCALES = (2, 4, 8, 16, 32, 64, 128, 256)


def fit_memory(bank):
    return fit_geometry(bank, 'P21', seed=0)


def tune_scale():
    """Select the retrieval scale on training-split banks only."""
    development = load_mnist_images('train', DATA_DIR)
    dev_seed, _ = np.random.SeedSequence(SEED).spawn(2)
    prepared = []
    for _, _, pair, masks, _ in make_trials(development, DEFAULT_LOADS, 2, dev_seed):
        for bank in pair:
            cues = np.concatenate([corrupted(bank, mask) for mask in masks.values()])
            prepared.append((fit_memory(bank), cues, bank, len(masks)))
    ranks = []
    for scale in SCALES:
        values = []
        for fitted, cues, bank, conditions in prepared:
            output = recall_geometry(fitted, cues, beta=scale, steps=MODERN_STEPS)
            values.extend(scores(group, bank) for group in np.split(output, conditions))
        ranks.append((float(np.mean([v['exact_recovery'] for v in values])),
                      -float(np.mean([v['bit_error'] for v in values])), -scale))
        print(f'P21 scale {scale}: development exact recovery {ranks[-1][0]:.4f}', flush=True)
    return -max(ranks)[2]


def experiment(output_dir):
    beta = tune_scale()
    method = Method(
        fit_memory,
        lambda fitted, cues, order: recall_geometry(fitted, cues, beta=beta, steps=MODERN_STEPS),
        {'fit_steps': GEOMETRY_FIT_STEPS, 'feature_dim': GEOMETRY_FEATURE_DIM,
         'fit_seed': 0, 'tau': UHOP_PLUS_TAU, 'initial_max_step': UHOP_PLUS_LEARNING_RATE,
         'fit_loss': 'Spherical row logsumexp with projected gradient descent and backtracking',
         'beta': beta, 'beta_grid': SCALES, 'retrieval_steps': MODERN_STEPS,
         'scope': 'Compact learned projection; theoretical capacity is not tested.'},
    )
    return run_recall('P21', 'U-Hop+', method, output_dir)


if __name__ == '__main__':
    run('P21', experiment)
