"""P20. U-Hop learns a similarity geometry before retrieving stored patterns.

Paper: https://proceedings.mlr.press/v235/wu24i.html
The local experiment fits a compact projection to each clean memory bank,
then uses projected similarities to retrieve the original pixel patterns.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'shared'))

from coursework_recall import DATA_DIR, SEED, Method, run_recall
from coursework_runner import run
from geometry_efficient import (
    GEOMETRY_FEATURE_DIM, GEOMETRY_FIT_STEPS, UHOP_LEARNING_RATE, UHOP_RBF_T,
    fit_geometry, recall_geometry,
)
from run_benchmark import DEFAULT_LOADS, MODERN_STEPS, corrupted, load_mnist_images, make_trials, scores


SCALES = (2, 4, 8, 16, 32, 64, 128, 256)


def fit_memory(bank):
    return fit_geometry(bank, 'P20', seed=0)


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
        print(f'P20 scale {scale}: development exact recovery {ranks[-1][0]:.4f}', flush=True)
    return -max(ranks)[2]


def experiment(output_dir):
    beta = tune_scale()
    method = Method(
        fit_memory,
        lambda fitted, cues, order: recall_geometry(fitted, cues, beta=beta, steps=MODERN_STEPS),
        {'fit_steps': GEOMETRY_FIT_STEPS, 'feature_dim': GEOMETRY_FEATURE_DIM,
         'fit_seed': 0, 'gaussian_t': UHOP_RBF_T, 'learning_rate': UHOP_LEARNING_RATE,
         'beta': beta, 'beta_grid': SCALES, 'retrieval_steps': MODERN_STEPS,
         'scope': 'Compact learned projection; the full-rank capacity theorem is not tested.'},
    )
    return run_recall('P20', 'U-Hop', method, output_dir)


if __name__ == '__main__':
    run('P20', experiment)
