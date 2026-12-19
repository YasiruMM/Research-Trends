"""Shared set-up for the two modern Hopfield runs (P12 dense, P17 sparse).

The scale tuning repeats the selection rule in run_benchmark.tune for a single
model: every candidate scale is scored on two development banks per load from
the MNIST training split, and the scale with the best mean exact recovery wins
(ties go to the lower bit error, then the smaller scale). The chosen scale for
one model does not depend on the other model, so tuning each run on its own
gives the same scale as the coursework's combined benchmark.
"""

import numpy as np

from coursework_recall import DATA_DIR, SEED
from run_benchmark import (
    DEFAULT_LOADS, MODERN_STEPS, SCORE_SCALES, corrupted, load_mnist_images, make_trials, scores,
)
from recall_models import recall_modern

DEVELOPMENT_BANKS = 2


def tune_scale(sparse):
    """Pick the score scale (beta = scale / pattern width) on the training split."""
    development = load_mnist_images('train', DATA_DIR)
    dev_seed, _ = np.random.SeedSequence(SEED).spawn(2)
    trials = list(make_trials(development, DEFAULT_LOADS, DEVELOPMENT_BANKS, dev_seed))
    ranks = []
    for scale in SCORE_SCALES:
        values = []
        for _, _, pair, masks, _ in trials:
            for bank in pair:
                beta = scale / bank.shape[1]
                for mask in masks.values():
                    output = recall_modern(bank, corrupted(bank, mask), beta, sparse, MODERN_STEPS)
                    values.append(scores(output, bank))
        exact = float(np.mean([value['exact_recovery'] for value in values]))
        bit_error = float(np.mean([value['bit_error'] for value in values]))
        ranks.append((exact, -bit_error, -scale))
        print(f'  scale {scale:g}: development exact recovery {exact:.4f}', flush=True)
    return -max(ranks)[2]
