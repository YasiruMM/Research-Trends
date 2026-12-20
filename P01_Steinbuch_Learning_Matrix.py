"""P01. Steinbuch's learning matrix for cue-to-response association.

Paper: https://doi.org/10.1007/BF00293853
"""

from pathlib import Path
import sys

import numpy as np


SHARED = str(Path(__file__).resolve().parent / 'shared')
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

from coursework_association_visible import run_paired_association
from coursework_runner import run


def fit_learning_matrix(bank, targets):
    """Use each stored cue's active and inactive features to learn the target row."""
    return targets.T @ bank.astype(np.float64)


def encode_active_features(damaged):
    """Sum over the active cue features by expressing the query as 0/1."""
    return (damaged.astype(np.float64) + 1) / 2


def experiment(output_dir):
    run_paired_association('P01', 'Steinbuch learning matrix',
                           'https://doi.org/10.1007/BF00293853',
                           fit_learning_matrix, encode_active_features, output_dir)


if __name__ == '__main__':
    run('P01', experiment)
