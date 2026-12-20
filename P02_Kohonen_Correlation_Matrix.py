"""P02. Kohonen's complete correlation matrix for cue-to-response association.

Paper: https://doi.org/10.1109/TC.1972.5008975
"""

from pathlib import Path
import sys

import numpy as np


SHARED = str(Path(__file__).resolve().parent / 'shared')
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

from coursework_association_visible import run_paired_association
from coursework_runner import run


def fit_correlation_matrix(bank, targets):
    """Sum the target-key outer products and normalise by the key width."""
    return (targets.T @ bank.astype(np.float64)) / bank.shape[1]


def encode_bipolar_features(damaged):
    """Keep each query component at -1 or +1 for the correlation readout."""
    return damaged.astype(np.float64)


def experiment(output_dir):
    run_paired_association('P02', 'Kohonen complete correlation matrix',
                           'https://doi.org/10.1109/TC.1972.5008975',
                           fit_correlation_matrix, encode_bipolar_features, output_dir)


if __name__ == '__main__':
    run('P02', experiment)
