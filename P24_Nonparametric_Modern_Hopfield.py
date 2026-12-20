"""P24. Linear nonparametric modern Hopfield retrieval using ELU+1 features.

Paper: https://proceedings.mlr.press/v267/hu25c.html
The linear kernel allows key sums and key-value sums to be computed once.
Each recall update uses those sums to retrieve a normalised weighted value.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'shared'))

from coursework_recall import Method, run_recall
from coursework_runner import run
from geometry_efficient import fit_nonparametric, recall_nonparametric
from run_benchmark import MODERN_STEPS


def experiment(output_dir):
    method = Method(
        fit_nonparametric,
        lambda fitted, cues, order: recall_nonparametric(fitted, cues, steps=MODERN_STEPS),
        {'feature_map': 'ELU(x) + 1', 'kernel': 'normalised linear kernel',
         'retrieval_steps': MODERN_STEPS,
         'scope': 'Linear member of the nonparametric modern Hopfield family.'},
    )
    return run_recall('P24', 'Nonparametric Modern Hopfield (linear)', method, output_dir)


if __name__ == '__main__':
    run('P24', experiment)
