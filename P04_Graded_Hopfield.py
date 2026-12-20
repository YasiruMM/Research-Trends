"""P04. Hopfield's graded-response network (1984), Equation 5 and Figure 3.

Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC345226/
"""

from math import ceil
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT / "shared"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from coursework_recall import Method, run_recall
from coursework_runner import run
from recall_models import _bipolar_rows
from run_benchmark import SWEEPS


GRADED_GAIN = 16.0
GRADED_INITIAL_MAGNITUDE = 0.90
GRADED_MAX_STEP = 0.10
GRADED_FIELD_TOLERANCE = 1e-7


def fit_graded(patterns):
    """Keep a factorised representation of the zero-diagonal Hebbian matrix."""
    return _bipolar_rows(patterns, "patterns").copy()


def recall_graded(fitted, cues, _order):
    """Integrate the continuous voltages with simultaneous Euler steps.

    With unit resistance and capacitance and zero applied input, the voltage
    rate of change is W V - u, where V is the arctan response to u. The
    stored rows give that matrix action without building a dense matrix.
    """
    patterns = np.asarray(fitted, dtype=np.float64, order="C")
    cue_rows = _bipolar_rows(cues, "cues")
    if patterns.ndim != 2 or patterns.shape[0] == 0 or patterns.shape[1] != cue_rows.shape[1]:
        raise ValueError("Graded weights and cues must use the same pattern width")

    load, width = patterns.shape
    diagonal = load / width
    steps_per_sweep = max(ceil(1 / GRADED_MAX_STEP), ceil(2 * (1 + GRADED_GAIN * diagonal)))
    dt = 1 / steps_per_sweep
    response_scale = (np.pi / 2) * GRADED_GAIN
    voltage = cue_rows * (np.tan(np.pi * GRADED_INITIAL_MAGNITUDE / 2) / response_scale)
    for _ in range(SWEEPS * steps_per_sweep):
        outputs = (2 / np.pi) * np.arctan(response_scale * voltage)
        field = (((outputs @ patterns.T) / width) @ patterns) - diagonal * outputs - voltage
        if np.max(np.abs(field)) <= GRADED_FIELD_TOLERANCE:
            return outputs
        voltage += dt * field
    return (2 / np.pi) * np.arctan(response_scale * voltage)


def experiment(output_dir):
    method = Method(fit_graded, recall_graded, {
        "activation": "arctan", "gain": GRADED_GAIN,
        "initial_voltage_magnitude": GRADED_INITIAL_MAGNITUDE,
        "euler_dt": GRADED_MAX_STEP, "euler_substeps_per_unit": 10, "time_units": SWEEPS,
        "weights": "Zero-diagonal Hebbian matrix applied using the stored patterns.",
    })
    return run_recall("P04", "Graded-response Hopfield", method, output_dir)


if __name__ == "__main__":
    run("P04", experiment)
