import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
from author_sources import get_source, run_paper

# Import the pinned public author implementation.
sys.path.insert(0, str(get_source("NonparametricHopfield")))

import torch
from coursework_recall import Method

torch.set_num_threads(1)

import numpy as np
from layers import LinearHopfieldCore
from utils.feature_map import elu_feature_map

model = LinearHopfieldCore().eval()
feature_map = elu_feature_map(784)


def fit(bank):
    return np.array(bank, dtype=np.float32, copy=True)


def recall(bank, cues, order):
    with torch.no_grad():
        memories = torch.from_numpy(bank)
        state = torch.as_tensor(cues, dtype=torch.float32)
        keys = feature_map(memories)[None, :, None, :]
        values = memories[None, :, None, :]
        for _ in range(5):
            queries = feature_map(state)[None, :, None, :]
            state = model(queries, keys, values)[0, :, 0, :]
        return state.cpu().numpy()

method = Method(
    fit=fit,
    recall=recall,
    settings={
        "source_repository": "https://github.com/MAGICS-LAB/NonparametricHopfield",
        "variant": "linear",
        "feature_map": "ELU+1",
        "retrieval_steps": 5,
    },
)

if __name__ == "__main__":
    run_paper("P24", "Nonparametric Modern Hopfield (linear)", method)
