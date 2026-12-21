import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
from author_sources import get_source, run_paper

# Import the pinned public author implementation.
sys.path.insert(0, str(get_source("Optimal-Hopfield-Memory")))

import torch
from coursework_recall import Method

torch.set_num_threads(1)

from feature_map import FeatureMap, separation_loss


class FittedMemory:
    def __init__(self, bank, model):
        self.bank, self.model = bank, model

    @property
    def nbytes(self):
        return self.bank.numel() * self.bank.element_size() + sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )


def fit(bank):
    torch.manual_seed(41273)
    memories = torch.tensor(bank, dtype=torch.float32)
    model = FeatureMap(inp_dim=memories.shape[1], hid_dim=200)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    # CPU-compatible training using the authors' separation loss.
    for _ in range(20):
        optimiser.zero_grad()
        loss = separation_loss(model(memories), tau=0.1)
        loss.backward()
        optimiser.step()
    return FittedMemory(memories, model.eval())


def recall(fitted, cues, order):
    with torch.no_grad():
        memories, model = fitted.bank, fitted.model
        state = torch.as_tensor(cues, dtype=torch.float32)
        keys = model(memories)
        for _ in range(5):
            weights = torch.softmax(keys @ model(state).T * 0.1, dim=0)
            state = (memories.T @ weights).T
        return state.cpu().numpy()

method = Method(
    fit=fit,
    recall=recall,
    settings={
        "source_repository": "https://github.com/MAGICS-LAB/Optimal-Hopfield-Memory",
        "feature_dimension": 200,
        "training_steps": 20,
        "device": "cpu",
        "retrieval_steps": 5,
    },
)

if __name__ == "__main__":
    run_paper("P21", "U-Hop+", method)
