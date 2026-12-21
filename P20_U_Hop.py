import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
from author_sources import get_source, run_paper

# Import the pinned public author implementation.
sys.path.insert(0, str(get_source("UHop")))

import torch
from coursework_recall import Method

torch.set_num_threads(1)

import math
import torch.nn.functional as F
from utils.umhn_utils import Kernel, uniform_loss
from functions import UMHN_update_rule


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
    model = Kernel(memories.shape[1])
    optimiser = torch.optim.SGD(model.parameters(), lr=1)
    training_memories = memories[:len(memories) // 2].T
    # CPU-compatible training using the authors' loss.
    for step in range(20):
        optimiser.zero_grad()
        loss = uniform_loss(F.normalize(model(training_memories).T, dim=-1))
        loss.backward()
        optimiser.step()
        for group in optimiser.param_groups:
            group["lr"] /= math.sqrt(step + 1)
    return FittedMemory(memories, model.eval())


def recall(fitted, cues, order):
    with torch.no_grad():
        state = torch.as_tensor(cues, dtype=torch.float32)
        def retrieve_one(cue):
            return UMHN_update_rule(
                fitted.bank.T, cue, 1, 5, fitted.model.kernel_fn, F.softmax
            )
        return torch.vmap(retrieve_one)(state).cpu().numpy()

method = Method(
    fit=fit,
    recall=recall,
    settings={
        "source_repository": "https://github.com/MAGICS-LAB/UHop",
        "training_steps": 20,
        "device": "cpu",
        "retrieval_steps": 5,
    },
)

if __name__ == "__main__":
    run_paper("P20", "U-Hop", method)
