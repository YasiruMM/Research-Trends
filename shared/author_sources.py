"""Fetch pinned public author implementations for the three coursework models."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "UHop": ("https://github.com/MAGICS-LAB/UHop.git", "cdac75431df968b7142b4fb605a0fcd56feb59cb"),
    "Optimal-Hopfield-Memory": ("https://github.com/MAGICS-LAB/Optimal-Hopfield-Memory.git", "6058fb73837979530f8d7ee0db80cadef3d808ea"),
    "NonparametricHopfield": ("https://github.com/MAGICS-LAB/NonparametricHopfield.git", "13ce6a8d9bec319beb8cb7f21ce42fc5eae32489"),
}

def get_source(name):
    url, commit = SOURCES[name]
    base = Path(os.environ.get("ASSOCIATIVE_AUTHOR_SOURCE_ROOT", ROOT / ".author_sources"))
    path = base / name
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "remote", "add", "origin", url], check=True)
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", commit], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise RuntimeError(f"Source version mismatch in {path}: expected {commit}, got {actual}")
    return path

def run_paper(paper, name, method):
    import numpy as np
    from coursework_recall import run_recall
    if "--smoke" in sys.argv:
        bank = np.random.default_rng(12).choice([-1.0, 1.0], size=(8, 784))
        cues = bank.copy()
        cues[:, :50] *= -1
        output = method.recall(method.fit(bank), cues, None)
        assert output.shape == bank.shape and np.isfinite(output).all()
        print(paper, "author import and recall OK")
        return
    base = Path(os.environ.get("ASSOCIATIVE_AUTHOR_RESULTS_ROOT", ROOT / "author_results"))
    for path in run_recall(paper, name, method, base / paper):
        print(path)
