"""Set up runs and publish their results; the paper file supplies the model."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4


ROOT = Path(__file__).resolve().parent.parent


def run(paper, experiment):
    from threadpoolctl import threadpool_limits

    if not (ROOT / "shared" / "data").is_dir():
        raise SystemExit("MNIST data folder missing. Extract the entire ZIP before running.")

    runs = ROOT / "results" / paper
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = runs / f"{stamp}-{uuid4().hex[:8]}"
    print(f"Running the {paper} coursework experiment.", flush=True)
    started = perf_counter()
    with TemporaryDirectory(prefix=".in-progress-", dir=runs) as temporary:
        staged = Path(temporary) / "output"
        with threadpool_limits(limits=1, user_api="blas"):
            experiment(staged)
        staged.rename(destination)
    print(f"{paper} finished in {perf_counter() - started:.1f} seconds.", flush=True)
    print(f"Results saved to {destination}", flush=True)
