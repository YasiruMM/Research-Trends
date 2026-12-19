"""Load coursework inputs and save the outputs of a circuit or structured-recall run."""

import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from run_benchmark import write_csv
from run_circuits_structure import HERE, load_mnist_images, settings


def run_circuit(paper, simulate, output_dir, group='circuits'):
    """Run the supplied simulation, then record its scores and settings."""
    images = load_mnist_images('test', HERE / 'data')
    rows = []
    with threadpool_limits(limits=1):
        simulate(images, rows)

    config = settings(group)
    for other in config['papers'].keys() - {paper}:
        config.pop(other)
    config['papers'] = {paper: config['papers'][paper]}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / 'scores.csv'
    write_csv(scores_path, rows)
    (output_dir / 'settings.json').write_text(
        json.dumps(config, indent=2) + '\n', encoding='utf-8',
    )
    return scores_path
