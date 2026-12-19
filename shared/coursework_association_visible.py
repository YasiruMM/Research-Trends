"""Shared trials, data and result writing for the coursework association runs."""

import gzip
import hashlib
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from run_benchmark import (
    DATASETS, DEFAULT_LOADS, NOISE, THRESHOLD, corrupted, load_mnist_images,
    make_trials, write_csv,
)


DATA = Path(__file__).resolve().parent / 'data'
SEED = 41273
MEMORY_BANKS = 5
LABEL_FILES = {
    'train': ('train-labels-idx1-ubyte.gz', 'd53e105ee54ea40749a09fcbcd1e9432', 60_000),
    'test': ('t10k-labels-idx1-ubyte.gz', 'ec29112dd5afa0611ce80d1b7f02629c', 10_000),
}


def load_labels(split):
    name, checksum, count = LABEL_FILES[split]
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing official MNIST label cache: {path}')
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f'Unexpected MNIST label checksum: {path}')
    with gzip.open(path, 'rb') as stream:
        magic, size = struct.unpack('>2I', stream.read(8))
        labels = np.frombuffer(stream.read(), dtype=np.uint8)
    if (magic, size, len(labels)) != (2049, count, count) or np.any(labels > 9):
        raise ValueError(f'Unexpected MNIST label data: {path}')
    return labels


def balanced_indices(labels, per_digit, rng):
    indices = np.concatenate([rng.choice(np.flatnonzero(labels == digit), per_digit, replace=False)
                              for digit in range(10)])
    return rng.permutation(indices)


def binary_views(images, seed):
    binary = np.where(images >= THRESHOLD, np.float32(1), np.float32(-1))
    rng = np.random.default_rng(seed)
    shuffled = np.stack([rng.permutation(row) for row in binary])
    return binary, shuffled


def score_row(paper, task, method, dataset, condition, level, repeat, memory_load,
              n, correct, elapsed, source_power=''):
    return {
        'paper': paper, 'task': task, 'method': method, 'dataset': dataset,
        'condition': condition, 'level': level, 'repeat': repeat, 'memory_load': memory_load,
        'n_evaluated': int(n), 'n_correct': int(correct), 'accuracy': correct / n,
        'seconds': elapsed, 'source_power': source_power,
    }


def save_scores(output_dir, rows, settings):
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / 'scores.csv', rows)
    (output_dir / 'settings.json').write_text(
        json.dumps(settings, indent=2) + '\n', encoding='utf-8',
    )


def run_paired_association(paper, method, source, fit, encode_cues, output_dir):
    """Evaluate the supplied fit and cue encoding on matched test trials."""
    images = load_mnist_images('test', DATA)
    _, test_seed = np.random.SeedSequence(SEED).spawn(2)
    rows = []
    for bank_id, load, pair, masks, _ in make_trials(images, DEFAULT_LOADS, MEMORY_BANKS, test_seed):
        targets = np.eye(load)
        for dataset, bank in zip(DATASETS, pair):
            weights = fit(bank, targets)
            for fraction, mask in masks.items():
                cues = encode_cues(corrupted(bank, mask))
                start = perf_counter()
                activation = cues @ weights.T
                predicted = np.argmax(activation, axis=1)
                tied = (activation == activation.max(axis=1, keepdims=True)).sum(axis=1) > 1
                elapsed = perf_counter() - start
                correct = np.count_nonzero((predicted == np.arange(load)) & ~tied)
                rows.append(score_row(paper, 'paired cue-response recall', method, dataset,
                                      'pixel flip fraction', fraction, bank_id, load,
                                      load, correct, elapsed))

    save_scores(output_dir, rows, {
        'paper': paper, 'source_paper': source, 'seed': SEED, 'datasets': DATASETS,
        'binarisation_threshold': THRESHOLD, 'loads': DEFAULT_LOADS, 'flip_fractions': NOISE,
        'banks_per_load': MEMORY_BANKS,
        'targets': 'One-hot IDs for each association. Tied output scores count as misses.',
    })
