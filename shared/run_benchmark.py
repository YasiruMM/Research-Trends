"""Compare four associative memories on binary MNIST and a shuffled control.

Open this file in Spyder and press F5, or run it with the Anaconda Python.
The first run downloads the two MNIST image files into this project's cache.
"""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter

# Small repeated matrix operations can be slower when BLAS starts many threads.
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

from recall_data import load_mnist_images, make_paired_bank
from recall_models import fit_classical, recall_classical, recall_modern


HERE = Path(__file__).resolve().parent
DATASETS = ('Binarised MNIST', 'Shuffled control')
MODELS = {
    'P03': ('Binary Hopfield', '#236AA2'),
    'P07': ('Storkey rule', '#147961'),
    'P12': ('Dense modern Hopfield', '#B95019'),
    'P17': ('Sparse modern Hopfield', '#843D9B'),
}
CLASSICAL_RULES = {'P03': 'hebbian', 'P07': 'storkey'}
DEFAULT_LOADS = (24, 64, 128)
NOISE = (0.0, 0.1, 0.2, 0.3)
SCORE_SCALES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
SWEEPS = 8
MODERN_STEPS = 5
THRESHOLD = 128


def flip_mask(shape, fraction, rng):
    """Flip exactly the specified fraction, rounded to a whole bit per cue."""
    mask = np.zeros(shape, dtype=bool)
    count = round(shape[1] * fraction)
    for row in mask:
        row[rng.choice(shape[1], size=count, replace=False)] = True
    return mask


def corrupted(bank, mask):
    return np.where(mask, -bank, bank)


def scores(output, target):
    """Score the actual decoded reconstruction, with zero decoded as background."""
    recovered = output > 0
    expected = target > 0
    wrong = recovered != expected
    hits = np.count_nonzero(recovered & expected, axis=1)
    denominator = recovered.sum(axis=1) + expected.sum(axis=1)
    foreground_f1 = np.divide(2 * hits, denominator, out=np.ones(len(hits)), where=denominator > 0)
    return {
        'exact_recovery': float((~wrong.any(axis=1)).mean()),
        'bit_error': float(wrong.mean()),
        'foreground_f1': float(foreground_f1.mean()),
    }


def make_trials(images, loads, banks, seed):
    rng = np.random.default_rng(seed)
    for bank_index in range(banks):
        for load in loads:
            pair = make_paired_bank(images, load, rng, threshold=THRESHOLD)
            masks = {noise: flip_mask(pair[0].shape, noise, rng) for noise in NOISE}
            order = rng.permutation(pair[0].shape[1])
            yield bank_index + 1, load, pair, masks, order


def tune(images, loads, banks, seed):
    """Select one scale per modern method over both development datasets."""
    trials = list(make_trials(images, loads, banks, seed))
    chosen = {}
    for model in ('P12', 'P17'):
        ranks = []
        for scale in SCORE_SCALES:
            values = []
            for _, _, pair, masks, _ in trials:
                for bank in pair:
                    beta = scale / bank.shape[1]
                    for mask in masks.values():
                        output = recall_modern(bank, corrupted(bank, mask), beta, model == 'P17', MODERN_STEPS)
                        values.append(scores(output, bank))
            exact = float(np.mean([value['exact_recovery'] for value in values]))
            bit_error = float(np.mean([value['bit_error'] for value in values]))
            ranks.append((exact, -bit_error, -scale))
        chosen[model] = -max(ranks)[2]
    return chosen


def run_final(images, loads, banks, seed, scales):
    rows = []
    for bank_index, load, pair, masks, order in make_trials(images, loads, banks, seed):
        for dataset, bank in zip(DATASETS, pair):
            print(f'Evaluating bank {bank_index}/{banks}, {load} patterns, {dataset}', flush=True)
            for model in MODELS:
                rule = CLASSICAL_RULES.get(model)
                start = perf_counter()
                fitted = fit_classical(bank, rule) if rule else bank.astype(np.float64)
                fit_seconds = perf_counter() - start
                for noise, mask in masks.items():
                    cues = corrupted(bank, mask)
                    start = perf_counter()
                    if rule:
                        output = recall_classical(fitted, cues, order, SWEEPS)
                    else:
                        beta = scales[model] / bank.shape[1]
                        output = recall_modern(fitted, cues, beta, model == 'P17', MODERN_STEPS)
                    elapsed = perf_counter() - start
                    rows.append({
                        'dataset': dataset, 'paper': model, 'model': MODELS[model][0],
                        'bank': bank_index, 'memory_load': load, 'bit_flip_fraction': noise,
                        'actual_bits_flipped_per_cue': round(bank.shape[1] * noise),
                        'num_queries': len(bank), **scores(output, bank),
                        'fit_seconds': fit_seconds, 'recall_ms_per_cue': 1000 * elapsed / len(bank),
                        'fitted_array_bytes': fitted.nbytes,
                    })
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ('dataset', 'paper', 'model', 'memory_load', 'bit_flip_fraction'))
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in groups.items():
        dataset, paper, model, load, noise = key
        exact = [row['exact_recovery'] for row in group]
        result.append({
            'dataset': dataset, 'paper': paper, 'model': model, 'memory_load': load,
            'bit_flip_fraction': noise, 'banks': len(group),
            'exact_recovery_mean': float(np.mean(exact)),
            'exact_recovery_sd': float(np.std(exact, ddof=1)) if len(group) > 1 else 0.0,
            'bit_error_mean': float(np.mean([row['bit_error'] for row in group])),
            'foreground_f1_mean': float(np.mean([row['foreground_f1'] for row in group])),
            'fit_seconds_mean': float(np.mean([row['fit_seconds'] for row in group])),
            'recall_ms_per_cue_mean': float(np.mean([row['recall_ms_per_cue'] for row in group])),
            'fitted_array_bytes': group[0]['fitted_array_bytes'],
        })
    return result


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, loads, path):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(2, len(loads), squeeze=False, sharex=True, sharey=True,
                               figsize=(max(6, 4.2 * len(loads)), 7.0))
    for i, dataset in enumerate(DATASETS):
        for j, load in enumerate(loads):
            axis = axes[i, j]
            for paper, (name, colour) in MODELS.items():
                series = sorted((row for row in summary if row['dataset'] == dataset
                                 and row['memory_load'] == load and row['paper'] == paper),
                                key=lambda row: row['bit_flip_fraction'])
                axis.plot([row['bit_flip_fraction'] for row in series],
                          [row['exact_recovery_mean'] for row in series], label=f'{paper} {name}',
                          marker='o', markersize=4, linewidth=2, color=colour)
            axis.set_title(f'{dataset}  ·  {load} memories', fontsize=10)
            axis.set_ylim(-0.045, 1.045)
            axis.set_xticks(NOISE)
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(alpha=0.25)
            if i == 1:
                axis.set_xlabel('Pixels flipped in cue')
            if j == 0:
                axis.set_ylabel('Exact recovery')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    figure.suptitle('Recovering the exact stored pattern', fontsize=16)
    figure.tight_layout(rect=(0, 0.105, 1, 0.955))
    figure.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Run a small pipeline check with one bank.')
    parser.add_argument('--seed', type=int, default=41273)
    parser.add_argument('--data-dir', type=Path, default=HERE / 'data')
    parser.add_argument('--output-dir', type=Path, default=None)
    options = parser.parse_args()
    loads = (24,) if options.quick else DEFAULT_LOADS
    banks = 1 if options.quick else 5
    development_banks = 1 if options.quick else 2
    destination = options.output_dir or HERE / ('quick_results' if options.quick else 'results')
    destination.mkdir(parents=True, exist_ok=True)

    print('Loading MNIST images (first run will fetch the files).', flush=True)
    development = load_mnist_images('train', options.data_dir)
    evaluation = load_mnist_images('test', options.data_dir)
    dev_seed, test_seed = np.random.SeedSequence(options.seed).spawn(2)
    print('Choosing modern retrieval scales on the training split.', flush=True)
    scales = tune(development, loads, development_banks, dev_seed)
    print(f'Chosen score scales: {scales}', flush=True)
    rows = run_final(evaluation, loads, banks, test_seed, scales)
    summary = summarize(rows)
    write_csv(destination / 'recall_by_bank.csv', rows)
    write_csv(destination / 'recall_summary.csv', summary)
    plot(summary, loads, destination / 'exact_recovery.png')
    settings = {
        'python': platform.python_version(), 'numpy': np.__version__, 'seed': options.seed,
        'mnist_training_images': len(development), 'mnist_test_images': len(evaluation),
        'binarisation_threshold': THRESHOLD, 'pattern_width': int(evaluation.shape[1]),
        'loads': loads, 'bit_flip_fractions': NOISE, 'development_banks_per_load': development_banks,
        'evaluation_banks_per_load': banks, 'classical_max_sweeps': SWEEPS,
        'modern_updates': MODERN_STEPS, 'modern_scale_grid': SCORE_SCALES,
        'modern_score_scales': scales, 'modern_beta': {k: v / evaluation.shape[1] for k, v in scales.items()},
        'output_decoding': 'positive -> on, zero or negative -> off',
        'tuning': 'Maximize mean exact recovery across the two development datasets, then minimize bit error.',
    }
    (destination / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'Finished. Results are in {destination.resolve()}', flush=True)


if __name__ == '__main__':
    main()
