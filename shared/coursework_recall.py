"""Run one stored-pattern model from the coursework comparison."""

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

from run_benchmark import (
    DATASETS, DEFAULT_LOADS, NOISE, THRESHOLD, corrupted, load_mnist_images,
    make_trials, np, scores, summarize, write_csv,
)


DATA_DIR = Path(__file__).resolve().parent / 'data'
SEED = 41273
BANKS = 5


@dataclass(frozen=True)
class Method:
    """Fit and recall functions supplied by the individual paper file."""

    fit: Callable
    recall: Callable
    settings: dict


def run_recall(paper: str, model_name: str, method: Method, output_dir: Path):
    """Evaluate a paper's supplied functions on the original matched trials."""

    evaluation = load_mnist_images('test', DATA_DIR)
    _, test_seed = np.random.SeedSequence(SEED).spawn(2)
    rows = []
    for bank_index, load, pair, masks, order in make_trials(evaluation, DEFAULT_LOADS, BANKS, test_seed):
        for dataset, bank in zip(DATASETS, pair):
            print(f'{paper} | {dataset} | {load} memories | bank {bank_index}/{BANKS}', flush=True)
            start = perf_counter()
            fitted = method.fit(bank)
            fit_seconds = perf_counter() - start
            fitted_bytes = fitted.nbytes
            for noise, mask in masks.items():
                cues = corrupted(bank, mask)
                start = perf_counter()
                output = method.recall(fitted, cues, order)
                elapsed = perf_counter() - start
                if output.shape != bank.shape or not np.all(np.isfinite(output)):
                    raise ValueError(f'{paper} returned invalid recall for {dataset}, load {load}.')
                rows.append({
                    'dataset': dataset, 'paper': paper, 'model': model_name,
                    'bank': bank_index, 'memory_load': load, 'bit_flip_fraction': noise,
                    'actual_bits_flipped_per_cue': round(bank.shape[1] * noise),
                    'num_queries': len(bank), **scores(output, bank),
                    'fit_seconds': fit_seconds, 'recall_ms_per_cue': 1000 * elapsed / len(bank),
                    'fitted_array_bytes': fitted_bytes,
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    per_bank = output_dir / 'recall_by_bank.csv'
    summary = output_dir / 'recall_summary.csv'
    settings_file = output_dir / 'settings.json'
    write_csv(per_bank, rows)
    write_csv(summary, summarize(rows))
    settings = {
        'paper': paper, 'model': model_name, 'python': platform.python_version(),
        'numpy': np.__version__, 'seed': SEED, 'datasets': DATASETS, 'loads': DEFAULT_LOADS,
        'pattern_width': int(evaluation.shape[1]), 'evaluation_banks_per_load': BANKS,
        'mnist_test_images': len(evaluation), 'binarisation_threshold': THRESHOLD,
        'bit_flip_fractions': NOISE, 'output_decoding': 'positive -> on, zero or negative -> off',
        'method_settings': method.settings,
    }
    settings_file.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    return per_bank, summary, settings_file
