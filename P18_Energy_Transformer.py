"""P18 Energy Transformer core on small held-out masked MNIST patches.

Source: Hoover et al., https://arxiv.org/html/2302.07253, Equations 3–6 and 9.
Shared fixed projections and patch memories, with fitted linear pixel decoders.
This is a local mechanism experiment, with binary MNIST in place of ImageNet.
"""

import csv
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'shared'))
from coursework_runner import run
from run_benchmark import DATASETS, load_mnist_images, make_paired_bank, np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'remaining_results'
PATCH_WIDTH = 7
PATCH_COUNT = 16
PIXELS = 49
STEPS = 8
DT = 0.09
BETA = 1.0 / np.sqrt(24)
HN_WEIGHT = 0.15


def patches(patterns):
    images = (patterns > 0).astype(np.float64).reshape(-1, 28, 28)
    return images.reshape(-1, 4, 7, 4, 7).transpose(0, 1, 3, 2, 4).reshape(-1, PATCH_COUNT, PIXELS)


def layer_norm(tokens):
    centered = tokens - tokens.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + 0.04)


def positions():
    eye = np.eye(4)
    return 0.7 * np.column_stack((np.repeat(eye, 4, axis=0), np.tile(eye, (4, 1))))


def tokens_for(patch_values):
    locations = np.broadcast_to(positions(), (len(patch_values), PATCH_COUNT, 8))
    return np.concatenate((patch_values, locations), axis=-1)


def mask_for(size, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, PATCH_COUNT), dtype=bool)
    for row in mask:
        row[rng.choice(PATCH_COUNT, PATCH_COUNT // 2, replace=False)] = True
    return mask


def fit_operator(train):
    rng = np.random.default_rng(1801)
    train_tokens = layer_norm(tokens_for(train))
    width = train_tokens.shape[-1]
    q = np.linalg.qr(rng.normal(size=(width, 24)))[0]
    k = q + 0.1 * rng.normal(size=q.shape) / np.sqrt(width)
    corpus = train_tokens.reshape(-1, width)
    memories = corpus[rng.choice(len(corpus), size=24, replace=False)]
    memories = memories / np.linalg.norm(memories, axis=1, keepdims=True)
    return q, k, memories


def energy_and_direction(state, operator, include_key_term=True):
    wq, wk, memory = operator
    g = layer_norm(state)
    q, k = g @ wq, g @ wk
    logits = BETA * (q @ k.swapaxes(-1, -2))
    index = np.arange(PATCH_COUNT)
    logits[:, index, index] = -np.inf
    largest = logits.max(axis=-1, keepdims=True)
    exponential = np.exp(logits - largest)
    total = exponential.sum(axis=-1, keepdims=True)
    weights = exponential / total
    energy_attention = -np.sum(largest + np.log(total), axis=(1, 2)) / BETA
    activity = np.maximum(g @ memory.T, 0.0)
    energy_memory = -0.5 * HN_WEIGHT * np.sum(activity ** 2, axis=(1, 2))
    direction = (weights @ k) @ wq.T + HN_WEIGHT * (activity @ memory)
    if include_key_term:
        direction += (weights.swapaxes(-1, -2) @ q) @ wk.T
    return energy_attention + energy_memory, direction


def states_and_energies(patch_values, mask, operator, steps, include_key_term):
    state = tokens_for(np.where(mask[..., None], 0.2, patch_values))
    trajectory = []
    for step in range(steps + 1):
        energy, direction = energy_and_direction(state, operator, include_key_term)
        trajectory.append(energy)
        if step != steps:
            state = state + DT * direction
    return layer_norm(state)[mask], np.column_stack(trajectory)


def fit_decoder(latents, target):
    design = np.column_stack((latents, np.ones(len(latents))))
    penalty = np.eye(design.shape[1]) * 0.5
    penalty[-1, -1] = 0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def foreground_f1(predictions, target):
    expected, guessed = target > 0.5, predictions >= 0.5
    return float(2 * np.count_nonzero(expected & guessed) / max(1, expected.sum() + guessed.sum()))


def csv_write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output_dir):
    global OUT
    OUT = output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = make_paired_bank(load_mnist_images('train', HERE / 'shared' / 'data'), 480, np.random.default_rng(1802))
    test_rows = make_paired_bank(load_mnist_images('test', HERE / 'shared' / 'data'), 160, np.random.default_rng(1803))
    score_rows, energy_rows = [], []
    for dataset, train_patterns, test_patterns in zip(DATASETS, train_rows, test_rows):
        train, test = patches(train_patterns), patches(test_patterns)
        operator = fit_operator(train)
        train_mask = mask_for(len(train), 1804)
        for name, steps, include_key_term in (('zero_updates', 0, True),
                                               ('ordinary_attention_term', STEPS, False),
                                               ('full_energy_update', STEPS, True)):
            train_latents, _ = states_and_energies(train, train_mask, operator, steps, include_key_term)
            decoder = fit_decoder(train_latents, train[train_mask])
            for replicate in range(3):
                test_mask = mask_for(len(test), 1805 + replicate)
                test_latents, energies = states_and_energies(test, test_mask, operator, steps, include_key_term)
                prediction = np.clip(np.column_stack((test_latents, np.ones(len(test_latents)))) @ decoder, 0, 1)
                target = test[test_mask]
                score_rows.append({
                    'paper': 'P18', 'dataset': dataset, 'variant': name, 'mask_repetition': replicate + 1,
                    'test_images': len(test), 'mask_fraction': 0.5, 'updates': steps,
                    'masked_pixel_mse': float(np.mean((prediction - target) ** 2)),
                    'masked_foreground_f1': foreground_f1(prediction, target),
                    'fraction_with_monotone_energy': (float(np.mean((np.diff(energies, axis=1) <= 1e-9).all(axis=1)))
                                                       if steps else None),
                })
                for index, values in enumerate(energies.T):
                    energy_rows.append({'paper': 'P18', 'dataset': dataset, 'variant': name,
                                        'mask_repetition': replicate + 1, 'step': index,
                                        'mean_energy': float(values.mean()), 'std_energy': float(values.std())})
    csv_write('energy_completion_scores.csv', score_rows)
    csv_write('energy_completion_trajectories.csv', energy_rows)
    settings = {'paper': 'P18', 'source': 'https://arxiv.org/html/2302.07253', 'train_images': 480, 'test_images': 160,
                'mask_fraction': 0.5, 'patch_width': PATCH_WIDTH, 'patch_count': PATCH_COUNT,
                'step_size': DT, 'attention_beta': BETA, 'hopfield_energy_weight': HN_WEIGHT,
                'training': 'Fixed random Q/K projections and 24 patch memories sampled from the training set. Fit an independent ridge pixel decoder for each state update rule.',
                'test_selection': 'Official held-out split. Same three mask draws for all variants and data controls.',
                'scope': 'Local masked-patch experiment with the two-term energy update. ImageNet pretraining and graph experiments were outside this run.'}
    (OUT / 'energy_completion_settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'P18 completed: {len(score_rows)} reconstruction rows and {len(energy_rows)} energy rows', flush=True)


if __name__ == '__main__':
    run('P18', main)
