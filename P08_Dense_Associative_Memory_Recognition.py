"""P08. Fit a rectified-polynomial memory classifier and score clean digits.

Paper: https://proceedings.neurips.cc/paper/2016/hash/eaae339c4d89fc102edd9dbdb6a28915-Abstract.html
The classifier is fitted at interaction orders (powers) 2, 3 and 8 and scored on
clean held-out images from both views. The classifier code below is the same code
the full coursework shares with its P10 robustness experiment.
"""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT / 'shared'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from coursework_association_visible import (
    DATA, DATASETS, SEED, THRESHOLD, balanced_indices, binary_views, load_labels,
    load_mnist_images, save_scores, score_row,
)
from coursework_runner import run


# Classifier settings (shared with the coursework's P10 robustness run).
HIDDEN = 96
EPOCHS = 14
BATCH = 96
TRAIN_PER_DIGIT = 400
TEST_PER_DIGIT = 100
POWERS = (2, 3, 8)


def rectified(x, exponent):
    return np.maximum(x, 0) ** exponent


def dam_forward(images, visible, recognition, power):
    # All class spins start off. Switching each class on adds 2*w_class.
    scale = np.float32(0.25 / np.sqrt(images.shape[1]))
    base = (images @ visible.T - recognition.sum(axis=1)) * scale
    switched = base[:, :, None] + (2 * scale) * recognition[None, :, :]
    logits = (rectified(switched, power) - rectified(base, power)[:, :, None]).sum(axis=1)
    return logits, (scale, base, switched)


def dam_backward(upstream, context, power):
    scale, base, switched = context
    candidate_grad = (power * upstream[:, None, :]) * rectified(switched, power - 1)
    base_grad = candidate_grad.sum(axis=2) - (power * upstream.sum(axis=1, keepdims=True)) * rectified(base, power - 1)
    return scale * base_grad, (2 * scale) * candidate_grad.sum(axis=0)


def class_gradient(logits, labels):
    gradient = np.exp(logits - logits.max(axis=1, keepdims=True))
    gradient /= gradient.sum(axis=1, keepdims=True)
    gradient[np.arange(len(labels)), labels] -= 1
    return gradient


def fit_dam(images, labels, power, seed):
    rng = np.random.default_rng(seed)
    visible = rng.normal(0, 0.45, (HIDDEN, images.shape[1])).astype(np.float32)
    recognition = rng.normal(0, 0.45, (HIDDEN, 10)).astype(np.float32)
    weights = (visible, recognition)
    down = [np.zeros_like(value) for value in weights]
    square = [np.zeros_like(value) for value in weights]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(images))
        for start in range(0, len(images), BATCH):
            sample = order[start:start + BATCH]
            batch = images[sample]
            logits, context = dam_forward(batch, visible, recognition, power)
            current = class_gradient(logits, labels[sample]) / len(batch)
            base_grad, recognition_grad = dam_backward(current, context, power)
            gradients = (base_grad.T @ batch, recognition_grad - base_grad.sum(axis=0)[:, None])
            norm = np.sqrt(sum(np.sum(g * g, dtype=np.float64) for g in gradients))
            clip = min(1.0, 10.0 / max(norm, 1e-12))
            step += 1
            rate = 0.01 * np.sqrt(1 - .999 ** step) / (1 - .9 ** step)
            for index, weight in enumerate(weights):
                gradient = gradients[index] * clip
                down[index] = .9 * down[index] + .1 * gradient
                square[index] = .999 * square[index] + .001 * gradient * gradient
                weight -= rate * down[index] / (np.sqrt(square[index]) + 1e-7)
                np.clip(weight, -1, 1, out=weight)
    if not all(np.isfinite(weight).all() for weight in weights):
        raise ValueError(f'Nonfinite DAM weights for power {power}')
    return weights


def classify(images, weights, power):
    results = []
    for start in range(0, len(images), BATCH):
        logits, _ = dam_forward(images[start:start + BATCH], *weights, power)
        results.append(np.argmax(logits, axis=1))
    return np.concatenate(results)




def recognition_trials(train_images, train_labels, test_images, test_labels):
    rng = np.random.default_rng(SEED + 1)
    train_ids = balanced_indices(train_labels, TRAIN_PER_DIGIT, rng)
    test_ids = balanced_indices(test_labels, TEST_PER_DIGIT, rng)
    train_views = binary_views(train_images[train_ids], SEED + 2)
    test_views = binary_views(test_images[test_ids], SEED + 3)
    targets = test_labels[test_ids]
    rows, fit_times = [], {}

    for dataset, training, testing in zip(DATASETS, train_views, test_views):
        for power in POWERS:
            print(f'Training DAM n={power} on {dataset}', flush=True)
            start = perf_counter()
            weights = fit_dam(training, train_labels[train_ids], power, SEED + 4)
            fit_times[f'{dataset}; n={power}'] = perf_counter() - start
            start = perf_counter()
            predicted = classify(testing, weights, power)
            elapsed = perf_counter() - start
            rows.append(score_row('P08', 'digit classification', f'DAM n={power}', dataset,
                                  'clean', 0, 1, '', len(targets),
                                  np.count_nonzero(predicted == targets), elapsed))
    return rows, fit_times


def experiment(output_dir):
    rows, fit_times = recognition_trials(
        load_mnist_images('train', DATA), load_labels('train'),
        load_mnist_images('test', DATA), load_labels('test'),
    )
    save_scores(output_dir, rows, {
        'paper': 'P08',
        'source_paper': 'https://arxiv.org/abs/1606.01164',
        'seed': SEED, 'datasets': DATASETS, 'binarisation_threshold': THRESHOLD,
        'train_images': 10 * TRAIN_PER_DIGIT, 'test_images': 10 * TEST_PER_DIGIT,
        'hidden_memories': HIDDEN, 'epochs': EPOCHS, 'batch_size': BATCH,
        'energy_powers': POWERS, 'fit_seconds': fit_times,
        'scope': 'Matched local digit classification using the same dense associative '
                 'memory classifier as the P10 robustness experiment.',
    })


if __name__ == '__main__':
    run('P08', experiment)
