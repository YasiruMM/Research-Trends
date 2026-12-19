"""P10. Test the robustness of locally trained dense associative memories.

Paper: https://arxiv.org/abs/1701.00939
The comparison runs on binarised MNIST and its paired shuffled control.
"""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np


SHARED = str(Path(__file__).resolve().parent / 'shared')
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

from coursework_association_visible import (
    DATA, DATASETS, SEED, THRESHOLD, balanced_indices, binary_views, load_labels,
    load_mnist_images, save_scores, score_row,
)
from coursework_runner import run


HIDDEN = 96
EPOCHS = 14
BATCH = 96
TRAIN_PER_DIGIT = 400
TEST_PER_DIGIT = 100
POWERS = (2, 3, 8)
ROBUST_NOISE = (0.10, 0.25)
TRANSFER_EPSILON = 0.18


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


def transfer_cues(images, labels, weights, source_power):
    """Apply a bounded, one-step input challenge to our local digit classifier."""
    parts = []
    for start in range(0, len(images), BATCH):
        batch = images[start:start + BATCH]
        truth = labels[start:start + BATCH]
        logits, context = dam_forward(batch, *weights, source_power)
        input_grad, _ = dam_backward(class_gradient(logits, truth), context, source_power)
        changes = TRANSFER_EPSILON * np.sign(input_grad @ weights[0])
        parts.append(np.clip(batch + changes, -1, 1))
    return np.concatenate(parts)


def robustness_trials(train_images, test_images):
    rng = np.random.default_rng(SEED + 1)
    train_labels = load_labels('train')
    test_labels = load_labels('test')
    train_ids = balanced_indices(train_labels, TRAIN_PER_DIGIT, rng)
    test_ids = balanced_indices(test_labels, TEST_PER_DIGIT, rng)
    train_views = binary_views(train_images[train_ids], SEED + 2)
    test_views = binary_views(test_images[test_ids], SEED + 3)
    correct_labels = test_labels[test_ids]
    rows, fits = [], {}
    for dataset, training, testing in zip(DATASETS, train_views, test_views):
        models = {}
        clean = {}
        for power in POWERS:
            start = perf_counter()
            print(f'Training DAM n={power} on {dataset}', flush=True)
            models[power] = fit_dam(training, train_labels[train_ids], power, SEED + 4)
            fits[f'{dataset}; n={power}'] = perf_counter() - start
            clean[power] = classify(testing, models[power], power)

        # Use the same random pixel noise for all interaction powers.
        gaussian = np.random.default_rng(SEED + 5).standard_normal(testing.shape).astype(np.float32)
        for sigma in ROBUST_NOISE:
            noisy = np.clip(testing + sigma * gaussian, -1, 1)
            for power in POWERS:
                start = perf_counter()
                correct = np.count_nonzero(classify(noisy, models[power], power) == correct_labels)
                rows.append(score_row('P10', 'digit robustness', f'DAM n={power}', dataset,
                                      'Gaussian pixel noise sigma (bipolar units)', sigma, 1, '',
                                      len(noisy), correct, perf_counter() - start))

        jointly_correct = np.logical_and.reduce([prediction == correct_labels for prediction in clean.values()])
        if not jointly_correct.any():
            raise ValueError(f'No common initially correct test examples for {dataset}')
        for source_power in (POWERS[0], POWERS[-1]):
            target = correct_labels[jointly_correct]
            modified = transfer_cues(testing[jointly_correct], target, models[source_power], source_power)
            for power in POWERS:
                start = perf_counter()
                correct = np.count_nonzero(classify(modified, models[power], power) == target)
                rows.append(score_row('P10', 'digit robustness', f'DAM n={power}', dataset,
                                      'bounded gradient transfer (bipolar units)', TRANSFER_EPSILON,
                                      1, '', len(target), correct, perf_counter() - start, source_power))
    return rows, fits


def experiment(output_dir):
    train_images = load_mnist_images('train', DATA)
    test_images = load_mnist_images('test', DATA)
    rows, fit_times = robustness_trials(train_images, test_images)
    save_scores(output_dir, rows, {
        'paper': 'P10', 'source_paper': 'https://arxiv.org/abs/1701.00939',
        'seed': SEED, 'datasets': DATASETS, 'binarisation_threshold': THRESHOLD,
        'train_images': 10 * TRAIN_PER_DIGIT, 'test_images': 10 * TEST_PER_DIGIT,
        'hidden_memories': HIDDEN, 'epochs': EPOCHS, 'batch_size': BATCH,
        'energy_powers': POWERS, 'gaussian_sigma': ROBUST_NOISE,
        'transfer_epsilon': TRANSFER_EPSILON, 'fit_seconds': fit_times,
        'scope': 'Local MNIST classifiers use a rectified-polynomial DAM energy. '
                 'Gaussian noise and bounded input transfer are evaluated separately. '
                 'Transfer uses test images initially classified correctly by all powers.',
    })


if __name__ == '__main__':
    run('P10', experiment)
