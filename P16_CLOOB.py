"""P16. Fit two local linear encoders with CLOOB retrieval and InfoLOOB objectives.

Paper: https://arxiv.org/abs/2110.11316
The coursework uses the fixed COCO photo–caption subset and matches P11's
small training set and feature representations.
"""

import csv
import json
from pathlib import Path
import sys

import numpy as np


SHARED = str(Path(__file__).resolve().parent / 'shared')
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

from coursework_coco import (
    CAPTIONS_PER_IMAGE, TEST, TRAIN, input_features, load_coursework_pairs, normalize, rank_metrics,
)
from coursework_runner import run


RUN_SEEDS = (904, 905, 906)
EPOCHS = 70
BATCH = 32
EMBEDDING = 32
LEARNING_RATE = .003
LOGIT_SCALE = 10.0


def normalize_back(gradient, normalized, lengths):
    projection = (gradient * normalized).sum(axis=1, keepdims=True)
    return (gradient - normalized * projection) / lengths


def contrastive(left, right):
    """Treat the matched item in each row as the positive class."""
    logits = LOGIT_SCALE * (left @ right.T)
    rows = np.arange(len(logits))
    positives = logits[rows, rows]
    top = logits.max(axis=1)
    weights = np.exp(logits - top[:, None])
    denominator = top + np.log(weights.sum(axis=1))
    gradient = weights / weights.sum(axis=1, keepdims=True)
    gradient[rows, rows] -= 1
    gradient *= LOGIT_SCALE / len(logits)
    return float(np.mean(denominator - positives)), gradient @ right, gradient.T @ left


def probabilities(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def infoloob(left, right):
    logits = LOGIT_SCALE * (left @ right.T)
    rows = np.arange(len(logits))
    positives = logits[rows, rows].copy()
    logits[rows, rows] = -np.inf
    top = logits.max(axis=1)
    denominator = top + np.log(np.exp(logits - top[:, None]).sum(axis=1))
    gradient = probabilities(logits)
    gradient[rows, rows] -= 1
    gradient *= LOGIT_SCALE / len(logits)
    return float(np.mean(denominator - positives)), gradient @ right, gradient.T @ left


def retrieve(queries, memory):
    weights = probabilities(8.0 * (queries @ memory.T))
    output, lengths = normalize(weights @ memory)
    return output, (weights, output, lengths)


def retrieval_back(gradient, queries, memory, state):
    weights, output, lengths = state
    values_gradient = normalize_back(gradient, output, lengths)
    gradient_weights = values_gradient @ memory.T
    gradient_scores = 8.0 * weights * (gradient_weights - (gradient_weights * weights).sum(axis=1, keepdims=True))
    return gradient_scores @ memory, gradient_scores.T @ queries + weights.T @ values_gradient


def cloob_loss(images, captions):
    # Retrieve each modality from both batch memories, then apply InfoLOOB.
    ux, sux = retrieve(images, images)
    uy, suy = retrieve(captions, images)
    vy, svy = retrieve(captions, captions)
    vx, svx = retrieve(images, captions)
    li, d_ux, d_uy = infoloob(ux, uy)
    lt, d_vy, d_vx = infoloob(vy, vx)
    x1, x2 = retrieval_back(d_ux, images, images, sux)
    y1, x3 = retrieval_back(d_uy, captions, images, suy)
    y2, y3 = retrieval_back(d_vy, captions, captions, svy)
    x4, y4 = retrieval_back(d_vx, images, captions, svx)
    return (li + lt) / 2, (x1 + x2 + x3 + x4) / 2, (y1 + y2 + y3 + y4) / 2


def train(images, captions, seed):
    random = np.random.default_rng(seed)
    shapes = (images.shape[1], captions.shape[2])
    params = [random.normal(0, 1 / np.sqrt(dimension), size=(dimension, EMBEDDING)) for dimension in shapes]
    first = [np.zeros_like(param) for param in params]
    second = [np.zeros_like(param) for param in params]
    step = 0
    for _ in range(EPOCHS):
        order = random.permutation(len(images))
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            visual = images[ids]
            language = captions[ids, random.integers(0, CAPTIONS_PER_IMAGE, len(ids))]
            img, i_len = normalize(visual @ params[0])
            cap, t_len = normalize(language @ params[1])
            last_loss, d_image, d_caption = cloob_loss(img, cap)
            gradients = (visual.T @ normalize_back(d_image, img, i_len),
                         language.T @ normalize_back(d_caption, cap, t_len))
            step += 1
            for i, gradient in enumerate(gradients):
                first[i] = .9 * first[i] + .1 * gradient
                second[i] = .999 * second[i] + .001 * gradient ** 2
                params[i] -= (LEARNING_RATE * (first[i] / (1 - .9 ** step))
                              / (np.sqrt(second[i] / (1 - .999 ** step)) + 1e-8))
    return params, last_loss


def experiment(output_dir):
    records, image_paths = load_coursework_pairs()
    image, text = input_features(records, image_paths)
    positive = np.arange(TEST)[:, None] == np.repeat(np.arange(TEST), CAPTIONS_PER_IMAGE)[None, :]
    rows = []
    for seed in RUN_SEEDS:
        weights, loss = train(image[:TRAIN], text[:TRAIN], seed)
        image_codes = normalize(image[TRAIN:] @ weights[0])[0]
        caption_codes = normalize(text[TRAIN:].reshape(TEST * CAPTIONS_PER_IMAGE, -1) @ weights[1])[0]
        similarity = image_codes @ caption_codes.T
        if not np.all(np.isfinite(similarity)):
            raise ValueError('Non-finite image–caption similarities for P16.')
        for direction, scores, truth in (('image_to_text', similarity, positive),
                                         ('text_to_image', similarity.T, positive.T)):
            rows.append({
                'paper': 'P16', 'method_variant': 'CLOOB retrieval and InfoLOOB objectives',
                'dataset': 'COCO Captions (Karpathy subset)', 'seed': seed, 'direction': direction,
                'queries': scores.shape[0], 'candidates_per_query': scores.shape[1],
                **rank_metrics(scores, truth),
            })
        print(f'P16 seed {seed}: evaluated {TEST} photos and {TEST * CAPTIONS_PER_IMAGE} captions. '
              f'Last batch loss {loss:.4f}', flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'vision_language_scores.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {
        'paper': 'P16', 'source_paper': 'https://arxiv.org/abs/2110.11316',
        'dataset': 'COCO Captions (Karpathy subset)', 'train_images': TRAIN, 'test_images': TEST,
        'captions_per_image': CAPTIONS_PER_IMAGE, 'training_seeds': RUN_SEEDS,
        'epochs': EPOCHS, 'batch_size': BATCH, 'embedding_dimension': EMBEDDING,
        'fixed_logit_scale': LOGIT_SCALE, 'hopfield_beta': 8.0, 'adam_learning_rate': LEARNING_RATE,
        'scope': 'Two small local linear encoders fitted with retrieval and InfoLOOB. '
                 'Evaluation ranks raw encoder outputs by cosine similarity.',
    }
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run('P16', experiment)
