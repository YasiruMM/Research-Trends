"""P23 Outlier-Efficient Hopfield Layers in a small digit Transformer.

Paper: https://arxiv.org/abs/2404.03828
Softmax_1 adds a zero-valued alternative to the attention denominator.
The experiment compares it with standard softmax, including simulated
quantisation. It does not reproduce the paper's large-language-model runs.
"""

import csv
from gzip import open as gzip_open
import json
from pathlib import Path
from struct import unpack

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'shared'))
from coursework_runner import run
from run_benchmark import load_mnist_images, np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'remaining_results'
WIDTH = 24
HIDDEN = 36
EPOCHS = 12
BATCH = 64
LEARNING_RATE = 0.003
SEEDS = (1901, 1902, 1903)
VARIANTS = ('softmax_baseline', 'P23_softmax_1')
SAMPLES = {'train': 2400, 'calibration': 256, 'test': 800}


def labels_for(split):
    filename = 'train-labels-idx1-ubyte.gz' if split == 'train' else 't10k-labels-idx1-ubyte.gz'
    with gzip_open(HERE / 'shared' / 'data' / filename, 'rb') as stream:
        magic, count = unpack('>II', stream.read(8))
        labels = np.frombuffer(stream.read(), dtype=np.uint8)
    if magic != 2049 or count != len(labels) or np.any(labels > 9):
        raise ValueError(f'Invalid labels in {filename}')
    return labels


def patchify(images):
    values = images.reshape(-1, 4, 7, 4, 7).transpose(0, 1, 3, 2, 4)
    return values.reshape(-1, 16, 49).astype(np.float32) / 255


def transpose(array):
    return array.swapaxes(-1, -2)


def layer_norm(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse_std = (np.mean(centered ** 2, axis=-1, keepdims=True) + 1e-4) ** -0.5
    return centered * inverse_std, inverse_std


def norm_grad(grad, norm, inverse_std):
    return inverse_std * (grad - grad.mean(axis=-1, keepdims=True)
                          - norm * np.mean(grad * norm, axis=-1, keepdims=True))


def probability(logits, variant='softmax_baseline'):
    highest = logits.max(axis=-1, keepdims=True)
    if variant == 'P23_softmax_1':
        # The added zero logit contributes exp(0) to the denominator.
        highest = np.maximum(highest, 0)
        weights = np.exp(logits - highest)
        weights /= weights.sum(axis=-1, keepdims=True) + np.exp(-highest)
        return weights, weights, 1
    weights = np.exp(logits - highest)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights, weights, 1


def quantise(array, maximum):
    unit = max(float(maximum), 1e-12) / 127
    return np.clip(np.rint(array / unit), -127, 127) * unit


def linear(x, weight):
    return x @ weight


def forward(x, p, variant, observer=None, ranges=None, trace=None):
    def act(name, value):
        if observer is not None:
            observer[name] = max(observer.get(name, 0.0), float(np.max(np.abs(value))))
        return quantise(value, ranges[name]) if ranges is not None else value

    def project(from_value, key):
        weights = p[key]
        if ranges is not None:
            weights = quantise(weights, np.max(np.abs(weights)))
        return linear(act(key, from_value), weights)

    embedded = project(x, 'embedding') + p['position']
    norm, std = layer_norm(embedded)
    query, key, value = (project(norm, name) for name in ('query', 'key', 'value'))
    logits = act('query_output', query) @ transpose(act('key_output', key)) / np.sqrt(WIDTH)
    weights, dense, clip_grad = probability(logits, variant)
    attention = act('probabilities', weights) @ act('value_output', value)
    attention_branch = project(attention, 'out_projection')
    residual = embedded + attention_branch
    ff_input, ff_std = layer_norm(residual)
    hidden = np.tanh(project(ff_input, 'ff_in'))
    block = residual + project(hidden, 'ff_out')
    pooled = block.mean(axis=1)
    output = project(pooled, 'classifier') + p['bias']
    if trace is not None:
        trace['attention_update'] = attention_branch
        trace['block_output'] = block
    tape = (x, norm, std, query, key, value, weights, dense, clip_grad, attention, ff_input, ff_std, hidden, pooled)
    return output, tape


def weights_gradient(input_rows, output_gradient):
    return input_rows.reshape(-1, input_rows.shape[-1]).T @ output_gradient.reshape(-1, output_gradient.shape[-1])


def loss_and_gradient(x, target, p, variant):
    logits, tape = forward(x, p, variant)
    prob, _, _ = probability(logits)
    loss = -np.log(np.maximum(prob[np.arange(len(target)), target], 1e-12)).mean()
    prob[np.arange(len(target)), target] -= 1
    d_logits = prob / len(target)
    x, norm, std, q, k, value, weights, dense, clip_grad, att, ff_norm, ff_std, hidden, pooled = tape
    gradients = {'classifier': pooled.T @ d_logits, 'bias': d_logits.sum(axis=0)}
    token_count = x.shape[1]
    d_block = np.broadcast_to((d_logits @ p['classifier'].T)[:, None, :] / token_count,
                              (len(x), token_count, WIDTH))
    gradients['ff_out'] = weights_gradient(hidden, d_block)
    d_hidden = (d_block @ p['ff_out'].T) * (1 - hidden ** 2)
    gradients['ff_in'] = weights_gradient(ff_norm, d_hidden)
    d_residual = d_block + norm_grad(d_hidden @ p['ff_in'].T, ff_norm, ff_std)
    gradients['out_projection'] = weights_gradient(att, d_residual)
    d_attention = d_residual @ p['out_projection'].T
    d_weight = (d_attention @ transpose(value)) * clip_grad
    d_value = transpose(weights) @ d_attention
    d_similarity = dense * (d_weight - np.sum(dense * d_weight, axis=-1, keepdims=True)) / np.sqrt(WIDTH)
    d_query, d_key = d_similarity @ k, transpose(d_similarity) @ q
    d_norm = np.zeros_like(norm)
    for name, gradient in (('query', d_query), ('key', d_key), ('value', d_value)):
        gradients[name] = weights_gradient(norm, gradient)
        d_norm += gradient @ p[name].T
    d_embed = d_residual + norm_grad(d_norm, norm, std)
    gradients['embedding'] = weights_gradient(x, d_embed)
    gradients['position'] = d_embed.sum(axis=0)
    return float(loss), gradients


def initial_parameters(seed):
    rng = np.random.default_rng(seed)
    shapes = {'embedding': (49, WIDTH), 'position': (16, WIDTH), 'query': (WIDTH, WIDTH),
              'key': (WIDTH, WIDTH), 'value': (WIDTH, WIDTH), 'out_projection': (WIDTH, WIDTH),
              'ff_in': (WIDTH, HIDDEN), 'ff_out': (HIDDEN, WIDTH), 'classifier': (WIDTH, 10)}
    p = {name: (rng.standard_normal(shape) * (0.15 if name == 'position' else (0.65 / np.sqrt(shape[0])))).astype(np.float32)
         for name, shape in shapes.items()}
    p['bias'] = np.zeros(10, dtype=np.float32)
    return p


def train(data, labels, variant, seed):
    p = initial_parameters(seed)
    first_moment = {key: np.zeros_like(value) for key, value in p.items()}
    second_moment = {key: np.zeros_like(value) for key, value in p.items()}
    rng = np.random.default_rng(seed + 100)
    step, epoch_means = 0, []
    for _ in range(EPOCHS):
        order = rng.permutation(len(data))
        losses = []
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            loss, gradients = loss_and_gradient(data[ids], labels[ids], p, variant)
            losses.append(loss)
            step += 1
            for name, gradient in gradients.items():
                first_moment[name] = 0.9 * first_moment[name] + 0.1 * gradient
                second_moment[name] = 0.999 * second_moment[name] + 0.001 * gradient ** 2
                corrected_first = first_moment[name] / (1 - 0.9 ** step)
                corrected_second = second_moment[name] / (1 - 0.999 ** step)
                p[name] -= LEARNING_RATE * corrected_first / (np.sqrt(corrected_second) + 1e-8)
        epoch_means.append(float(np.mean(losses)))
    return p, epoch_means


def chunks(data):
    for start in range(0, len(data), BATCH):
        yield data[start:start + BATCH]


def assess(p, test, truth, variant, ranges=None):
    guesses, traced = [], {'attention_update': [], 'block_output': []}
    for examples in chunks(test):
        trace = {}
        outputs, _ = forward(examples, p, variant, ranges=ranges, trace=trace)
        guesses.extend(outputs.argmax(axis=1))
        for site, values in trace.items():
            traced[site].append(values)
    accuracy = np.mean(np.asarray(guesses) == truth)
    stats = {}
    for site, groups in traced.items():
        array = np.concatenate(groups).astype(np.float64)
        centered = array - array.mean()
        stats[site] = {'max_abs': float(np.max(np.abs(array))),
                       'pearson_kurtosis': float(np.mean(centered ** 4) / max(np.mean(centered ** 2) ** 2, 1e-12))}
    return float(accuracy), stats


def write_rows(filename, rows):
    with (OUT / filename).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output_dir):
    global OUT
    OUT = output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    data_rng = np.random.default_rng(1919)
    train_ids = data_rng.choice(60_000, size=SAMPLES['train'] + SAMPLES['calibration'], replace=False)
    test_ids = data_rng.choice(10_000, size=SAMPLES['test'], replace=False)
    training = patchify(load_mnist_images('train', HERE / 'shared' / 'data')[train_ids])
    calibration = training[SAMPLES['train']:]
    training = training[:SAMPLES['train']]
    train_labels = labels_for('train')[train_ids[:SAMPLES['train']]]
    test = patchify(load_mnist_images('test', HERE / 'shared' / 'data')[test_ids])
    truth = labels_for('test')[test_ids]
    scores, stats, losses, calibration_scales = [], [], [], {}
    for seed in SEEDS:
        for variant in VARIANTS:
            print(f'Training {variant}, seed {seed}', flush=True)
            p, history = train(training, train_labels, variant, seed)
            ranges = {}
            for batch in chunks(calibration):
                forward(batch, p, variant, observer=ranges)
            calibration_scales[f'{variant}/{seed}'] = ranges
            for i, loss in enumerate(history, 1):
                losses.append({'variant': variant, 'seed': seed, 'epoch': i, 'training_loss': loss})
            for precision, calibration_ranges in (('FP32', None), ('simulated_W8A8', ranges)):
                accuracy, measurements = assess(p, test, truth, variant, calibration_ranges)
                scores.append({'variant': variant, 'seed': seed, 'precision': precision,
                               'test_images': len(test), 'correct': round(accuracy * len(test)), 'accuracy': accuracy})
                for site, measures in measurements.items():
                    stats.append({'variant': variant, 'seed': seed, 'precision': precision,
                                  'activation_site': site, **measures})
    write_rows('quantisation_scores.csv', scores)
    write_rows('quantisation_activation_stats.csv', stats)
    write_rows('quantisation_training.csv', losses)
    settings = {'sources': {'P23': 'https://arxiv.org/abs/2404.03828'},
                'dataset': 'grayscale MNIST', 'samples': SAMPLES, 'sample_seed': 1919, 'training_seeds': SEEDS,
                'epochs': EPOCHS, 'batch_size': BATCH, 'learning_rate': LEARNING_RATE,
                'architecture': {'blocks': 1, 'heads': 1, 'tokens': 16, 'width': WIDTH, 'ff_width': HIDDEN},
                'attention_variant': 'Softmax_1 with a zero-valued alternative', 'calibration_maxima': calibration_scales,
                'quantisation': 'Per-tensor symmetric min/max fake quantisation of weights and matmul activation operands. Biases, normalization, softmax, residuals and arithmetic are floating point.',
                'scope': 'P23 Softmax_1 compared with ordinary softmax. This small MNIST Transformer tests accuracy and activation outliers, without reproducing large-model training or measuring integer-kernel speed.'}
    (OUT / 'quantisation_settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'Completed: {len(scores)} evaluations across two attention variants.', flush=True)


if __name__ == '__main__':
    run('P23', main)
