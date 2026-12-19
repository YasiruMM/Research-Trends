"""Small local tests of P13/P14 circuit dynamics and P22/P25 structured recall."""

import argparse
import csv
from itertools import combinations
import json
import os
from pathlib import Path

os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
from threadpoolctl import threadpool_limits

from recall_data import load_mnist_images, make_paired_bank
from run_benchmark import corrupted, flip_mask


HERE = Path(__file__).resolve().parent
DATASETS = ('Binarised MNIST', 'Shuffled control')
PAPERS = {
    'P13': 'https://arxiv.org/abs/2008.06996',
    'P14': 'https://arxiv.org/abs/2107.06446',
    'P22': 'https://proceedings.mlr.press/v235/santos24a.html',
    'P25': 'https://www.jmlr.org/papers/v26/24-1961.html',
}
SEED = 6821
THRESHOLD = 128
BANKS = 3
DT = 0.025
SAMPLE_TIMES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
ENERGY_TOL = 1e-8


def emit(rows, paper, task, dataset, variant, bank, noise, condition, sample, metrics):
    for metric, value in metrics.items():
        if not np.isfinite(value):
            raise ArithmeticError(f'Non-finite metric {metric} for {paper} {variant}')
        rows.append({
            'paper': paper, 'task': task, 'dataset': dataset, 'variant': variant,
            'bank': bank, 'bit_flip_fraction': noise, 'condition': condition,
            'sample': sample, 'metric': metric, 'value': float(value),
        })


def generated_banks(images, sizes):
    rng = np.random.default_rng(SEED)
    for size in sizes:
        for bank in range(1, BANKS + 1):
            pair = make_paired_bank(images, size, rng, threshold=THRESHOLD)
            yield size, bank, pair, rng


def dot_rows(left, right):
    return np.sum(left * right, axis=-1)


def logsumexp(values, axis):
    offset = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(offset + np.log(np.exp(values - offset).sum(axis=axis, keepdims=True)), axis=axis)


def softmax(values, axis):
    shifted = np.exp(values - np.max(values, axis=axis, keepdims=True))
    return shifted / shifted.sum(axis=axis, keepdims=True)


def rms(array):
    return np.sqrt(np.mean(np.square(array)))


def rk4_step(rhs, state):
    def shifted(origin, derivative, factor):
        return tuple(value + factor * delta for value, delta in zip(origin, derivative))

    k1 = rhs(state)
    k2 = rhs(shifted(state, k1, DT / 2))
    k3 = rhs(shifted(state, k2, DT / 2))
    k4 = rhs(shifted(state, k3, DT))
    return tuple(value + DT / 6 * (a + 2 * b + 2 * c + d)
                 for value, a, b, c, d in zip(state, k1, k2, k3, k4))


def integrate(rhs, diagnostic, initial):
    requested = {round(t / DT): t for t in SAMPLE_TIMES}
    state = initial
    samples = {}
    previous_energy = None
    rises = 0
    max_rise = 0.0
    for step in range(max(requested) + 1):
        energy, observed = diagnostic(state)
        if not np.all(np.isfinite(energy)):
            raise ArithmeticError('Circuit produced non-finite energy')
        if previous_energy is not None:
            delta = energy - previous_energy
            rises += int(np.count_nonzero(delta > ENERGY_TOL))
            max_rise = max(max_rise, float(np.max(delta)))
        previous_energy = energy
        if step in requested:
            samples[requested[step]] = {
                'mean_energy': float(np.mean(energy)), 'visible': observed.copy(),
                'energy_rise_count': rises, 'max_step_energy_rise': max_rise,
                'rhs_rms': float(max(rms(rate) for rate in rhs(state))),
            }
        if step < max(requested):
            state = rk4_step(rhs, state)
    return samples


def integrate_model_b(weights, visible, hidden_tau=None):
    """P13 equations (1), (2), (11)-(14) with zero input current and tau_f=1."""
    if hidden_tau is None:
        def rhs(state):
            x, = state
            logits = x @ weights.T
            return softmax(logits, axis=1) @ weights - x,

        def diagnostics(state):
            x, = state
            return 0.5 * dot_rows(x, x) - logsumexp(x @ weights.T, axis=1), x

        initial = (visible,)
    else:
        def rhs(state):
            x, h = state
            return softmax(h, axis=1) @ weights - x, (x @ weights.T - h) / hidden_tau

        def diagnostics(state):
            x, h = state
            p = softmax(h, axis=1)
            energy = (0.5 * dot_rows(x, x) + dot_rows(h, p)
                      - logsumexp(h, axis=1) - dot_rows(x @ weights.T, p))
            return energy, x

        initial = (visible, np.zeros((len(visible), len(weights))))
    return integrate(rhs, diagnostics, initial)


def report_circuit(rows, paper, task, dataset, variant, bank, noise, condition, result,
                   target, scale, reference=None):
    for sample, values in result.items():
        visible = values['visible']
        expected_bits = target > 0
        actual_bits = visible > 0
        metrics = {name: value for name, value in values.items() if name != 'visible'}
        metrics['relative_visible_rmse'] = rms(visible - target) / scale
        metrics['exact_pattern_fraction'] = np.mean(
            (expected_bits == actual_bits).reshape(len(visible), -1).all(axis=1)
        )
        metrics['bit_error_fraction'] = np.mean(expected_bits != actual_bits)
        if reference is not None:
            metrics['relative_visible_rmse_vs_reduced'] = rms(visible - reference[sample]['visible']) / scale
        emit(rows, paper, task, dataset, variant, bank, noise, condition, sample, metrics)


def run_model_b(images, rows):
    task = 'Full Model B versus fast-hidden limit'
    scale = 4 / np.sqrt(784)
    for size, bank, pair, rng in generated_banks(images, (8,)):
        masks = {noise: flip_mask(pair[0].shape, noise, rng) for noise in (0.0, 0.2)}
        for data, patterns in zip(DATASETS, pair):
            weights = scale * patterns
            for noise, mask in masks.items():
                initial = scale * corrupted(patterns, mask)
                reduced = integrate_model_b(weights, initial)
                report_circuit(rows, 'P13', task, data, 'reduced', bank, noise, size,
                               reduced, weights, scale)
                for tau in (1.0, 0.2, 0.05):
                    full = integrate_model_b(weights, initial, tau)
                    report_circuit(rows, 'P13', task, data, f'full_tau_h={tau:g}', bank, noise,
                                   size, full, weights, scale, reference=reduced)


def to_patches(patterns):
    """Four non-overlapping 14 by 14 patches, in row-major grid order."""
    return patterns.reshape(-1, 2, 14, 2, 14).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 196)


def design_patch_weights(patches, scale):
    flat = patches.reshape(-1, patches.shape[-1])
    primitives, labels = np.unique(flat, axis=0, return_inverse=True)
    filters = scale * primitives
    rules = np.eye(len(primitives))[labels].reshape(len(patches), -1)
    return filters, 1.75 * rules


def integrate_ham(visible, filters, rules):
    """P14 locally connected HAM using full finite-time equations (20)-(21)."""
    beta_middle, beta_top = 2.0, 2.0
    tau_middle, tau_top = 0.2, 0.05
    batch, patches, _ = visible.shape
    channels = len(filters)

    def activities(middle, top):
        return softmax(beta_middle * middle, axis=-1), softmax(beta_top * top, axis=-1)

    def rhs(state):
        x, y, z = state
        f, p = activities(y, z)
        feedback = (p @ rules).reshape(y.shape)
        return (f @ filters - x, (x @ filters.T + feedback - y) / tau_middle,
                (f.reshape(batch, -1) @ rules.T - z) / tau_top)

    def diagnostics(state):
        x, y, z = state
        f, p = activities(y, z)
        base = 0.5 * np.sum(x * x, axis=(1, 2))
        middle = np.sum(dot_rows(y, f) - logsumexp(beta_middle * y, axis=-1) / beta_middle, axis=1)
        top = dot_rows(z, p) - logsumexp(beta_top * z, axis=-1) / beta_top
        low_pair = np.sum(dot_rows(f, x @ filters.T), axis=1)
        high_pair = dot_rows(p, f.reshape(batch, -1) @ rules.T)
        return base + middle + top - low_pair - high_pair, x

    return integrate(rhs, diagnostics, (visible, np.zeros((batch, patches, channels)),
                                        np.zeros((batch, len(rules)))))


def run_ham(images, rows):
    task = 'Patch assembly with top-layer connection ablation'
    scale = 3 / np.sqrt(196)
    for size, bank, pair, rng in generated_banks(images, (8,)):
        masks = {noise: flip_mask(pair[0].shape, noise, rng) for noise in (0.0, 0.2)}
        for data, patterns in zip(DATASETS, pair):
            clean = to_patches(patterns)
            filters, assembly_rules = design_patch_weights(clean, scale)
            for noise, mask in masks.items():
                initial = scale * to_patches(corrupted(patterns, mask))
                for variant, rules in (('full_hierarchy', assembly_rules),
                                       ('top_connections_zero', np.zeros_like(assembly_rules))):
                    run = integrate_ham(initial, filters, rules)
                    report_circuit(rows, 'P14', task, data, variant, bank, noise, size,
                                   run, scale * clean, scale)


def capped_projection(values, upper, budget):
    """Project each row onto 0 <= output <= upper with sum(output) = budget."""
    values = np.asarray(values, dtype=float)
    upper = np.broadcast_to(np.asarray(upper, dtype=float), values.shape)
    if np.any(upper < 0) or np.any(upper.sum(axis=-1) < budget - 1e-10):
        raise ValueError('The requested projection budget is infeasible')
    values = values - np.max(values, axis=-1, keepdims=True)
    low = (values - upper).min(axis=-1, keepdims=True)
    high = values.max(axis=-1, keepdims=True)
    for _ in range(60):
        threshold = (low + high) / 2
        above_budget = np.clip(values - threshold, 0, upper).sum(axis=-1, keepdims=True) > budget
        low = np.where(above_budget, threshold, low)
        high = np.where(above_budget, high, threshold)
    return np.clip(values - (low + high) / 2, 0, upper)


def run_structured_pairs(images, rows):
    task = 'SparseMAP 2-subset recovery from a corrupted sum'
    beta = 0.1
    for size, bank, pair, rng in generated_banks(images, (12, 24, 48)):
        candidates = np.asarray(list(combinations(range(size), 2)))
        pairs = candidates[rng.choice(len(candidates), size=min(30, len(candidates)), replace=False)]
        target = np.zeros((len(pairs), size))
        np.put_along_axis(target, pairs, 1.0, axis=1)
        masks = {noise: flip_mask((len(pairs), 784), noise, rng) for noise in (0.0, 0.1, 0.2, 0.3)}
        for data, memories in zip(DATASETS, pair):
            memory = memories.astype(float)
            for noise, mask in masks.items():
                query = corrupted(memory[pairs].sum(axis=1), mask)
                for step in range(1, 6):
                    weights = capped_projection(beta * (query @ memory.T), 1.0, budget=2.0)
                    query = weights @ memory
                    if step not in (1, 5):
                        continue
                    top_two = np.argsort(-weights, axis=1, kind='stable')[:, :2]
                    metrics = {
                        'exact_binary_pair_fraction': np.mean(np.max(np.abs(weights - target), axis=1) < 1e-7),
                        'top_two_pair_fraction': np.mean((np.sort(top_two, axis=1) == pairs).all(axis=1)),
                        'mean_positive_weights': np.mean(np.count_nonzero(weights > 1e-7, axis=1)),
                        'mean_weight_on_correct_pair': np.mean(dot_rows(weights, target)) / 2,
                        'queries': len(pairs),
                    }
                    emit(rows, 'P22', task, data, 'sparsemap_k=2', bank, noise, size, step, metrics)


def free_recall(memory, query, constrained, beta=0.1, inner_steps=20):
    """P25 Algorithm 1, with an unconstrained sparsemax comparison."""
    upper = np.ones(len(memory))
    observed = set()
    for step in range(1, len(memory) + 1):
        for _ in range(inner_steps):
            weights = capped_projection(beta * (memory @ query), upper, budget=1.0)
            next_query = weights @ memory
            if np.max(np.abs(next_query - query)) < 1e-11:
                query = next_query
                break
            query = next_query
        if constrained:
            upper = np.maximum(upper - weights, 0)
        peak = weights.max()
        tied = np.flatnonzero(peak - weights < 1e-7)
        picked = int(tied[0])
        observed.add(picked)
        yield step, {
            'unique_memory_ratio': len(observed) / len(memory),
            'unique_recall_count': len(observed),
            'positive_weights': np.count_nonzero(weights > 1e-7),
            'dominant_memory_index': picked,
            'dominant_memory_weight': peak,
            'dominant_weight_tie_count': len(tied),
        }


def run_free_recall(images, rows):
    task = 'Constrained sparsemax free recall'
    for size, bank, pair, rng in generated_banks(images, (12, 24, 48)):
        masks = {noise: flip_mask((1, 784), noise, rng)[0] for noise in (0.0, 0.2)}
        for data, memories in zip(DATASETS, pair):
            memory = memories.astype(float)
            for noise, mask in masks.items():
                initial = corrupted(memory[0], mask)
                for variant, constrained in (('bounded_sparsemax', True), ('ordinary_sparsemax', False)):
                    for step, metrics in free_recall(memory, initial.copy(), constrained):
                        emit(rows, 'P25', task, data, variant, bank, noise, size, step, metrics)


def settings(group):
    common = {
        'group': group, 'seed': SEED, 'split': 'MNIST test', 'threshold': THRESHOLD,
        'datasets': list(DATASETS), 'banks_per_condition': BANKS,
        'condition_column': 'count of stored patterns',
        'shuffled_control': 'independent pixel permutation per image, shared active-pixel count',
        'corruption': 'same randomly selected locations in both datasets per bank and noise condition',
        'reproduction_scope': 'Small local equation-based pilots. No cross-task accuracy ranking.',
    }
    if group == 'circuits':
        common.update({
            'papers': {key: PAPERS[key] for key in ('P13', 'P14')},
            'sample_column': 'continuous simulation time',
            'rk4_step': DT, 'sample_times': SAMPLE_TIMES, 'energy_rise_tolerance': ENERGY_TOL,
            'P13': {
                'source_sections': 'Equations 1-2 and Model B equations 11-14',
                'memory_count': 8, 'cues_per_bank': 8, 'tau_visible': 1,
                'tau_hidden': [1.0, 0.2, 0.05], 'hidden_initial_state': 'zero',
                'inverse_temperature': 1, 'pattern_norm': 4, 'visible_input_current': 0,
                'comparison': 'Full finite-time hidden circuit versus integrated-out hidden limit. Both use the same cue and weights.',
                'noise_fractions': [0, 0.2],
            },
            'P14': {
                'source_sections': 'Section 4.3 equations 20-21; full energy from equation 8',
                'memory_count': 8, 'cues_per_bank': 8, 'filter_size': 14, 'stride': 14,
                'engineering_choices': 'Four non-overlapping patches; shared filters are distinct stored patches, with one hand-specified assembly rule per image. Filters and rules come from clean stored images and are not trained.',
                'patch_norm': 3, 'assembly_weight': 1.75, 'inverse_temperatures': [2, 2],
                'tau_visible_middle_top': [1, 0.2, 0.05], 'hidden_initial_state': 'zero',
                'comparison': 'Full hierarchy versus identical system with the upper connection set to zero. The two variants have different energy functions, so only within-variant energy descent is meaningful.',
                'noise_fractions': [0, 0.2],
            },
        })
    else:
        common.update({
            'papers': {key: PAPERS[key] for key in ('P22', 'P25')},
            'sample_column': 'number of completed updates, or outer free recall iteration',
            'P22': {
                'source_sections': 'Section 4.1 k-subsets and equation 13',
                'method': 'SparseMAP k=2 with capped-simplex projection, 1 and 5 updates',
                'beta': 0.1, 'memory_counts': [12, 24, 48], 'pairs_per_bank': 30,
                'cue': 'sum of two clean memories, with specified coordinates sign-reversed',
                'noise_fractions': [0, 0.1, 0.2, 0.3],
                'scope': 'Measures pair recovery, excluding text rationalisation and multiple instance learning.',
            },
            'P25': {
                'source_sections': 'Section 6.1 Algorithm 1 and equation 28',
                'method': 'Compare constrained sparsemax free recall with ordinary sparsemax (inner loop unchanged)',
                'beta': 0.1, 'max_inner_steps': 20, 'memory_counts': [12, 24, 48],
                'cue': 'first memory, optionally corrupted',
                'noise_fractions': [0, 0.2], 'decode': 'argmax weight, first index breaks ties within 1e-7',
                'scope': 'Free recall only. A fractional selection can still return a dominant ID. Support size, dominant weight and tie counts are saved alongside distinct-ID coverage.',
            },
        })
    return common


def miniature_checks():
    weights = np.array([[2.0, 0.0], [0.0, 2.0]])
    first = np.array([[2.0, 0.0]])
    full = integrate_model_b(weights, first, hidden_tau=.05)
    limit = integrate_model_b(weights, first)
    assert full[8.0]['energy_rise_count'] == 0
    assert rms(full[8.0]['visible'] - limit[8.0]['visible']) < .01
    filters = np.array([[1.0, 1.0], [-1.0, 1.0]])
    rules = 1.75 * np.eye(2)
    ham = integrate_ham(np.array([[[1.0, 1.0]]]), filters, rules)
    assert ham[8.0]['energy_rise_count'] == 0
    assert np.allclose(capped_projection([3., 2., 0.], 1., 2.), [1., 1., 0.])
    assert np.allclose(capped_projection([3., 2., 0.], [.2, .3, 1.], 1.), [.2, .3, .5])
    memories = np.array([[10., 0., 0., 0.], [9., 5., 0., 0.],
                         [0., 9., 5., 0.], [0., 0., 9., 5.]])
    bounded = list(free_recall(memories, memories[0], True))
    assert bounded[-1][1]['unique_recall_count'] == 4
    print('Small numerical checks passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('circuits', 'structured'))
    parser.add_argument('--check', action='store_true', help='Only run tiny numerical checks')
    args = parser.parse_args()
    if not args.group and not args.check:
        parser.error('Choose --group circuits or --group structured')
    with threadpool_limits(limits=1):
        if args.check:
            miniature_checks()
            return
        images = load_mnist_images('test', HERE / 'data')
        rows = []
        if args.group == 'circuits':
            run_model_b(images, rows)
            print('P13 complete', flush=True)
            run_ham(images, rows)
            print('P14 complete', flush=True)
        else:
            run_structured_pairs(images, rows)
            print('P22 complete', flush=True)
            run_free_recall(images, rows)
            print('P25 complete', flush=True)
    destination = HERE / 'remaining_results'
    destination.mkdir(exist_ok=True)
    scores_path = destination / f'{args.group}_scores.csv'
    with scores_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / f'{args.group}_settings.json').write_text(
        json.dumps(settings(args.group), indent=2) + '\n', encoding='utf-8')
    print(f'Saved {len(rows)} measurements to {scores_path}')


if __name__ == '__main__':
    main()
