"""P06, P09 and P15 retrieval cores on the shared bipolar-image task.

P06 is the ideal exponential correlation associative memory, without device
limitations. The later circuit paper gives the parallel update in Equation 2
and simulates it with base 2. https://authors.library.caltech.edu/records/0vx7j-6s990
https://papers.neurips.cc/paper_files/paper/1989/file/63dc7ed1010d3c3b8269faf0ba7491d4-Paper.pdf

P09 is the asynchronous exponential dense associative memory of Equation 1
and Theorem 1.3. The benchmark supplies natural images and shuffled images,
which differ from the uniformly random memories used in the theorem.
https://arxiv.org/abs/1702.01929

P15 is one member of Universal Hopfield Networks: normalized reciprocal
Manhattan similarity, softmax separation and projection back to the stored
values. Appendices D/E explain these choices. This benchmark uses bipolar
pixels, bit flips and exact recovery rather than the paper's scoring protocol.
https://proceedings.mlr.press/v162/millidge22a.html
"""

import numpy as np

from recall_models import _bipolar_rows


def _matching_rows(patterns, cues):
    memory = _bipolar_rows(patterns, 'patterns')
    query = _bipolar_rows(cues, 'cues')
    if memory.shape[1] != query.shape[1]:
        raise ValueError('patterns and cues must have the same width')
    return memory, query


def _check_updates(count):
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError('update count must be a positive integer')


def recall_ecam(patterns, cues, steps=5, base=2.0):
    """Apply the ideal Chiueh-Goodman parallel, binary threshold update."""
    memory, states = _matching_rows(patterns, cues)
    _check_updates(steps)
    if not np.isfinite(base) or base <= 1:
        raise ValueError('ECAM exponential base must be finite and greater than one')

    for _ in range(steps):
        overlap = states @ memory.T
        # Subtract a common row maximum before exponentiating. All threshold
        # arguments are divided by the same positive constant per query.
        shifted = overlap - overlap.max(axis=1, keepdims=True)
        weights = np.exp2(shifted) if base == 2 else np.exp(np.log(base) * shifted)
        new_states = np.where(weights @ memory >= 0, 1.0, -1.0)
        if np.array_equal(states, new_states):
            return new_states
        states = new_states
    return states


def _qualified_winners(overlap):
    """Find memories that dominate every coordinate update in the next sweep."""
    best = overlap.argmax(axis=1)
    if overlap.shape[1] == 1:
        return best, np.ones(len(overlap), dtype=bool)
    runner_up = np.partition(overlap, -2, axis=1)[:, -2]
    gap = overlap[np.arange(len(overlap)), best] - runner_up
    # Removing the bit about to change reduces any overlap gap by at most 2.
    # If the remaining gap exceeds log(M-1), the leading term outweighs all
    # other terms combined. Updating a bit to the leader cannot shrink any
    # full overlap gap. Assigning it directly equals a complete sweep.
    return best, gap > 2 + np.log(overlap.shape[1] - 1)


def _signed_exponential_field(excluded_overlaps, column):
    scores = excluded_overlaps - excluded_overlaps.max(axis=1, keepdims=True)
    field = np.einsum('ij,j->i', np.exp(scores), column)
    # Exact cancellation of the largest integer overlap groups can hide the
    # sign of smaller terms. Combine those groups before exponentiating again.
    for row in np.flatnonzero(np.abs(field) < 1e-13):
        values, inverse = np.unique(excluded_overlaps[row], return_inverse=True)
        coefficients = np.bincount(inverse, weights=column)
        remaining = coefficients != 0
        if remaining.any():
            values = values[remaining]
            field[row] = np.exp(values - values[-1]) @ coefficients[remaining]
        else:
            field[row] = 0
    return field


def recall_exponential_dam(patterns, cues, update_order, max_sweeps=8):
    """Apply Demircigil et al.'s F(x)=exp(x) update one coordinate at a time.

    With the current bit removed, the local field has the sign of
    sum_mu(memory[mu, i] * exp(excluded_overlap[mu])). The common positive
    factor exp(1) - exp(-1) cancels out. Exact zero keeps the current bit,
    matching our other asynchronous binary implementations.
    """
    memory, initial = _matching_rows(patterns, cues)
    _check_updates(max_sweeps)
    order = np.asarray(update_order)
    width = initial.shape[1]
    if (order.shape != (width,) or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(width))):
        raise ValueError('update_order must permute the coordinate indices')

    states = initial.copy()
    active = np.arange(len(states))
    for _ in range(max_sweeps):
        if not active.size:
            break
        trial = states[active]
        overlap = trial @ memory.T
        winner, certified = _qualified_winners(overlap)
        states[active[certified]] = memory[winner[certified]]

        active = active[~certified]
        if not active.size:
            break
        trial = trial[~certified]
        overlap = overlap[~certified]
        before = trial.copy()
        for coordinate in order:
            column = memory[:, coordinate]
            old_bit = trial[:, coordinate]
            without_bit = overlap - old_bit[:, None] * column
            field = _signed_exponential_field(without_bit, column)
            new_bit = np.where(field > 0, 1., np.where(field < 0, -1., old_bit))
            overlap = without_bit + new_bit[:, None] * column
            trial[:, coordinate] = new_bit
        states[active] = trial
        active = active[np.any(trial != before, axis=1)]
    return states


def recall_universal(patterns, cues, beta=100.0):
    """One retrieval using normalized reciprocal Manhattan similarity."""
    memory, query = _matching_rows(patterns, cues)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be positive and finite')

    # For +/-1 components, Manhattan distance equals width - dot product.
    # The paper's reciprocal and row normalization preserve the ordering
    # while changing how far apart the scores are before separation.
    distance = query.shape[1] - (query @ memory.T)
    exact = distance == 0
    inverse = np.divide(1.0, distance, out=np.zeros_like(distance), where=~exact)
    # This is the limit of normalizing 1/(distance + epsilon) as epsilon -> 0.
    # It avoids dividing by zero and treats multiple identical matches equally.
    matches = exact.any(axis=1)
    inverse[matches] = exact[matches]
    similarity = inverse / inverse.sum(axis=1, keepdims=True)
    weights = np.exp(beta * (similarity - similarity.max(axis=1, keepdims=True)))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ memory
