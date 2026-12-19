"""NumPy implementations of the four selected stored-pattern recall rules.

P03: Hopfield (1982), https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/
P07: Storkey (1997), https://doi.org/10.1007/BFb0020196
P12: Ramsauer et al. (2021), https://arxiv.org/abs/2008.02217
P17: Hu et al. (2023), https://arxiv.org/abs/2309.12673

Clean patterns and damaged cues are rows of shared bipolar data (-1 or +1).
The classical models learn neuron-to-neuron weights and update individual
neurons. The modern models hold the patterns as keys and values, compute
weights for the memories, and use their weighted sum as the next state.
No classifier, learned feature encoder or nearest-memory decoding is added.
"""

import numpy as np


def _bipolar_rows(values, name):
    rows = np.asarray(values, dtype=np.float64, order="C")
    if rows.ndim != 2 or min(rows.shape) == 0:
        raise ValueError(f"{name} must be a nonempty 2D array of row patterns")
    if not np.all((rows == -1) | (rows == 1)):
        raise ValueError(f"{name} must contain only -1 and +1")
    return rows


def fit_classical(patterns, method):
    """Learn a symmetric weight matrix with zero diagonal (P03 or P07)."""
    patterns = _bipolar_rows(patterns, "patterns")
    dimension = patterns.shape[1]
    if method in ("hebbian", "hebb", "hopfield"):
        weights = (patterns.T @ patterns) / dimension
        np.fill_diagonal(weights, 0.0)
        return weights
    if method != "storkey":
        raise ValueError("method must be 'hebbian' or 'storkey'")

    weights = np.zeros((dimension, dimension), dtype=np.float64)
    for pattern in patterns:
        field = np.einsum("ij,j->i", weights, pattern)
        # Storkey uses h_ij = field_i - w_ij * pattern_j, excluding both
        # i (the diagonal is zero) and j. Expanding the two exclusions in
        # the weight update gives +2*weights because weights is symmetric
        # and the bipolar entries satisfy pattern_i**2 = pattern_j**2 = 1.
        correction = np.outer(pattern, field)
        weights += (
            np.outer(pattern, pattern) - (correction + correction.T) + 2.0 * weights
        ) / dimension
        np.fill_diagonal(weights, 0.0)
    return weights


def recall_classical(weights, cues, update_order, max_sweeps):
    """Apply asynchronous updates in the supplied neuron order until stable.

    A sweep visits every neuron once. The same order is reused across sweeps,
    with the caller supplying the permutation shared by P03 and P07. A zero
    local field (within numerical tolerance) leaves the current bit intact.
    """
    states = _bipolar_rows(cues, "cues").copy()
    dimension = states.shape[1]
    weights = np.asarray(weights, dtype=np.float64, order="C")
    if weights.shape != (dimension, dimension):
        raise ValueError("weights must be square with the same width as cues")
    order = np.asarray(update_order)
    if (
        order.shape != (dimension,)
        or not np.issubdtype(order.dtype, np.integer)
        or not np.array_equal(np.sort(order), np.arange(dimension))
    ):
        raise ValueError("update_order must be a permutation of neuron indices")
    if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer")

    for _ in range(max_sweeps):
        before = states.copy()
        for index in order:
            # This dot product sees updates to all neurons already visited.
            field = np.einsum("ij,j->i", states, weights[index])
            states[field > 1e-12, index] = 1.0
            states[field < -1e-12, index] = -1.0
        if np.array_equal(states, before):
            break
    return states


def _sparsemax(scores):
    """Project each score row onto the probability simplex."""
    sorted_scores = np.sort(scores, axis=1)[:, ::-1]
    totals = np.cumsum(sorted_scores, axis=1)
    ranks = np.arange(1, scores.shape[1] + 1)
    sizes = np.sum(1.0 + ranks * sorted_scores > totals, axis=1)
    cutoffs = (totals[np.arange(len(scores)), sizes - 1] - 1.0) / sizes
    return np.maximum(scores - cutoffs[:, None], 0.0)


def recall_modern(patterns, cues, beta, sparse, steps):
    """Return continuous memory updates using dense softmax or sparsemax."""
    patterns = _bipolar_rows(patterns, "patterns")
    states = _bipolar_rows(cues, "cues")
    if states.shape[1] != patterns.shape[1]:
        raise ValueError("patterns and cues must have the same dimension")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")

    for _ in range(steps):
        similarities = states @ patterns.T
        # Both methods are invariant to a constant shift of a score row.
        # Center before scaling to make the softmax exponentials stable.
        scores = beta * (similarities - np.max(similarities, axis=1, keepdims=True))
        if sparse:
            weights = _sparsemax(scores)
        else:
            unnormalized = np.exp(scores)
            weights = unnormalized / np.sum(unnormalized, axis=1, keepdims=True)
        states = weights @ patterns
    return states
