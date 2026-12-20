"""NumPy retrieval cores for P20, P21 and P24 on the shared pixel benchmark.

P20: U-Hop Algorithm 1, Section 2.2 and Equation (2.4)
https://arxiv.org/html/2404.03827
https://github.com/MAGICS-LAB/UHop

P21: U-Hop+ Algorithm 1, Equation (3.2) and Appendix B.2
https://arxiv.org/html/2410.23126
https://github.com/MAGICS-LAB/Optimal-Hopfield-Memory

P24: Linear Modern Hopfield, Proposition E.1
https://proceedings.mlr.press/v267/hu25c.html
https://github.com/MAGICS-LAB/NonparametricHopfield

P20 and P21 learn a feature map from the clean stored bank. Both use a compact
linear projection, full-bank gradients, a fixed fit budget and softmax retrieval.
P20 fits the Gaussian average separation loss over distinct pairs of normalized
features, as in the authors' average-loss code, and normalizes projection rows in
the paper's column-vector convention after fitting. Dividing the projected
features by sqrt(feature_dim) keeps retrieval dot products on a stable scale.
P21 uses the paper's average row logsumexp loss on unit feature vectors and projects
the weight matrix onto the unit Frobenius sphere after each gradient step. A
backtracking step size keeps the loss from increasing. The authors' released
scripts use different optimization details. The reduced feature
dimension also means P20's full-column-rank theorem assumption does not apply.
These settings evaluate finite recall and do not establish theoretical capacity.

P24 implements the authors' ELU+1 linear-kernel member, including its precomputed
key and key-value sums. For short memory banks and high pixel dimension this may
cost more than evaluating all memory similarities directly. All three models
return a weighted sum of clean values in the original pixel coordinates.
"""

from dataclasses import dataclass

import numpy as np


GEOMETRY_FIT_STEPS = 20
GEOMETRY_FEATURE_DIM = 128
UHOP_RBF_T = 2.0
UHOP_LEARNING_RATE = 0.5
UHOP_PLUS_TAU = 0.2
UHOP_PLUS_LEARNING_RATE = 0.1


@dataclass(frozen=True)
class GeometryMemory:
    patterns: np.ndarray
    projection: np.ndarray
    raw_keys: np.ndarray
    keys: np.ndarray
    spherical: bool

    @property
    def nbytes(self):
        total = self.patterns.nbytes + self.projection.nbytes + self.raw_keys.nbytes
        if self.keys is not self.raw_keys:
            total += self.keys.nbytes
        return total


@dataclass(frozen=True)
class LinearMemory:
    key_values: np.ndarray
    key_sum: np.ndarray

    @property
    def nbytes(self):
        return self.key_values.nbytes + self.key_sum.nbytes


def _rows(values, name):
    rows = np.asarray(values, dtype=np.float64, order='C')
    if rows.ndim != 2 or min(rows.shape) == 0 or not np.all(np.isfinite(rows)):
        raise ValueError(f'{name} must be a nonempty two-dimensional array of finite values')
    return rows


def _normalised_rows(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(lengths, 1e-12)


def _softmax(scores):
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def _rbf_separation_gradient(embeddings, t):
    if len(embeddings) == 1:
        return np.zeros_like(embeddings)
    norm2 = np.einsum('ij,ij->i', embeddings, embeddings)
    distance2 = norm2[:, None] + norm2[None, :] - 2.0 * (embeddings @ embeddings.T)
    scores = -t * distance2
    np.fill_diagonal(scores, -np.inf)
    pairs = np.exp(scores - scores.max())
    pairs /= pairs.sum()
    # Each normalized pair weight contributes at both of its endpoints.
    return -4.0 * t * (pairs.sum(axis=1, keepdims=True) * embeddings - pairs @ embeddings)


def _spherical_separation_gradient(embeddings, tau):
    lengths = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    unit = embeddings / lengths
    # Row-wise logsumexp gives softmax row derivatives. A Gram entry depends
    # on both embeddings, so gradients include the transposed probabilities.
    probabilities = _softmax((unit @ unit.T) / tau)
    unit_gradient = ((probabilities + probabilities.T) @ unit) / (len(unit) * tau)
    radial = np.einsum('ij,ij->i', unit_gradient, unit)
    return (unit_gradient - radial[:, None] * unit) / lengths


def _spherical_separation_loss(embeddings, tau):
    unit = _normalised_rows(embeddings)
    scores = (unit @ unit.T) / tau
    row_max = scores.max(axis=1, keepdims=True)
    return float(np.mean(row_max[:, 0] + np.log(np.exp(scores - row_max).sum(axis=1))))


def _fit_spherical_projection(patterns, projection, steps):
    projection /= np.linalg.norm(projection)
    embeddings = patterns @ projection
    loss = _spherical_separation_loss(embeddings, UHOP_PLUS_TAU)
    step_size = UHOP_PLUS_LEARNING_RATE
    for _ in range(steps):
        gradient = patterns.T @ _spherical_separation_gradient(embeddings, UHOP_PLUS_TAU)
        for _ in range(16):
            updated = projection - step_size * gradient
            updated /= max(np.linalg.norm(updated), 1e-12)
            proposed = patterns @ updated
            proposed_loss = _spherical_separation_loss(proposed, UHOP_PLUS_TAU)
            if proposed_loss <= loss + 1e-12:
                projection, embeddings, loss = updated, proposed, proposed_loss
                step_size = min(1.5 * step_size, UHOP_PLUS_LEARNING_RATE)
                break
            step_size *= 0.5
        else:
            break
    return projection


def _normalised_rbf_gradient(embeddings, t):
    lengths = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    unit = embeddings / lengths
    gradient = _rbf_separation_gradient(unit, t)
    radial = np.einsum('ij,ij->i', gradient, unit)
    return (gradient - radial[:, None] * unit) / lengths


def fit_geometry(patterns, method, *, fit_steps=GEOMETRY_FIT_STEPS,
                 feature_dim=GEOMETRY_FEATURE_DIM, seed=0):
    """Fit U-Hop (P20) or U-Hop+ (P21) from clean bank rows only."""
    patterns = _rows(patterns, 'patterns')
    if method not in ('P20', 'P21'):
        raise ValueError("geometry method must be 'P20' or 'P21'")
    if feature_dim < 1 or fit_steps < 0:
        raise ValueError('feature_dim must be positive and fit_steps must be nonnegative')

    width = min(feature_dim, patterns.shape[1])
    projection = np.random.default_rng(seed).normal(size=(patterns.shape[1], width))
    projection /= np.linalg.norm(projection, axis=0, keepdims=True)
    spherical = method == 'P21'
    if spherical:
        projection = _fit_spherical_projection(patterns, projection, fit_steps)
    else:
        scaled_patterns = patterns / np.sqrt(width)
        for _ in range(fit_steps):
            embeddings = scaled_patterns @ projection
            gradient = _normalised_rbf_gradient(embeddings, UHOP_RBF_T)
            projection -= UHOP_LEARNING_RATE * (scaled_patterns.T @ gradient)
        projection /= np.maximum(np.linalg.norm(projection, axis=0, keepdims=True), 1e-12)
        projection /= np.sqrt(width)

    raw_keys = patterns @ projection
    keys = _normalised_rows(raw_keys) if spherical else raw_keys
    return GeometryMemory(patterns, projection, raw_keys, keys, spherical)


def recall_geometry(fitted, cues, beta, steps):
    """Apply repeated softmax retrieval using the learned similarity kernel.

    beta acts directly on projected dot products, rather than being divided by
    the original pixel dimension as in the tuning convention for P12/P17.
    """
    rows = _rows(cues, 'cues')
    if rows.shape[1] != fitted.patterns.shape[1]:
        raise ValueError('cues and patterns must have the same width')
    if not np.isfinite(beta) or beta <= 0 or steps < 1:
        raise ValueError('beta and steps must be positive')

    projected = rows @ fitted.projection
    for index in range(steps):
        query = _normalised_rows(projected) if fitted.spherical else projected
        weights = _softmax(beta * (query @ fitted.keys.T))
        if index < steps - 1:
            # Linearity allows projection of the weighted output in feature
            # space, avoiding a return to 784 coordinates between iterations.
            projected = weights @ fitted.raw_keys
    return weights @ fitted.patterns


def _elu_plus_one(rows):
    return np.where(rows >= 0.0, rows + 1.0, np.exp(np.minimum(rows, 0.0)))


def fit_nonparametric(patterns):
    """Precompute P24's positive-feature sums (clean key equals stored value)."""
    patterns = _rows(patterns, 'patterns')
    feature_keys = _elu_plus_one(patterns)
    return LinearMemory(feature_keys.T @ patterns, feature_keys.sum(axis=0))


def recall_nonparametric(fitted, cues, steps):
    """Evaluate the normalized linear-kernel update, without scanning the bank."""
    states = _rows(cues, 'cues')
    if states.shape[1] != len(fitted.key_sum):
        raise ValueError('cues and patterns must have the same width')
    if steps < 1:
        raise ValueError('steps must be positive')
    for _ in range(steps):
        features = _elu_plus_one(states)
        mass = features @ fitted.key_sum
        states = (features @ fitted.key_values) / mass[:, None]
    return states
