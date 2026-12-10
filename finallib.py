"""Shared detection and verification functions for the ECE 3715 final."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import cholesky, solve_triangular
from scipy.special import erfc


def _gaussian_terms(x, mean, covariance):
    """Log determinant and squared Mahalanobis distances for one class."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if mean.ndim != 1 or x.shape[-1] != mean.size:
        raise ValueError("Each observation must have the same length as the mean.")
    if covariance.shape != (mean.size, mean.size):
        raise ValueError("The covariance shape must match the observation dimension.")

    factor = cholesky(covariance, lower=True)
    centered = (x - mean).reshape(-1, mean.size)
    whitened = solve_triangular(factor, centered.T, lower=True)
    quadratic = np.einsum("ij,ij->j", whitened, whitened).reshape(x.shape[:-1])
    return 2 * np.log(factor.diagonal()).sum(), quadratic


def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    """Return log f(x | H1) - log f(x | H0) for Gaussian observations.

    S0 and S1 may be different positive-definite covariance matrices.
    The last axis of x contains the features of an observation.
    """
    x = np.asarray(x, dtype=float)
    log_det0, quadratic0 = _gaussian_terms(x, mu0, S0)
    log_det1, quadratic1 = _gaussian_terms(x, mu1, S1)
    return np.asarray(0.5 * (log_det0 - log_det1 + quadratic0 - quadratic1))


def linear_discriminant(x, mu0, mu1, S):
    """Return the Gaussian log-likelihood ratio for a shared covariance."""
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    weights = np.linalg.solve(S, mu1 - mu0)
    return np.asarray((np.asarray(x, dtype=float) - 0.5 * (mu0 + mu1)) @ weights)


def roc_curve_from_scores(s0, s1):
    """Sweep the pooled scores from high to low and return P_FA, P_D, and AUC."""
    s0 = np.asarray(s0, dtype=float).ravel()
    s1 = np.asarray(s1, dtype=float).ravel()
    if s0.size == 0 or s1.size == 0:
        raise ValueError("Both score arrays must contain at least one observation.")

    scores = np.concatenate((s0, s1))
    if not np.all(np.isfinite(scores)):
        raise ValueError("ROC scores must be finite.")

    order = np.argsort(scores, kind="stable")[::-1]
    sorted_scores = scores[order]
    # Include all observations tied at a score before recording that point.
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), order.size - 1]
    true_positives = np.cumsum(order >= s0.size)[ends]
    false_positives = ends + 1 - true_positives
    pfa = np.r_[0.0, false_positives / s0.size]
    pd = np.r_[0.0, true_positives / s1.size]
    return pfa, pd, float(trapezoid(pd, pfa))


def q_function(x):
    """Return P(Z > x) for a standard normal Z."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2))


def empirical_error_rate(decisions, truth):
    """Return the fraction of decisions that disagree with the labels."""
    decisions = np.asarray(decisions)
    truth = np.asarray(truth)
    if decisions.shape != truth.shape or decisions.size == 0:
        raise ValueError("Decisions and truth must have equal, nonempty shapes.")
    return float(np.mean(decisions != truth))
