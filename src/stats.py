"""Metrics with uncertainty, calibration, significance tests, Grey Wolf Optimizer, hierarchical inference."""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, top_k_accuracy_score)


def normalize(p):
    p = np.clip(p, 1e-8, None)
    return p / p.sum(1, keepdims=True)


def hier_combine(p_cls, p_crop, crop_of, beta):
    """Crop-consistent posterior: p(c|x) ∝ p_cls(c|x) · p_crop(crop(c)|x)^β."""
    if beta == 0 or p_crop is None or p_crop.shape[1] <= 1:
        return normalize(p_cls)
    return normalize(p_cls * np.clip(p_crop[:, crop_of], 1e-8, 1) ** beta)


def nll(y, p, n_cls):
    return log_loss(y, normalize(p), labels=list(range(n_cls)))


def acc_f1(y, p):
    pred = p.argmax(1)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro", zero_division=0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def ece(y, p, n_bins=15):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    e, edges = 0.0, np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def boot_ci(y, pred, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


def full_metrics(y, p, n_cls, n_boot=2000):
    pred = p.argmax(1)
    P, R, F, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    k = int((pred == y).sum()); lo, hi = wilson(k, len(y))
    flo, fhi = boot_ci(y, pred, lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_boot)
    return {"Accuracy": k / len(y), "Acc 95% CI": f"[{lo:.3f}, {hi:.3f}]",
            "Macro-P": P, "Macro-R": R, "Macro-F1": F, "F1 95% CI": f"[{flo:.3f}, {fhi:.3f}]",
            "Weighted-F1": f1_score(y, pred, average="weighted", zero_division=0),
            "Kappa": cohen_kappa_score(y, pred), "MCC": matthews_corrcoef(y, pred),
            "Top-3 Acc": top_k_accuracy_score(y, p, k=min(3, n_cls - 1), labels=list(range(n_cls))),
            "NLL": nll(y, p, n_cls), "ECE": ece(y, p)}


def mcnemar(y, pred_a, pred_b):
    a, b = pred_a == y, pred_b == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return n01, n10, (binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)


def apply_temperature(p, T):
    lg = np.log(np.clip(p, 1e-8, 1)) / T
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def fit_temperature(y, p, n_cls):
    return minimize_scalar(lambda t: nll(y, apply_temperature(p, t), n_cls), bounds=(0.05, 10), method="bounded").x


def gwo(fitness, dim, n_wolves=15, iters=40, seed=0):
    """Continuous Grey Wolf Optimizer on [0,1]^dim (minimisation). Wolf 0 starts at the centre (equal weights)."""
    rng = np.random.default_rng(seed)
    X = rng.random((n_wolves, dim)); X[0] = 0.5
    fit = np.array([fitness(x) for x in X])
    o = np.argsort(fit); leaders, lfit = X[o[:3]].copy(), fit[o[:3]].copy()
    curve = [float(lfit[0])]
    for t in range(iters):
        a = 2 - 2 * t / iters
        for i in range(n_wolves):
            cand = np.zeros(dim)
            for L in leaders:
                A, C = 2 * a * rng.random(dim) - a, 2 * rng.random(dim)
                cand += L - A * np.abs(C * L - X[i])
            X[i] = np.clip(cand / 3, 1e-3, 1)
            fit[i] = fitness(X[i])
        px, pf = np.vstack([leaders, X]), np.concatenate([lfit, fit])
        o = np.argsort(pf)[:3]; leaders, lfit = px[o].copy(), pf[o].copy()
        curve.append(float(lfit[0]))
    return leaders[0], float(lfit[0]), curve


def weighted(probs, w):
    w = np.asarray(w, float); w = w / max(w.sum(), 1e-12)
    return normalize(sum(wi * p for wi, p in zip(w, probs)))
