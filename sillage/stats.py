"""Statistiques robustes de base."""

import numpy as np
import pandas as pd

MAD_SCALE = 1.4826       # MAD -> écart-type pour une loi normale
MEAN_AD_SCALE = 1.2533   # écart absolu moyen -> écart-type (repli si MAD = 0)


def _finite(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def robust_center_scale(ref) -> tuple[float, float]:
    ref = _finite(ref)
    if ref.size == 0:
        return np.nan, np.nan
    med = float(np.median(ref))
    dev = np.abs(ref - med)
    scale = MAD_SCALE * float(np.median(dev))
    if scale <= 0:
        scale = MEAN_AD_SCALE * float(dev.mean())
    if scale <= 0:
        scale = np.nan
    return med, scale


def shrink_scale(scale: float, n: int, prior: float, k: float) -> float:
    """Rétrécit une échelle estimée sur n points vers une échelle a priori (poids k) :
    sqrt((n·s² + k·s0²) / (n + k)). Évite les z explosifs quand la référence est petite."""
    if not np.isfinite(prior) or k <= 0:
        return scale
    if not np.isfinite(scale):
        return prior
    return float(np.sqrt((n * scale**2 + k * prior**2) / (n + k)))


def robust_z(x: float, ref, prior_scale: float = np.nan, prior_weight: float = 0.0) -> float:
    """(x − médiane(ref)) / échelle, échelle = 1.4826 · MAD(ref), rétrécie vers prior_scale."""
    if not np.isfinite(x):
        return np.nan
    med, scale = robust_center_scale(ref)
    if not np.isfinite(med):
        return np.nan
    scale = shrink_scale(scale, _finite(ref).size, prior_scale, prior_weight)
    if not np.isfinite(scale) or scale <= 0:
        return np.nan
    return (x - med) / scale


def percentile_of(x: float, ref) -> float:
    """Rang percentile de x dans ref (rang moyen pour les ex-aequo), 0-100."""
    ref = _finite(ref)
    if ref.size == 0 or not np.isfinite(x):
        return np.nan
    less = np.count_nonzero(ref < x)
    equal = np.count_nonzero(ref == x)
    return 100.0 * (less + 0.5 * equal) / ref.size


def pct_rank(s: pd.Series) -> pd.Series:
    """Percentile (0-100) de chaque valeur dans la série ; NaN conservés."""
    return s.astype(float).rank(pct=True, method="average") * 100.0


def smoothed_rate(k, n, prior, m):
    """Moyenne bayésienne : (k + m·prior) / (n + m)."""
    return (k + m * prior) / (n + m)


def entropy(labels) -> float:
    """Entropie de Shannon (nats) d'une liste d'étiquettes."""
    labels = list(labels)
    if len(labels) <= 1:
        return 0.0
    _, counts = np.unique(np.asarray(labels, dtype=str), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())
