"""Statistiques robustes de base (une seule implémentation, vectorisée par colonne)."""

import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

MAD_SCALE = 1.4826       # MAD -> écart-type pour une loi normale
MEAN_AD_SCALE = 1.2533   # écart absolu moyen -> écart-type (repli si MAD = 0)


def shrink_scale(scale, n, prior, k):
    """Rétrécit une échelle estimée sur n points vers une échelle a priori (poids k) :
    sqrt((n·s² + k·s0²) / (n + k)). Évite les z explosifs quand la référence est petite."""
    scale, n, prior = np.asarray(scale, float), np.asarray(n, float), np.asarray(prior, float)
    if k <= 0:
        return scale
    shrunk = np.sqrt((n * np.nan_to_num(scale) ** 2 + k * prior**2) / (n + k))
    return np.where(np.isfinite(prior), np.where(np.isfinite(scale), shrunk, prior), scale)


def robust_center_scale_cols(block) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(médiane, échelle, effectif) de chaque colonne, NaN ignorés.
    échelle = 1.4826 · MAD, repli 1.2533 · écart absolu moyen si MAD = 0, NaN si nulle."""
    block = np.asarray(block, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # colonnes entièrement NaN : attendu
        med = np.nanmedian(block, axis=0)
        dev = np.abs(block - med)
        scale = MAD_SCALE * np.nanmedian(dev, axis=0)
        scale = np.where(scale > 0, scale, MEAN_AD_SCALE * np.nanmean(dev, axis=0))
    return med, np.where(scale > 0, scale, np.nan), np.isfinite(block).sum(axis=0)


def robust_z_cols(x, block, prior_scale=np.nan, prior_weight: float = 0.0, min_n: int = 1) -> np.ndarray:
    """z robuste colonne par colonne : x (A,) comparé à block (n, A), NaN ignorés.
    L'échelle est rétrécie vers prior_scale ; NaN si moins de min_n valeurs de référence."""
    x = np.asarray(x, float)
    med, scale, n = robust_center_scale_cols(np.asarray(block, float).reshape(-1, x.size))
    scale = shrink_scale(scale, n, prior_scale, prior_weight)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - med) / np.where(scale > 0, scale, np.nan)
    return np.where(n >= max(min_n, 1), z, np.nan)


def percentile_cols(x, block) -> np.ndarray:
    """Rang percentile (0-100, rang moyen pour les ex-aequo) de x dans chaque colonne de block."""
    x = np.asarray(x, float)
    block = np.asarray(block, float).reshape(-1, x.size)
    n = np.isfinite(block).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = 100.0 * ((block < x).sum(axis=0) + 0.5 * (block == x).sum(axis=0)) / n
    return np.where((n > 0) & np.isfinite(x), pct, np.nan)


def robust_center_scale(ref) -> tuple[float, float]:
    med, scale, _ = robust_center_scale_cols(np.asarray(ref, float).reshape(-1, 1))
    return float(med[0]), float(scale[0])


def robust_z(x: float, ref, prior_scale: float = np.nan, prior_weight: float = 0.0) -> float:
    return float(robust_z_cols([x], np.asarray(ref, float)[:, None], prior_scale, prior_weight)[0])


def percentile_of(x: float, ref) -> float:
    return float(percentile_cols([x], np.asarray(ref, float)[:, None])[0])


def pct_rank(s):
    """Percentile (0-100) de chaque valeur, par colonne si DataFrame ; NaN conservés."""
    return s.astype(float).rank(pct=True, method="average") * 100.0


def mean_pct_rank(df: pd.DataFrame) -> pd.Series:
    """Score composite = moyenne des percentiles de chaque colonne (NaN ignorés)."""
    return pct_rank(df).mean(axis=1, skipna=True)


def smoothed_rate(k, n, prior, m):
    """Moyenne bayésienne : (k + m·prior) / (n + m)."""
    return (k + m * prior) / (n + m)


def pooled_smoothed_rate(k: pd.Series, n: pd.Series, m: float, groups=None) -> pd.Series:
    """Taux k/n lissé vers le taux poolé de son groupe (global si groups=None)."""
    g = pd.Series(0 if groups is None else groups, index=k.index)
    ok = k.notna() & n.gt(0)
    prior = (k[ok].groupby(g[ok]).sum() / n[ok].groupby(g[ok]).sum()).reindex(g).to_numpy()
    return smoothed_rate(k, n, prior, m)


def entropy(labels) -> float:
    """Entropie de Shannon (nats) d'une liste d'étiquettes."""
    labels = list(labels)
    if len(labels) <= 1:
        return 0.0
    _, counts = np.unique(np.asarray(labels, dtype=str), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def community_spread(accounts: Iterable, communities) -> tuple[int, float]:
    """(nombre de communautés distinctes, entropie) d'un ensemble de comptes.
    Un compte sans communauté connue compte comme sa propre communauté."""
    comms = [communities.get(a, a) for a in accounts]
    return len(set(comms)), entropy(comms)


def auc(scores, positive) -> float:
    """Aire sous la courbe ROC (Mann-Whitney) : probabilité qu'un positif ait un score plus élevé
    qu'un négatif. 0,5 = hasard, 1 = séparation parfaite. NaN si une classe est vide."""
    s = pd.Series(np.asarray(scores, float))
    pos = np.asarray(positive, bool)
    ok = s.notna().to_numpy()
    s, pos = s[ok], pos[ok]
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = s.rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
