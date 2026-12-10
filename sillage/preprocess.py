"""Ramène chaque post à des âges standards (1h, 3h, 6h, 24h, 72h, 7j).

Les compteurs sont cumulatifs : `snapshot_ages` force une fois pour toutes leur monotonie
(max cumulé, plancher à 0). On interpole ensuite log1p(valeur) linéairement en fonction de log(âge).
Pas d'extrapolation au-delà de la plage observée (± tolérance).
"""

import numpy as np
import pandas as pd

from .config import METRICS


def snapshot_ages(posts: pd.DataFrame, snapshots: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Snapshots avec `age_h`, triés par post puis âge, compteurs rendus monotones."""
    s = snapshots.merge(posts[["post_id", "published_at"]], on="post_id", how="inner")
    s["age_h"] = (s["captured_at"] - s["published_at"]).dt.total_seconds() / 3600.0
    s = s[s["age_h"] > 0].sort_values(["post_id", "age_h"]).reset_index(drop=True)
    m = list(metrics)
    s[m] = s[m].clip(lower=0).groupby(s["post_id"]).cummax()  # cummax laisse les NaN en place
    return s


def group_bounds(keys: np.ndarray) -> list[tuple[int, int]]:
    """Bornes [début, fin) des blocs consécutifs de clés identiques (tableau déjà trié)."""
    if keys.size == 0:
        return []
    cuts = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [keys.size]])
    return list(zip(starts.tolist(), ends.tolist()))


def interpolate_at_ages(s: pd.DataFrame, ages_h, metrics=METRICS, tolerance: float = 0.10,
                        final_age_h: float | None = None, backfill_as_final: bool = True) -> pd.DataFrame:
    """`s` doit venir de `snapshot_ages`. Colonne `approx` = True quand la valeur à l'âge final vient
    d'un post collecté après coup (1er snapshot au-delà de l'âge final : on prend ce 1er relevé,
    légère surestimation)."""
    metrics = list(metrics)
    ages = np.asarray(ages_h, dtype=float)
    target = np.log(ages)
    log_tol = np.log1p(tolerance)
    final_age_h = final_age_h if final_age_h is not None else ages.max()
    is_final = ages == final_age_h

    pids = s["post_id"].to_numpy()
    log_age = np.log(s["age_h"].to_numpy(float))
    values = np.log1p(s[metrics].to_numpy(float))
    bounds = group_bounds(pids)

    out = np.full((len(bounds) * ages.size, len(metrics)), np.nan)
    approx = np.zeros(len(bounds) * ages.size, bool)
    for gi, (a, b) in enumerate(bounds):
        rows = slice(gi * ages.size, (gi + 1) * ages.size)
        la = log_age[a:b]
        backfilled = backfill_as_final and la[0] > np.log(final_age_h) + log_tol
        approx[rows] = backfilled & is_final
        for mi in range(len(metrics)):
            y = values[a:b, mi]
            ok = np.isfinite(y)
            if not ok.any():
                continue
            x, y = la[ok], y[ok]
            vals = np.interp(np.clip(target, x[0], x[-1]), x, y)  # avant le 1er relevé : valeur du 1er relevé
            outside = (target < x[0] - log_tol) | (target > x[-1] + log_tol)
            if backfilled:
                outside &= ~is_final
            vals[outside] = np.nan
            out[rows, mi] = np.expm1(vals)

    res = pd.DataFrame(out, columns=metrics)
    res.insert(0, "post_id", np.repeat(pids[[a for a, _ in bounds]], ages.size) if bounds else [])
    res.insert(1, "age_h", np.tile(ages.astype(int), len(bounds)))
    res.insert(2, "approx", approx)
    return res


def latest_values(s: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Dernière valeur connue de chaque métrique (et âge du dernier snapshot)."""
    g = s.groupby("post_id")
    out = g[list(metrics)].last()  # last() ignore les NaN
    out["age_h"] = g["age_h"].max()
    return out


def wide(at_age: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Table post_id × âge pour une métrique."""
    if at_age.empty:
        return pd.DataFrame()
    return at_age.pivot(index="post_id", columns="age_h", values=metric)
