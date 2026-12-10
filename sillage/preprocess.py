"""Ramène chaque post à des âges standards (1h, 3h, 6h, 24h, 72h, 7j).

Les compteurs sont cumulatifs : on force la monotonie, puis on interpole log1p(valeur) linéairement
en fonction de log(âge). Pas d'extrapolation au-delà de la plage observée (± tolérance).
"""

import numpy as np
import pandas as pd

from .config import METRICS


def snapshot_ages(posts: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    s = snapshots.merge(posts[["post_id", "published_at"]], on="post_id", how="inner")
    s["age_h"] = (s["captured_at"] - s["published_at"]).dt.total_seconds() / 3600.0
    s = s[s["age_h"] > 0]
    return s.sort_values(["post_id", "age_h"]).reset_index(drop=True)


def interpolate_at_ages(s: pd.DataFrame, ages_h, metrics=METRICS, tolerance: float = 0.10,
                        final_age_h: float | None = None, backfill_as_final: bool = True) -> pd.DataFrame:
    """Colonne `approx` = True quand la valeur à l'âge final vient d'un post collecté après coup
    (premier snapshot au-delà de l'âge final : on prend ce premier relevé, légère surestimation)."""
    ages = np.asarray(ages_h, dtype=float)
    target = np.log(ages)
    log_tol = np.log1p(tolerance)
    final_age_h = final_age_h if final_age_h is not None else float(ages.max())
    frames = []
    for pid, g in s.groupby("post_id", sort=False):
        la = np.log(g["age_h"].to_numpy(float))
        res = {"post_id": np.repeat(pid, ages.size), "age_h": ages.astype(int), "approx": np.zeros(ages.size, bool)}
        backfilled = backfill_as_final and la[0] > np.log(final_age_h) + log_tol
        if backfilled:
            res["approx"] = ages == final_age_h
        for m in metrics:
            v = g[m].to_numpy(float)
            ok = np.isfinite(v)
            if not ok.any():
                res[m] = np.full(ages.size, np.nan)
                continue
            x = la[ok]
            y = np.log1p(np.maximum.accumulate(np.maximum(v[ok], 0)))
            lo, hi = x[0], x[-1]
            vals = np.expm1(np.interp(np.clip(target, lo, hi), x, y))
            vals[(target < lo - log_tol) | (target > hi + log_tol)] = np.nan
            if backfilled:
                vals[ages == final_age_h] = np.expm1(y[0])
            res[m] = vals
        frames.append(pd.DataFrame(res))
    if not frames:
        return pd.DataFrame(columns=["post_id", "age_h", "approx", *metrics])
    return pd.concat(frames, ignore_index=True)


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
