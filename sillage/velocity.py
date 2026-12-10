"""Vélocité, cycle de vie et prédiction précoce.

La vélocité elle-même (vues à 1h / médiane de référence à 1h) est `ratio_{velocity_age_h}h`,
déjà calculée par performance.py.
"""

import warnings

import numpy as np
import pandas as pd

from .config import Config
from .preprocess import group_bounds


def half_life(s: pd.DataFrame, final_views: pd.Series, cfg: Config) -> pd.Series:
    """Âge (h) auquel le post atteint 50 % de ses vues à l'âge final. Interpolation linéaire depuis (0, 0).
    `s` vient de `snapshot_ages` (vues déjà monotones)."""
    s = s[s["views"].notna()]
    pids = s["post_id"].to_numpy()
    ages, views = s["age_h"].to_numpy(float), s["views"].to_numpy(float)
    out = {}
    for a, b in group_bounds(pids):
        pid = pids[a]
        vf = final_views.get(pid, np.nan)
        if not np.isfinite(vf) or vf <= 0 or ages[a] > cfg.max_first_snapshot_h:
            out[pid] = np.nan
            continue
        xs = np.concatenate([[0.0], ages[a:b]])
        ys = np.concatenate([[0.0], views[a:b]])
        target = 0.5 * vf
        idx = int(np.argmax(ys >= target))
        if ys[idx] < target:
            out[pid] = np.nan
            continue
        x0, x1, y0, y1 = xs[idx - 1], xs[idx], ys[idx - 1], ys[idx]
        out[pid] = x1 if y1 == y0 else x0 + (target - y0) * (x1 - x0) / (y1 - y0)
    return pd.Series(out, dtype=float)


def predict_final(views_wide: pd.DataFrame, ref_pos: dict, cfg: Config) -> pd.DataFrame:
    """log V̂_final = log V_early + médiane_ref(log V_final − log V_early).

    Modèle naïf de référence : tout modèle plus élaboré (régression, Hawkes) doit le battre.
    residu = log V_final réel − log V̂_final  → « outlier inexpliqué » v0.
    """
    e, f = cfg.early_age_h, cfg.final_age_h
    vw = views_wide.reindex(columns=[e, f])
    ve, vf = np.log1p(vw[e].to_numpy(float)), np.log1p(vw[f].to_numpy(float))
    growth = vf - ve
    median_growth = np.full(len(vw), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, pid in enumerate(vw.index):
            g = growth[ref_pos.get(pid, [])]
            if np.isfinite(g).sum() >= cfg.ref_min_values:
                median_growth[i] = np.nanmedian(g)
    pred = ve + median_growth
    return pd.DataFrame({"vues_predites": np.expm1(pred), "residu": vf - pred}, index=vw.index)


def velocity(post_ids, s: pd.DataFrame, views_wide: pd.DataFrame, ref_pos: dict, cfg: Config) -> pd.DataFrame:
    idx = pd.Index(post_ids, name="post_id")
    ages = list(cfg.ages_h)
    vw = views_wide.reindex(index=idx, columns=ages)

    increments = vw.diff(axis=1)
    increments[ages[0]] = vw[ages[0]]
    out = pd.DataFrame(index=idx)
    out["vitesse_max_vph"] = (increments / np.diff([0, *ages])).max(axis=1)
    base = vw[cfg.tail_base_age_h]
    out["traine"] = vw[cfg.final_age_h] / base.where(base > 0)
    out["demi_vie_h"] = half_life(s, vw[cfg.final_age_h], cfg)
    return out.join(predict_final(views_wide, ref_pos, cfg))
