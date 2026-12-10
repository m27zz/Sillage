"""Vélocité, cycle de vie et prédiction précoce."""

import numpy as np
import pandas as pd

from .config import Config


def half_life(s: pd.DataFrame, final_views: pd.Series, cfg: Config) -> pd.Series:
    """Âge (h) auquel le post atteint 50 % de ses vues à l'âge final. Interpolation linéaire depuis (0, 0)."""
    out = {}
    for pid, g in s.groupby("post_id", sort=False):
        vf = final_views.get(pid, np.nan)
        g = g[g["views"].notna()]
        if not np.isfinite(vf) or vf <= 0 or g.empty or g["age_h"].iloc[0] > cfg.max_first_snapshot_h:
            out[pid] = np.nan
            continue
        xs = np.concatenate([[0.0], g["age_h"].to_numpy(float)])
        ys = np.concatenate([[0.0], np.maximum.accumulate(g["views"].to_numpy(float))])
        target = 0.5 * vf
        idx = np.argmax(ys >= target)
        if ys[idx] < target:
            out[pid] = np.nan
            continue
        x0, x1, y0, y1 = xs[idx - 1], xs[idx], ys[idx - 1], ys[idx]
        out[pid] = x1 if y1 == y0 else x0 + (target - y0) * (x1 - x0) / (y1 - y0)
    return pd.Series(out, dtype=float)


def predict_final(views_wide: pd.DataFrame, refs: dict, cfg: Config) -> pd.DataFrame:
    """log V̂_final = log V_early + médiane_ref(log V_final − log V_early).

    Modèle naïf de référence : tout modèle plus élaboré (régression, Hawkes) doit le battre.
    residu = log V_final réel − log V̂_final  → « outlier inexpliqué » v0.
    """
    e, f = cfg.early_age_h, cfg.final_age_h
    rows = {}
    if e not in views_wide.columns or f not in views_wide.columns:
        return pd.DataFrame(columns=["vues_predites", "residu"])
    growth = np.log1p(views_wide[f]) - np.log1p(views_wide[e])
    for pid in views_wide.index:
        ve = views_wide.at[pid, e]
        g = growth.reindex(refs.get(pid, [])).dropna()
        if not np.isfinite(ve) or len(g) < cfg.ref_min_values:
            rows[pid] = (np.nan, np.nan)
            continue
        pred = np.expm1(np.log1p(ve) + float(np.median(g)))
        vf = views_wide.at[pid, f]
        rows[pid] = (pred, np.log1p(vf) - np.log1p(pred) if np.isfinite(vf) else np.nan)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["vues_predites", "residu"])


def velocity(post_ids, s: pd.DataFrame, views_wide: pd.DataFrame, perf: pd.DataFrame, refs: dict,
             cfg: Config) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.Index(post_ids, name="post_id"))
    va = cfg.velocity_age_h
    out[f"velocite_{va}h"] = perf.get(f"ratio_{va}h")

    if not views_wide.empty:
        ages = [a for a in cfg.ages_h if a in views_wide.columns]
        speeds = []
        prev = 0
        for a in ages:
            base = views_wide[prev] if prev in views_wide.columns else 0.0
            speeds.append((views_wide[a] - base) / (a - prev))
            prev = a
        out["vitesse_max_vph"] = pd.concat(speeds, axis=1).max(axis=1)
        f = cfg.final_age_h
        if f in views_wide.columns and 24 in views_wide.columns:
            out["traine"] = views_wide[f] / views_wide[24].where(views_wide[24] > 0)
        out["demi_vie_h"] = half_life(s, views_wide[f] if f in views_wide.columns else pd.Series(dtype=float), cfg)
        out = out.join(predict_final(views_wide, refs, cfg))
    for c in ("vitesse_max_vph", "traine", "demi_vie_h", "vues_predites", "residu"):
        if c not in out.columns:
            out[c] = np.nan
    return out
