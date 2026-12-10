"""Performance : le post a-t-il fait mieux que d'habitude ?"""

import math
import warnings

import numpy as np
import pandas as pd

from .config import Config
from .stats import percentile_cols, pct_rank, pooled_smoothed_rate, robust_center_scale_cols, robust_z_cols


# ---------------------------------------------------------------- engagement
def rarity_weights(latest: pd.DataFrame, cfg: Config) -> dict[str, float]:
    """w_k = médiane(likes) / médiane(k) : chaque action pèse ce qu'elle est rare."""
    weights: dict[str, float] = {}
    likes = latest["likes"]
    for k, default in cfg.default_weights.items():
        col = latest[k]
        both = likes.notna() & col.notna()
        wk = math.nan
        if both.sum() >= 5:
            ml, mk = likes[both].median(), col[both].median()
            if ml > 0 and mk > 0:
                wk = ml / mk
            else:
                sl, sk = likes[both].sum(), col[both].sum()
                if sl > 0 and sk > 0:
                    wk = sl / sk
        weights[k] = float(np.clip(wk, *cfg.weight_bounds)) if math.isfinite(wk) else float(default)
    return weights


def engagement(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    e = df["likes"].fillna(0).astype(float)
    for k, w in weights.items():
        e = e + w * df[k].fillna(0).astype(float)
    all_nan = df[["likes", *weights]].isna().all(axis=1)
    return e.mask(all_nan)


# ----------------------------------------------------------------- références
def reference_sets(posts: pd.DataFrame, cfg: Config) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Pour chaque post : les N posts précédents du compte (même format si possible).

    Modes : historique_format > historique > compte_loo (compte entier hors post, utilise le futur :
    à signaler) > insuffisant.
    """
    refs: dict[str, list[str]] = {}
    modes: dict[str, str] = {}
    ordered = posts.sort_values(["published_at", "post_id"])
    for _, g in ordered.groupby("account_id", sort=False):
        ids = g["post_id"].tolist()
        fmts = g["format"].tolist()
        times = g["published_at"].tolist()
        for i, pid in enumerate(ids):
            same = [p for p, f in zip(ids[:i], fmts[:i]) if f == fmts[i]][-cfg.ref_size:]
            if len(same) >= cfg.ref_min:
                refs[pid], modes[pid] = same, "historique_format"
                continue
            prev = ids[:i][-cfg.ref_size:]
            if len(prev) >= cfg.ref_min:
                refs[pid], modes[pid] = prev, "historique"
                continue
            others = sorted((abs((times[j] - times[i]).total_seconds()), ids[j]) for j in range(len(ids)) if j != i)
            others = [p for _, p in others[: cfg.ref_size]]
            if len(others) >= cfg.ref_min_values:
                refs[pid], modes[pid] = others, "compte_loo"
            else:
                refs[pid], modes[pid] = [], "insuffisant"
    return refs, modes


# ------------------------------------------------------------------- outliers
def ref_positions(index: pd.Index, refs: dict) -> dict[str, np.ndarray]:
    """Convertit une fois les références (ids) en positions de ligne dans `index` (ids absents ignorés)."""
    pos = {pid: i for i, pid in enumerate(index)}
    return {pid: np.array([pos[r] for r in ids if r in pos], dtype=int) for pid, ids in refs.items()}


def prior_scales(log_values: np.ndarray, account_codes: np.ndarray, min_n: int) -> np.ndarray:
    """Échelle a priori par âge : médiane, sur les comptes, de l'échelle robuste de log(1+vues)."""
    per_account = []
    for code in np.unique(account_codes):
        _, scale, n = robust_center_scale_cols(log_values[account_codes == code])
        per_account.append(np.where(n >= min_n, scale, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.vstack(per_account), axis=0) if per_account else np.full(log_values.shape[1], np.nan)


def outlier_scores(post_ids, views_wide: pd.DataFrame, ref_pos: dict, cfg: Config,
                   account_of: pd.Series) -> pd.DataFrame:
    """z robuste, ratio à la médiane et percentile, à âge égal, pour chaque âge standard."""
    ages = list(cfg.ages_h)
    arr = views_wide.reindex(columns=ages).to_numpy(float)
    logs = np.log1p(arr)
    prior = prior_scales(logs, account_of.reindex(views_wide.index).to_numpy(), cfg.ref_min)
    row_of = {pid: i for i, pid in enumerate(views_wide.index)}
    no_ref = np.empty(0, dtype=int)

    post_ids = list(post_ids)
    Z, R, P = (np.full((len(post_ids), len(ages)), np.nan) for _ in range(3))
    for i, pid in enumerate(post_ids):
        row = row_of.get(pid)
        if row is None:
            continue
        refs = ref_pos.get(pid, no_ref)
        block = arr[refs]
        enough = np.isfinite(block).sum(axis=0) >= cfg.ref_min_values
        Z[i] = np.where(enough, robust_z_cols(logs[row], logs[refs], prior, cfg.scale_prior_weight), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(block, axis=0) if len(refs) else np.full(len(ages), np.nan)
            R[i] = np.where(enough & (med > 0), arr[row] / med, np.nan)
        P[i] = np.where(enough, percentile_cols(arr[row], block), np.nan)

    out = pd.DataFrame(index=pd.Index(post_ids, name="post_id"))
    for j, a in enumerate(ages):
        out[f"z_{a}h"], out[f"ratio_{a}h"], out[f"pct_{a}h"] = Z[:, j], R[:, j], P[:, j]

    # Score retenu = âge le plus avancé où le z existe.
    has_z = np.isfinite(Z)
    last = np.where(has_z.any(axis=1), len(ages) - 1 - np.argmax(has_z[:, ::-1], axis=1), -1)
    pick = lambda m: np.where(last >= 0, m[np.arange(len(post_ids)), last], np.nan)
    out["age_score_h"] = np.where(last >= 0, np.asarray(ages, float)[last], np.nan)
    out["z"], out["ratio"], out["pct_compte"] = pick(Z), pick(R), pick(P)
    return out


# ---------------------------------------------------------------- assemblage
def performance(posts: pd.DataFrame, accounts: pd.DataFrame, latest: pd.DataFrame, views_wide: pd.DataFrame,
                ref_pos: dict, modes: dict, weights: dict, cfg: Config) -> pd.DataFrame:
    account_of = posts.set_index("post_id")["account_id"]
    out = outlier_scores(posts["post_id"], views_wide, ref_pos, cfg, account_of)
    out["mode_reference"] = pd.Series(modes)

    lat = latest.reindex(out.index)
    e = engagement(lat, weights)
    views = lat["views"]
    acc = account_of.reindex(out.index)
    out["engagement"] = e
    out["er_brut"] = e / views.where(views > 0)
    out["er"] = pooled_smoothed_rate(e, views, cfg.er_prior_weight, groups=acc)  # prior = taux global du compte

    # Percentile du ratio au sein de la niche (« surperforme-t-il plus que les autres ne surperforment ? »).
    niche = accounts.set_index("account_id")["niche"].reindex(acc).to_numpy()
    out["pct_niche"] = out["ratio"].groupby(niche).transform(pct_rank)
    return out
