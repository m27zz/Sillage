"""Performance : le post a-t-il fait mieux que d'habitude ?"""

import math

import numpy as np
import pandas as pd

from .config import Config
from .stats import percentile_of, pct_rank, robust_center_scale, robust_z, smoothed_rate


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
def prior_scales(views_wide: pd.DataFrame, account_of: pd.Series) -> dict:
    """Échelle a priori par âge : médiane, sur les comptes, de l'échelle robuste de log(1+vues)."""
    out = {}
    if views_wide.empty:
        return out
    acc = account_of.reindex(views_wide.index)
    for a in views_wide.columns:
        scales = [robust_center_scale(np.log1p(g.dropna().to_numpy(float)))[1]
                  for _, g in views_wide[a].groupby(acc.values) if g.notna().sum() >= 5]
        scales = [s for s in scales if np.isfinite(s)]
        out[a] = float(np.median(scales)) if scales else np.nan
    return out


def outlier_scores(post_ids, views_wide: pd.DataFrame, refs: dict, cfg: Config,
                   account_of: pd.Series) -> pd.DataFrame:
    """z robuste, ratio à la médiane et percentile, à âge égal, pour chaque âge standard."""
    rows = []
    ages = list(cfg.ages_h)
    prior = prior_scales(views_wide, account_of)
    for pid in post_ids:
        row: dict = {"post_id": pid}
        ref = refs.get(pid, [])
        final_age = np.nan
        for a in ages:
            z = ratio = pct = np.nan
            if pid in views_wide.index and a in views_wide.columns:
                x = views_wide.at[pid, a]
                refv = views_wide[a].reindex(ref).dropna().to_numpy(float)
                if np.isfinite(x) and refv.size >= cfg.ref_min_values:
                    z = robust_z(np.log1p(x), np.log1p(refv), prior.get(a, np.nan), cfg.scale_prior_weight)
                    med = float(np.median(refv))
                    ratio = x / med if med > 0 else np.nan
                    pct = percentile_of(x, refv)
            row[f"z_{a}h"], row[f"ratio_{a}h"], row[f"pct_{a}h"] = z, ratio, pct
            if np.isfinite(z):
                final_age = a
        row["age_score_h"] = final_age
        if np.isfinite(final_age):
            a = int(final_age)
            row["z"], row["ratio"], row["pct_compte"] = row[f"z_{a}h"], row[f"ratio_{a}h"], row[f"pct_{a}h"]
        else:
            row["z"] = row["ratio"] = row["pct_compte"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("post_id")


# ---------------------------------------------------------------- assemblage
def performance(posts: pd.DataFrame, accounts: pd.DataFrame, latest: pd.DataFrame, views_wide: pd.DataFrame,
                refs: dict, modes: dict, weights: dict, cfg: Config) -> pd.DataFrame:
    account_of = posts.set_index("post_id")["account_id"]
    out = outlier_scores(posts["post_id"], views_wide, refs, cfg, account_of)
    out["mode_reference"] = pd.Series(modes)

    lat = latest.reindex(out.index)
    e = engagement(lat, weights)
    views = lat["views"]
    out["engagement"] = e
    out["er_brut"] = e / views.where(views > 0)

    # Prior = taux d'engagement global du compte.
    acc = posts.set_index("post_id")["account_id"].reindex(out.index)
    ok = e.notna() & views.notna() & (views > 0)
    sums = pd.DataFrame({"e": e[ok], "v": views[ok], "acc": acc[ok]}).groupby("acc")[["e", "v"]].sum()
    prior = (sums["e"] / sums["v"]).reindex(acc).to_numpy()
    out["er"] = smoothed_rate(e.to_numpy(float), views.to_numpy(float), prior, cfg.er_prior_weight)

    # Percentile du ratio au sein de la niche (« surperforme-t-il plus que les autres ne surperforment ? »).
    niche = accounts.set_index("account_id")["niche"].reindex(acc).to_numpy()
    out["pct_niche"] = (pd.DataFrame({"ratio": out["ratio"], "niche": niche}, index=out.index)
                        .groupby("niche")["ratio"].transform(pct_rank))
    return out
