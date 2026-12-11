"""Influence : un compte fait-il bouger les choses ? Mesurée par l'effet produit, pas par les abonnés.

Les abonnés ne servent qu'à comparer : `ecart_influence_audience` = pct(influence) − pct(abonnés)
→ positif = compte sous-coté (plus influent que son audience ne le laisse croire).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from .config import Config
from .stats import mean_pct_rank, pct_rank


def pagerank(nodes: list[str], edges: list[tuple[str, str, float]], damping: float = 0.85,
             iters: int = 200, tol: float = 1e-10) -> dict[str, float]:
    """PageRank pondéré (itération de puissance, sans scipy). Arête u -> v : u reprend v."""
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    if n == 0:
        return {}
    out_w = np.zeros(n)
    src, dst, w = [], [], []
    for u, v, wt in edges:
        if u in idx and v in idx and u != v:
            src.append(idx[u]); dst.append(idx[v]); w.append(wt)
            out_w[idx[u]] += wt
    src, dst, w = np.array(src, int), np.array(dst, int), np.array(w, float)
    r = np.full(n, 1.0 / n)
    dangling = out_w == 0
    for _ in range(iters):
        new = np.full(n, (1 - damping) / n) + damping * r[dangling].sum() / n
        if len(src):
            np.add.at(new, dst, damping * r[src] * w / out_w[src])
        delta, r = np.abs(new - r).sum(), new
        if delta < tol:
            break
    return dict(zip(nodes, r))


def influence(accounts: pd.DataFrame, posts: pd.DataFrame, post_table: pd.DataFrame, forest,
              post_narr: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    end = posts["published_at"].max()
    window = posts[posts["published_at"] >= end - pd.Timedelta(days=cfg.influence_window_days)]
    in_window = set(window["post_id"])
    meta = posts.set_index("post_id")
    acc_of = meta["account_id"]
    followers = accounts.set_index("account_id")["followers"]
    ids = accounts["account_id"].tolist()

    out = pd.DataFrame(index=pd.Index(ids, name="account_id"))
    out["abonnes"] = followers
    out["n_posts"] = window.groupby("account_id").size().reindex(ids).fillna(0).astype(int)

    z = post_table["z"].reindex(window["post_id"])
    out["constance"] = (z > 1).groupby(window["account_id"].values).mean().where(
        z.notna().groupby(window["account_id"].values).sum() > 0)

    # Moyenne (et non médiane) : les reprises sont rares, la médiane vaudrait presque toujours 0.
    out["declenchement"] = post_table["reprises_directes"].reindex(window["post_id"]).groupby(
        window["account_id"].values).mean()

    # Portée déclenchée : comptes (distincts) ayant repris ce compte, pondérés par log(1 + abonnés).
    repreneurs: dict[str, set] = {a: set() for a in ids}
    pr_edges: Counter = Counter()  # (compte qui reprend, compte repris) -> nombre de reprises
    acc_map, log_followers = acc_of.to_dict(), np.log1p(followers.fillna(0)).to_dict()
    for tgt, src in forest.parent.items():
        a_src, a_tgt = acc_map[src], acc_map[tgt]
        if a_src == a_tgt or src not in in_window:
            continue
        repreneurs[a_src].add(a_tgt)
        pr_edges[(a_tgt, a_src)] += 1.0
    out["portee_declenchee"] = pd.Series(
        {a: sum(log_followers.get(x, 0.0) for x in s) for a, s in repreneurs.items()})

    # Initiateur : présent parmi les premiers q % d'un narratif adopté ensuite par ≥ k autres comptes.
    # Les hashtags (id « #… ») sont des narratifs déclarés : comptés aussi à part dans `hashtags_lances`.
    init = pd.Series(0, index=ids, dtype=float)
    tags_launched = pd.Series(0, index=ids, dtype=int)
    if not post_narr.empty:
        pn = post_narr[post_narr["post_id"].isin(in_window)].assign(
            account_id=lambda d: d["post_id"].map(acc_of),
            t=lambda d: d["post_id"].map(meta["published_at"]))
        for nid, g in pn.groupby("narratif_id"):
            if g["account_id"].nunique() - 1 < cfg.initiator_min_adopters:
                continue  # raccourci : la plupart des narratifs ont trop peu de comptes
            g = g.sort_values("t")
            k = max(1, math.ceil(cfg.initiator_quantile * len(g)))
            first = set(g["account_id"].iloc[:k])
            if len(set(g["account_id"]) - first) >= cfg.initiator_min_adopters:
                init[list(first)] += 1
                if str(nid).startswith("#"):
                    tags_launched[list(first)] += 1
    out["initiateur"] = init
    out["hashtags_lances"] = tags_launched

    out["centralite"] = pd.Series(pagerank(ids, [(u, v, w) for (u, v), w in pr_edges.items()]))

    out["score_influence"] = mean_pct_rank(
        out[["constance", "declenchement", "portee_declenchee", "initiateur", "centralite"]])
    out["ecart_influence_audience"] = pct_rank(out["score_influence"]) - pct_rank(out["abonnes"])
    return out.sort_values("score_influence", ascending=False)
