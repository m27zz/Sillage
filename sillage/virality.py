"""Viralité : propagation réelle (cascade de reprises) vs simple diffusion.

Forêt de diffusion : chaque post qui reprend un autre post (edge source -> target) reçoit UN parent
(la reprise explicite la plus ancienne). Viralité structurelle (Goel et al. 2016) :
    ν = 2·W(T) / (n(n−1)),  W = indice de Wiener (somme des distances entre toutes les paires).
Pour un arbre, W = Σ_arêtes taille(sous-arbre)·(n − taille(sous-arbre)) → calcul en O(n).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from .config import Config
from .stats import community_spread, mean_pct_rank, pooled_smoothed_rate


# -------------------------------------------------------------------- forêt
@dataclass
class Forest:
    parent: dict[str, str] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def descendants(self, root: str) -> list[tuple[str, int]]:
        """[(post, profondeur)] des descendants de root (hors root)."""
        out, stack = [], [(c, 1) for c in self.children.get(root, [])]
        while stack:
            node, d = stack.pop()
            out.append((node, d))
            stack.extend((c, d + 1) for c in self.children.get(node, []))
        return out


def build_forest(posts: pd.DataFrame, edges: pd.DataFrame) -> Forest:
    forest = Forest()
    if edges.empty:
        return forest
    pub = posts.set_index("post_id")["published_at"]
    e = edges.assign(t_src=edges["source_post"].map(pub), t_tgt=edges["target_post"].map(pub))
    e = e[e["t_src"] <= e["t_tgt"]]  # une reprise ne peut pas précéder sa source
    e = e.assign(t_edge=e["created_at"].fillna(e["t_tgt"])).sort_values(["t_edge", "t_src"], ascending=[True, False])
    for src, tgt in zip(e["source_post"], e["target_post"]):
        if tgt in forest.parent:
            continue
        node = src  # garde-fou anti-cycle (dates égales) : tgt ne doit pas être src ni un de ses ancêtres
        while node != tgt and node in forest.parent:
            node = forest.parent[node]
        if node == tgt:
            continue
        forest.parent[tgt] = src
        forest.children[src].append(tgt)
    return forest


def subtree_sizes(forest: Forest, nodes) -> dict[str, int]:
    sizes: dict[str, int] = {}

    def size(n: str) -> int:
        stack, order = [n], []
        while stack:
            x = stack.pop()
            if x in sizes:
                continue
            order.append(x)
            stack.extend(c for c in forest.children.get(x, []) if c not in sizes)
        for x in reversed(order):
            sizes[x] = 1 + sum(sizes[c] for c in forest.children.get(x, []))
        return sizes[n]

    for n in nodes:
        size(n)
    return sizes


def structural_virality(root: str, desc: list[tuple[str, int]], sizes: dict[str, int]) -> float:
    """`desc` = forest.descendants(root), passé par l'appelant qui l'a déjà calculé."""
    n = sizes.get(root, 1)
    if n < 2:
        return 0.0
    w = sum(sizes[d] * (n - sizes[d]) for d, _ in desc)
    return 2.0 * w / (n * (n - 1))


# --------------------------------------------------------------- communautés
def account_communities(accounts: pd.DataFrame, posts: pd.DataFrame, edges: pd.DataFrame,
                        comments: pd.DataFrame, cfg: Config) -> pd.Series:
    """Communauté de chaque compte : fournie si présente, sinon Louvain sur un graphe
    (reprises entre comptes + recouvrement d'audience via commentateurs communs)."""
    given = accounts.set_index("account_id")["community"]
    if given.notna().all():
        return given.astype(str)

    weights: Counter = Counter()
    acc_of = posts.set_index("post_id")["account_id"]
    for a, b in zip(edges["source_post"].map(acc_of), edges["target_post"].map(acc_of)):
        if a != b:
            weights[frozenset((a, b))] += 1.0
    if not comments.empty:
        handles = set(accounts["handle"])
        aud = (comments.assign(acc=comments["post_id"].map(acc_of))
               .loc[lambda d: ~d["author"].isin(handles)].groupby("acc")["author"].agg(set).to_dict())
        for a, b in combinations(aud, 2):
            shared = len(aud[a] & aud[b])
            if shared >= cfg.min_shared_commenters:
                weights[frozenset((a, b))] += 10.0 * shared / len(aud[a] | aud[b])

    g = nx.Graph()
    g.add_nodes_from(accounts["account_id"])
    g.add_weighted_edges_from((*pair, w) for pair, w in weights.items())

    detected = {}
    for i, comm in enumerate(nx.community.louvain_communities(g, weight="weight", seed=cfg.seed)):
        for a in comm:
            detected[a] = f"auto_{i}"
    return given.astype(object).where(given.notna(), pd.Series(detected)).astype(str)


# ----------------------------------------------------------------- viralité
def virality(posts: pd.DataFrame, latest: pd.DataFrame, forest: Forest, communities: pd.Series,
             cfg: Config, platform_of: pd.Series) -> pd.DataFrame:
    acc_series = posts.set_index("post_id")["account_id"]
    acc_of = acc_series.to_dict()
    views_s = latest["views"].reindex(acc_series.index)
    views = views_s.to_dict()
    comm = communities.to_dict()
    sizes = subtree_sizes(forest, acc_of)

    rows = {}
    for pid, root_acc in acc_of.items():
        desc = forest.descendants(pid)
        n = sizes[pid]
        other_accs = {acc_of[d] for d, _ in desc} - {root_acc}
        n_comm, h_comm = community_spread(other_accs, comm)
        v = views[pid]
        amp = np.nansum([views[d] for d, _ in desc]) / v if (np.isfinite(v) and v > 0) else np.nan
        rows[pid] = {
            "n_cascade": n,
            "reprises_directes": sum(1 for d in forest.children.get(pid, []) if acc_of[d] != root_acc),
            "profondeur": max((d for _, d in desc), default=0),
            "viralite_structurelle": structural_virality(pid, desc, sizes),
            "comptes_repreneurs": len(other_accs),
            "n_communautes": n_comm,
            "entropie_communautes": h_comm,
            "amplification": amp if n > 1 else 0.0,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "post_id"

    # Taux de partage lissé, prior = taux global de la plateforme.
    shares = latest["shares"].reindex(out.index)
    out["taux_partage"] = pooled_smoothed_rate(shares, views_s, cfg.rate_prior_weight,
                                               groups=acc_series.map(platform_of))

    # Classes : aucune reprise / reprises directes seulement / cascade / cascade multi-communautés.
    out["classe_diffusion"] = np.select(
        [out["n_cascade"] <= 1, out["profondeur"] <= 1, out["n_communautes"] >= cfg.cascade_multi_min_communities],
        ["aucune", "directe", "cascade_multi"], default="cascade")
    out["score_viralite"] = mean_pct_rank(
        out[["viralite_structurelle", "entropie_communautes", "amplification", "taux_partage"]])
    return out
