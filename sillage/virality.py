"""Viralité : propagation réelle (cascade de reprises) vs simple diffusion.

Forêt de diffusion : chaque post qui reprend un autre post (edge source -> target) reçoit UN parent
(la reprise explicite la plus ancienne). Viralité structurelle (Goel et al. 2016) :
    ν = 2·W(T) / (n(n−1)),  W = indice de Wiener (somme des distances entre toutes les paires).
Pour un arbre, W = Σ_arêtes taille(sous-arbre)·(n − taille(sous-arbre)) → calcul en O(n).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from .config import Config
from .stats import entropy, pct_rank, smoothed_rate

MENTION = re.compile(r"@([\w.]+)")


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
        node, cycle = src, False
        while node in forest.parent:  # garde-fou anti-cycle (dates égales)
            node = forest.parent[node]
            if node == tgt:
                cycle = True
                break
        if cycle or src == tgt:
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


def structural_virality(root: str, forest: Forest, sizes: dict[str, int]) -> float:
    n = sizes.get(root, 1)
    if n < 2:
        return 0.0
    w = sum(sizes[d] * (n - sizes[d]) for d, _ in forest.descendants(root))
    return 2.0 * w / (n * (n - 1))


# --------------------------------------------------------------- communautés
def account_communities(accounts: pd.DataFrame, posts: pd.DataFrame, edges: pd.DataFrame,
                        comments: pd.DataFrame, cfg: Config) -> pd.Series:
    """Communauté de chaque compte : fournie si présente, sinon Louvain sur un graphe
    (reprises entre comptes + recouvrement d'audience via commentateurs communs)."""
    given = accounts.set_index("account_id")["community"]
    if given.notna().all():
        return given.astype(str)

    g = nx.Graph()
    g.add_nodes_from(accounts["account_id"])
    acc_of = posts.set_index("post_id")["account_id"]
    if not edges.empty:
        for a, b in zip(edges["source_post"].map(acc_of), edges["target_post"].map(acc_of)):
            if a != b:
                w = g.get_edge_data(a, b, {}).get("weight", 0.0)
                g.add_edge(a, b, weight=w + 1.0)
    if not comments.empty:
        handles = set(accounts["handle"])
        aud = (comments.assign(acc=comments["post_id"].map(acc_of))
               .loc[lambda d: ~d["author"].isin(handles)].groupby("acc")["author"].agg(set))
        for a, b in combinations(aud.index, 2):
            shared = len(aud[a] & aud[b])
            if shared >= cfg.min_shared_commenters:
                jac = shared / len(aud[a] | aud[b])
                w = g.get_edge_data(a, b, {}).get("weight", 0.0)
                g.add_edge(a, b, weight=w + 10.0 * jac)

    detected = {}
    for i, comm in enumerate(nx.community.louvain_communities(g, weight="weight", seed=cfg.seed)):
        for a in comm:
            detected[a] = f"auto_{i}"
    return given.astype(object).where(given.notna(), pd.Series(detected)).astype(str)


# ----------------------------------------------------------------- viralité
def virality(posts: pd.DataFrame, latest: pd.DataFrame, forest: Forest, communities: pd.Series,
             cfg: Config, platform_of: pd.Series) -> pd.DataFrame:
    acc_of = posts.set_index("post_id")["account_id"]
    views = latest["views"].reindex(acc_of.index)
    shares = latest["shares"].reindex(acc_of.index)
    sizes = subtree_sizes(forest, acc_of.index)

    rows = {}
    for pid in acc_of.index:
        desc = forest.descendants(pid)
        n = 1 + len(desc)
        depth = max((d for _, d in desc), default=0)
        root_acc = acc_of[pid]
        other_accs = {acc_of[d] for d, _ in desc} - {root_acc}
        comms = [communities.get(a, a) for a in other_accs]
        v = views.get(pid, np.nan)
        desc_views = np.nansum([views.get(d, np.nan) for d, _ in desc]) if desc else 0.0
        amp = desc_views / v if (np.isfinite(v) and v > 0) else np.nan
        rows[pid] = {
            "n_cascade": n,
            "reprises_directes": sum(1 for d in forest.children.get(pid, []) if acc_of[d] != root_acc),
            "profondeur": depth,
            "viralite_structurelle": structural_virality(pid, forest, sizes),
            "comptes_repreneurs": len(other_accs),
            "n_communautes": len(set(comms)),
            "entropie_communautes": entropy(comms),
            "amplification": amp if n > 1 else 0.0,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "post_id"

    # Taux de partage lissé, prior = taux global de la plateforme.
    plat = acc_of.map(platform_of)
    ok = views.notna() & shares.notna() & (views > 0)
    prior = (shares[ok].groupby(plat[ok]).sum() / views[ok].groupby(plat[ok]).sum()).reindex(plat).to_numpy()
    out["taux_partage"] = smoothed_rate(shares.to_numpy(float), views.to_numpy(float), prior, cfg.rate_prior_weight)

    def classe(r) -> str:
        if r["n_cascade"] <= 1:
            return "aucune"
        if r["profondeur"] <= 1:
            return "directe"
        if r["n_communautes"] >= cfg.cascade_multi_min_communities:
            return "cascade_multi"
        return "cascade"

    out["classe_diffusion"] = out.apply(classe, axis=1)
    parts = [pct_rank(out[c]) for c in ("viralite_structurelle", "entropie_communautes", "amplification", "taux_partage")]
    out["score_viralite"] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    return out
