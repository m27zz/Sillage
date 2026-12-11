"""Données de l'interface, indépendantes de Streamlit (donc testables)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..collect.store import Store
from ..engine import Engine, Results
from ..schema import Dataset
from ..stats import auc
from ..synthetic import generate
from ..virality import Forest, build_forest

QUESTIONS = {
    "viral": "Ce post s'est-il propagé au-delà de son audience habituelle ?",
    "reprise": "Son message a-t-il été repris par d'autres comptes ?",
}
ANSWERS = ("oui", "non", "incertain")
PHASE_LABELS = {"emergent": "émergent", "en_croissance": "en croissance", "stable": "stable",
                "en_declin": "en déclin", "eteint": "éteint"}
DEMO_LABELS = Path("out/demo/etiquettes.db")


@dataclass
class Bundle:
    mode: str                    # "demo" ou "base"
    source: str                  # chemin de la base, ou "corpus synthétique"
    dataset: Dataset             # validé
    results: Results
    forest: Forest
    handles: pd.Series           # account_id -> "@pseudo"
    urls: pd.Series              # post_id -> url (vide si inconnue)
    label_path: Path


def load(mode: str, db_path: str | None = None, seed: int = 7) -> Bundle:
    if mode == "demo":
        ds, _ = generate(seed=seed)
        source, label_path = "corpus synthétique", DEMO_LABELS
    else:
        store = Store(db_path)
        try:
            ds = store.to_dataset()
        finally:
            store.close()
        if ds.posts.empty:
            raise ValueError(f"aucun post dans {db_path} : lancer d'abord `python -m sillage collect tick`")
        source, label_path = str(db_path), Path(db_path)
    ds = ds.validated()
    res = Engine().run(ds)
    acc = ds.accounts.set_index("account_id")
    handles = ("@" + acc["handle"].where(acc["handle"] != "", acc.index.to_series()))
    urls = ds.posts.set_index("post_id")["url"] if "url" in ds.posts else pd.Series(dtype=str)
    return Bundle(mode, source, ds, res, build_forest(ds.posts, ds.edges), handles, urls.fillna(""), label_path)


# ------------------------------------------------------------------- tables
def posts_table(b: Bundle) -> pd.DataFrame:
    p, prof = b.results.posts, b.results.profile
    text = b.dataset.posts.set_index("post_id")["text"]
    return pd.DataFrame({
        "compte": p["account_id"].map(b.handles),
        "publie": p["published_at"],
        "texte": text.reindex(p.index).str.slice(0, 90),
        "hashtags": p["hashtags"],
        "vues": p["dernier_views"],
        "ratio": p["ratio"],
        "performance": prof["performance"],
        "velocite": prof["velocite"],
        "viralite": prof["viralite"],
        "conversation": prof["conversation"],
        "impact": prof["impact"],
        "diffusion": prof["classe_diffusion"],
        "suspect": prof["suspect"],
        "longue_traine": prof["longue_traine"],
        "bourrage": prof["bourrage_hashtags"],
        "lien": b.urls.reindex(p.index),
    }, index=p.index).sort_values("publie", ascending=False)


def reference_curve(b: Bundle, post_id: str) -> pd.DataFrame:
    """Vues du post à chaque âge standard, face à la médiane (et aux quartiles) de ses posts de référence."""
    at = b.results.at_age.pivot(index="post_id", columns="age_h", values="views")
    refs = [r for r in b.results.references.get(post_id, []) if r in at.index]
    out = pd.DataFrame({"age_h": at.columns.astype(int)})
    out["post"] = at.loc[post_id].to_numpy() if post_id in at.index else np.nan
    block = at.loc[refs] if refs else pd.DataFrame(columns=at.columns)
    out["mediane"] = block.median().reindex(at.columns).to_numpy()
    out["q1"] = block.quantile(0.25).reindex(at.columns).to_numpy()
    out["q3"] = block.quantile(0.75).reindex(at.columns).to_numpy()
    out["n_ref"] = block.notna().sum().reindex(at.columns).to_numpy()
    return out


def cascade_dot(b: Bundle, post_id: str, max_nodes: int = 60) -> str | None:
    """Arbre de reprises du post au format DOT (None s'il n'a pas de reprise)."""
    desc = b.forest.descendants(post_id)
    if not desc:
        return None
    acc = b.results.posts["account_id"]
    views = b.results.posts["dernier_views"]

    def label(pid):
        v = views.get(pid)
        vues = f"{v:,.0f} vues".replace(",", " ") if pd.notna(v) else "vues ?"
        return f'"{pid}" [label="{b.handles.get(acc[pid], acc[pid])}\\n{vues}"];'

    nodes = [post_id] + [d for d, _ in desc][: max_nodes - 1]
    keep = set(nodes)
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded", fontname="sans-serif", fontsize=10];']
    lines += [label(n) for n in nodes]
    lines += [f'"{b.forest.parent[n]}" -> "{n}";' for n in nodes[1:] if b.forest.parent.get(n) in keep]
    if len(desc) + 1 > max_nodes:
        lines.append(f'"plus" [label="+ {len(desc) + 1 - max_nodes} autres", shape=plaintext];')
    lines.append("}")
    return "\n".join(lines)


def _post_rows(b: Bundle, ids) -> pd.DataFrame:
    p = b.results.posts.loc[list(ids)]
    text = b.dataset.posts.set_index("post_id")["text"]
    return pd.DataFrame({
        "compte": p["account_id"].map(b.handles), "publie": p["published_at"], "vues": p["dernier_views"],
        "impact": b.results.profile["impact"].reindex(p.index), "texte": text.reindex(p.index).str.slice(0, 90),
    }, index=p.index)


def narrative_posts(b: Bundle, narrative_id: str) -> pd.DataFrame:
    pn = b.results.post_narratives
    return _post_rows(b, pn.loc[pn["narratif_id"] == narrative_id, "post_id"]).sort_values("publie")


def hashtag_posts(b: Bundle, hashtag: str) -> pd.DataFrame:
    ph = b.results.post_hashtags
    return _post_rows(b, ph.loc[ph["hashtag"] == hashtag, "post_id"]).sort_values("publie")


def hashtags_table(b: Bundle, min_accounts: int = 1, show_generic: bool = False) -> pd.DataFrame:
    h = b.results.hashtags
    h = h[(h["n_comptes"] >= min_accounts) & (show_generic | ~h["generique"])]
    return h.assign(premier=h["premier_compte"].map(b.handles), phase=h["phase"].map(PHASE_LABELS))


def family_posts(b: Bundle, family: str) -> pd.DataFrame:
    """Posts d'une famille de hashtags, une ligne par (post, variante) ; colonne « variante »."""
    tags = b.results.hashtags
    members = tags.loc[tags["famille"] == family, ["hashtag", "forme"]]
    ph = b.results.post_hashtags.merge(members, on="hashtag")
    rows = _post_rows(b, ph["post_id"]).reset_index()
    return rows.assign(variante=ph["forme"].to_numpy()).sort_values("publie")


# --------------------------------------------------------------- étiquetage
def labeling_queue(b: Bundle, labels: pd.DataFrame, order: str, seed: int = 0) -> list[str]:
    """Posts pas encore étiquetés sur toutes les questions. Ordre : « aleatoire » (graine fixe)
    ou « contraste » (alternance des plus hauts et plus bas scores de viralité, pour couvrir les extrêmes)."""
    done = labels.groupby("post_id")["question"].nunique() if not labels.empty else pd.Series(dtype=int)
    todo = [p for p in b.results.posts.index if done.get(p, 0) < len(QUESTIONS)]
    if order == "contraste":
        ranked = b.results.profile["viralite"].reindex(todo).sort_values(ascending=False).index.tolist()
        out = []
        while ranked:
            out.append(ranked.pop(0))
            if ranked:
                out.append(ranked.pop())
        return out
    rng = np.random.default_rng(seed)
    return list(rng.permutation(todo))


def calibration(b: Bundle, labels: pd.DataFrame) -> pd.DataFrame:
    """Pouvoir de séparation (AUC) de chaque axe du profil pour chaque question étiquetée.
    Les réponses « incertain » sont exclues."""
    rows = []
    if labels.empty:
        return pd.DataFrame(columns=["question", "axe", "auc", "oui", "non"])
    prof = b.results.profile
    for q in QUESTIONS:
        lab = labels[(labels["question"] == q) & labels["value"].isin(["oui", "non"])].set_index("post_id")["value"]
        lab = lab[lab.index.isin(prof.index)]
        for axis in ("performance", "velocite", "viralite", "conversation", "impact"):
            rows.append({"question": q, "axe": axis, "auc": auc(prof.loc[lab.index, axis], lab.eq("oui")),
                         "oui": int(lab.eq("oui").sum()), "non": int(lab.eq("non").sum())})
    return pd.DataFrame(rows)
