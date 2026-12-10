"""Impact informationnel : suivre un MESSAGE (pas des mots-clés) à travers les comptes.

1. Extraction des affirmations (callable texte -> list[str] ; par défaut : le texte entier).
   Version cible : un LLM extrait 1 à 3 affirmations centrales.
2. Embeddings (callable list[str] -> matrice normalisée ; par défaut : TF-IDF haché, sans dépendance).
   Version cible : modèle sémantique multilingue (seuil ~0.8).
3. Regroupement en ligne, chronologique : une affirmation rejoint le narratif dont le centroïde est
   le plus proche si cos ≥ seuil, sinon ouvre un nouveau narratif.
4. Impact d'un post p (heuristique temporelle, PAS causale) :
     I_p = Σ_q sim(p,q) · exp(−Δt/τ) · log(1+V_q) · bonus
   sur les posts q postérieurs d'autres comptes du même narratif, et les reprises explicites de p
   (bonus = impact_edge_bonus si q descend de p dans la forêt de diffusion).
"""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config
from .stats import entropy

STOPWORDS = set("""
le la les un une des de du et en au aux ce ces cet cette qui que quoi dont ou pour par sur dans avec sans
pas ne plus est sont ete etre avoir ont il elle ils elles on nous vous je tu me te se mon ma mes ton ta tes
son sa ses leur leurs notre votre mais donc car tout tous toute toutes tres bien fait faire comme aussi
the and for with are was this that you your our they have has not but all can will from what when who
""".split())
TOKEN = re.compile(r"[a-z0-9]+")

ClaimExtractor = Callable[[str], list[str]]
Embedder = Callable[[list[str]], np.ndarray]


def default_claims(text: str) -> list[str]:
    return [text] if len(tokenize(text)) >= 3 else []


def _strip_accents(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [w for w in TOKEN.findall(_strip_accents(text)) if len(w) >= 3 and w not in STOPWORDS]


class HashingEmbedder:
    """TF-IDF (unigrammes, bigrammes en option) haché en `dim` dimensions, normalisé L2."""

    def __init__(self, dim: int = 2048, bigrams: bool = False):
        self.dim, self.bigrams, self.idf = dim, bigrams, None

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        return toks + ([f"{a}_{b}" for a, b in zip(toks, toks[1:])] if self.bigrams else [])

    def _index(self, feat: str) -> int:
        return zlib.crc32(feat.encode()) % self.dim

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        df = np.zeros(self.dim)
        for t in texts:
            for i in {self._index(f) for f in self._features(t)}:
                df[i] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1.0
        return self

    def __call__(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for i, c in Counter(self._index(f) for f in self._features(t)).items():
                m[r, i] = 1.0 + math.log(c)
        if self.idf is not None:
            m *= self.idf.astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cluster_online(vectors: np.ndarray, threshold: float) -> tuple[list[int], list[float]]:
    """Affectation chronologique aux centroïdes (vecteurs déjà triés par date)."""
    sums: list[np.ndarray] = []
    cents = np.zeros((0, vectors.shape[1]), dtype=np.float32)
    labels, sims = [], []
    for v in vectors:
        if len(sums):
            s = cents @ v
            j = int(np.argmax(s))
            if s[j] >= threshold:
                sums[j] = sums[j] + v
                cents[j] = _l2(sums[j])
                labels.append(j)
                sims.append(float(s[j]))
                continue
        sums.append(v.copy())
        cents = np.vstack([cents, _l2(v)[None, :]])
        labels.append(len(sums) - 1)
        sims.append(1.0)
    return labels, sims


def narratives(posts: pd.DataFrame, latest: pd.DataFrame, communities: pd.Series, forest, cfg: Config,
               claim_extractor: ClaimExtractor | None = None, embedder: Embedder | None = None):
    """Renvoie (table des narratifs, table post↔narratif, série impact I_p par post)."""
    extract = claim_extractor or default_claims
    ordered = posts.sort_values(["published_at", "post_id"])
    claim_rows = [(pid, c) for pid, text in zip(ordered["post_id"], ordered["text"]) for c in extract(text)]
    empty_n = pd.DataFrame(columns=["narratif_id", "n_posts", "n_comptes", "debut", "portee_vues", "n_communautes",
                                    "entropie_communautes", "duree_de_vie_h", "t50_adoption_h", "derive", "mots_cles"])
    impact = pd.Series(0.0, index=pd.Index(posts["post_id"], name="post_id"), name="impact")
    if not claim_rows:
        return empty_n, pd.DataFrame(columns=["post_id", "narratif_id", "similarite"]), impact

    claims = [c for _, c in claim_rows]
    if embedder is None:
        embedder = HashingEmbedder().fit(claims)
    vecs = np.asarray(embedder(claims), dtype=np.float32)
    labels, sims = cluster_online(vecs, cfg.narrative_threshold)

    pn = (pd.DataFrame({"post_id": [p for p, _ in claim_rows], "narratif_id": [f"N{l + 1:04d}" for l in labels],
                        "similarite": sims})
          .sort_values("similarite", ascending=False).drop_duplicates(["post_id", "narratif_id"]))

    # Un vecteur par post = moyenne normalisée de ses affirmations.
    post_vec: dict[str, np.ndarray] = {}
    for (pid, _), v in zip(claim_rows, vecs):
        post_vec[pid] = post_vec.get(pid, 0) + v
    post_vec = {k: _l2(v) for k, v in post_vec.items()}

    meta = posts.set_index("post_id")
    views = latest["views"]
    rows = []
    for nid, grp in pn.groupby("narratif_id"):
        members = meta.loc[grp["post_id"]].sort_values("published_at")
        accs = members["account_id"]
        times = members["published_at"]
        t0 = times.iloc[0]
        hours = (times - t0).dt.total_seconds() / 3600
        first_by_acc = hours.groupby(accs.values).min().sort_values()
        comms = [communities.get(a, a) for a in accs.unique()]
        origin = post_vec[members.index[0]]
        late = members.index[hours > hours.median()]
        derive = 1.0 - float(np.mean([origin @ post_vec[p] for p in late])) if len(members) >= 3 and len(late) else np.nan
        kw = Counter(t for txt in members["text"] for t in set(tokenize(txt))).most_common(5)
        rows.append({
            "narratif_id": nid,
            "n_posts": len(members),
            "n_comptes": accs.nunique(),
            "debut": t0,
            "portee_vues": float(np.nansum(views.reindex(members.index))),
            "n_communautes": len(set(comms)),
            "entropie_communautes": entropy(comms),
            "duree_de_vie_h": float(hours.quantile(0.95)),
            "t50_adoption_h": float(first_by_acc.iloc[(len(first_by_acc) - 1) // 2]) if len(first_by_acc) > 1 else np.nan,
            "derive": derive,
            "mots_cles": ", ".join(w for w, _ in kw),
        })
    narr = pd.DataFrame(rows).sort_values(["n_comptes", "portee_vues"], ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------- impact I_p
    tau = cfg.impact_tau_h
    narr_members = pn.groupby("narratif_id")["post_id"].agg(list)
    narr_of = pn.groupby("post_id")["narratif_id"].agg(list)
    pub, acc = meta["published_at"], meta["account_id"]
    for p in posts["post_id"]:
        desc = {d for d, _ in forest.descendants(p)}
        targets = set(desc)
        for nid in narr_of.get(p, []):
            targets.update(narr_members[nid])
        total = 0.0
        for q in targets:
            if q == p or acc[q] == acc[p]:
                continue
            dt = (pub[q] - pub[p]).total_seconds() / 3600
            if dt <= 0:
                continue
            vp, vq = post_vec.get(p), post_vec.get(q)
            sim = max(0.0, float(vp @ vq)) if vp is not None and vq is not None else 0.0
            bonus = 1.0
            if q in desc:
                sim, bonus = max(sim, cfg.descendant_min_sim), cfg.impact_edge_bonus
            vq_views = views.get(q, np.nan)
            total += sim * math.exp(-dt / tau) * math.log1p(vq_views if np.isfinite(vq_views) else 0.0) * bonus
        impact[p] = total
    return narr, pn.reset_index(drop=True), impact
