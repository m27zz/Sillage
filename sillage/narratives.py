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
from .stats import community_spread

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
    """TF-IDF (unigrammes) haché en `dim` dimensions, normalisé L2, sans dépendance.

    `threshold` : seuil de similarité adapté à cet embedder (calibré sur le corpus synthétique,
    à recalibrer sur données réelles). Un embedder personnalisé peut exposer le sien."""

    threshold = 0.40

    def __init__(self, dim: int = 2048):
        self.dim, self.idf = dim, None

    def _indices(self, text: str) -> list[int]:
        return [zlib.crc32(t.encode()) % self.dim for t in tokenize(text)]

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        df = np.zeros(self.dim)
        for t in texts:
            df[list(set(self._indices(t)))] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1.0
        return self

    def __call__(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for i, c in Counter(self._indices(t)).items():
                m[r, i] = 1.0 + math.log(c)
        if self.idf is not None:
            m *= self.idf.astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cluster_online(vectors: np.ndarray, threshold: float) -> tuple[list[int], list[float]]:
    """Affectation chronologique aux centroïdes (vecteurs déjà triés par date).
    Les centroïdes vivent dans un tableau préalloué dont la capacité double au besoin."""
    cap = 64
    sums = np.zeros((cap, vectors.shape[1]), dtype=np.float32)
    cents = np.zeros_like(sums)
    k = 0
    labels, sims = [], []
    for v in vectors:
        if k:
            s = cents[:k] @ v
            j = int(np.argmax(s))
            if s[j] >= threshold:
                sums[j] += v
                cents[j] = _l2(sums[j])
                labels.append(j)
                sims.append(float(s[j]))
                continue
        if k == cap:
            cap *= 2
            sums = np.vstack([sums, np.zeros_like(sums)])
            cents = np.vstack([cents, np.zeros_like(cents)])
        sums[k] = v
        cents[k] = _l2(v)
        labels.append(k)
        sims.append(1.0)
        k += 1
    return labels, sims


NARRATIVE_COLS = ["narratif_id", "n_posts", "n_comptes", "debut", "portee_vues", "n_communautes",
                  "entropie_communautes", "duree_de_vie_h", "t50_adoption_h", "derive", "mots_cles"]


def narratives(posts: pd.DataFrame, latest: pd.DataFrame, communities: pd.Series, forest, cfg: Config,
               claim_extractor: ClaimExtractor | None = None, embedder: Embedder | None = None):
    """Renvoie (table des narratifs, table post↔narratif, table par post : narratif principal + impact I_p)."""
    extract = claim_extractor or default_claims
    post_ids = posts["post_id"].tolist()
    per_post = pd.DataFrame({"narratif_id": pd.Series(index=post_ids, dtype=object), "impact": 0.0},
                            index=pd.Index(post_ids, name="post_id"))
    ordered = posts.sort_values(["published_at", "post_id"])
    claim_rows = [(pid, c) for pid, text in zip(ordered["post_id"], ordered["text"]) for c in extract(text)]
    if not claim_rows:
        return pd.DataFrame(columns=NARRATIVE_COLS), pd.DataFrame(columns=["post_id", "narratif_id", "similarite"]), per_post

    claims = [c for _, c in claim_rows]
    if embedder is None:
        embedder = HashingEmbedder().fit(claims)
    threshold = cfg.narrative_threshold if cfg.narrative_threshold is not None else getattr(embedder, "threshold", 0.8)
    vecs = np.asarray(embedder(claims), dtype=np.float32)
    labels, sims = cluster_online(vecs, threshold)

    pn = (pd.DataFrame({"post_id": [p for p, _ in claim_rows], "narratif_id": [f"N{l + 1:04d}" for l in labels],
                        "similarite": sims})
          .sort_values("similarite", ascending=False).drop_duplicates(["post_id", "narratif_id"]))
    per_post["narratif_id"] = pn.drop_duplicates("post_id").set_index("post_id")["narratif_id"]

    # Tableaux par position de post (évite les accès pandas dans les boucles).
    pos = {pid: i for i, pid in enumerate(post_ids)}
    pub = posts["published_at"]
    hours = ((pub - pub.min()).dt.total_seconds() / 3600).to_numpy()
    acc_ids = posts["account_id"].to_numpy()
    acc_code = pd.factorize(posts["account_id"])[0]
    views = latest["views"].reindex(post_ids).to_numpy(float)
    texts = posts["text"].tolist()

    # Un vecteur par post = somme normalisée de ses affirmations ; -1 si le post n'en a pas.
    claim_pos = np.array([pos[p] for p, _ in claim_rows])
    vec_posts, vec_of_claim = np.unique(claim_pos, return_inverse=True)
    post_vecs = np.zeros((len(vec_posts), vecs.shape[1]), dtype=np.float32)
    np.add.at(post_vecs, vec_of_claim, vecs)
    norms = np.linalg.norm(post_vecs, axis=1, keepdims=True)
    post_vecs = np.divide(post_vecs, norms, out=np.zeros_like(post_vecs), where=norms > 0)
    vec_row = np.full(len(post_ids), -1)
    vec_row[vec_posts] = np.arange(len(vec_posts))

    # ------------------------------------------------------- table des narratifs
    comm = communities.to_dict()
    members_of: dict[str, np.ndarray] = {}
    rows = []
    for nid, grp in pn.groupby("narratif_id"):
        m = np.array([pos[p] for p in grp["post_id"]])
        m = m[np.argsort(hours[m], kind="stable")]
        members_of[nid] = m
        h = hours[m] - hours[m[0]]
        accs, first_idx = np.unique(acc_ids[m], return_index=True)  # m trié par date : 1re apparition
        first_by_acc = np.sort(h[first_idx])
        n_comm, h_comm = community_spread(accs, comm)
        late = m[h > np.median(h)]
        origin = post_vecs[vec_row[m[0]]]
        derive = 1.0 - float(np.mean(post_vecs[vec_row[late]] @ origin)) if len(m) >= 3 and len(late) else np.nan
        counts = Counter(t for i in m for t in set(tokenize(texts[i])))
        kw = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]  # ex-aequo : ordre alphabétique
        rows.append({
            "narratif_id": nid,
            "n_posts": len(m),
            "n_comptes": len(accs),
            "debut": pub.iloc[m[0]],
            "portee_vues": float(np.nansum(views[m])),
            "n_communautes": n_comm,
            "entropie_communautes": h_comm,
            "duree_de_vie_h": float(np.quantile(h, 0.95)),
            "t50_adoption_h": float(np.quantile(first_by_acc, 0.5, method="lower")) if len(accs) > 1 else np.nan,
            "derive": derive,
            "mots_cles": ", ".join(w for w, _ in kw),
        })
    narr = pd.DataFrame(rows, columns=NARRATIVE_COLS).sort_values(
        ["n_comptes", "portee_vues"], ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------- impact I_p
    log_views = np.log1p(np.nan_to_num(views))
    narr_of = pn.groupby("post_id")["narratif_id"].agg(list).to_dict()
    for p_id in post_ids:
        p = pos[p_id]
        desc = np.array([pos[d] for d, _ in forest.descendants(p_id)], dtype=int)
        parts = [members_of[n] for n in narr_of.get(p_id, [])] + [desc]
        targets = np.unique(np.concatenate(parts)) if any(len(x) for x in parts) else desc
        if not len(targets):
            continue
        dt = hours[targets] - hours[p]
        keep = (acc_code[targets] != acc_code[p]) & (dt > 0)
        targets, dt = targets[keep], dt[keep]
        if not len(targets):
            continue
        sim = np.zeros(len(targets))
        rows_t = vec_row[targets]
        if vec_row[p] >= 0:
            has = rows_t >= 0
            sim[has] = np.clip(post_vecs[rows_t[has]] @ post_vecs[vec_row[p]], 0, None)
        is_desc = np.isin(targets, desc)
        sim = np.where(is_desc, np.maximum(sim, cfg.descendant_min_sim), sim)
        bonus = np.where(is_desc, cfg.impact_edge_bonus, 1.0)
        per_post.iat[p, 1] = float(np.sum(sim * np.exp(-dt / cfg.impact_tau_h) * log_views[targets] * bonus))
    return narr, pn.reset_index(drop=True), per_post
