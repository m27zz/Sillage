"""Hashtags : des narratifs nommés par les créateurs eux-mêmes (#balancetonporc, #metoo…).

Un hashtag de mouvement est un narratif déclaré. On suit son adoption comme celle d'un narratif détecté dans
le texte : premier compte, comptes et communautés touchés, vitesse d'adoption, durée de vie, dérive du message.
S'y ajoute ce qui est propre aux hashtags :

- familles de variantes : un modèle repris et décliné (#balancetonporc → #balancetonbar ; #metoo → #metooinceste).
  Deux hashtags sont de la même famille s'ils partagent leurs `hashtag_family_prefix` premières lettres, ou si
  l'un (au moins `hashtag_family_min_root` lettres) est le début de l'autre. C'est un rapprochement lexical :
  il peut regrouper à tort deux hashtags qui commencent pareil (#entrepreneur, #entreprise) ;
- hashtags génériques (#fyp, #pourtoi…) : une liste connue, plus ceux qu'utilise au moins la moitié des comptes
  du panel. Ils ne disent rien du sujet : exclus des familles et de l'influence ;
- phase : émergent, en croissance, stable, en déclin, éteint ;
- déjà présent : apparu dans les premiers jours de la collecte, le hashtag circulait sans doute avant ;
  le premier compte observé n'est alors pas forcément celui qui l'a lancé.
"""

from __future__ import annotations

import os
import re
from itertools import repeat

import numpy as np
import pandas as pd

from .config import Config
from .narratives import Embedder, HashingEmbedder, _strip_accents
from .stats import community_spread

HASHTAG = re.compile(r"(?<![\w&])#(\w+)")
GENERIC = frozenset("""
fyp fypシ fypage fy foryou foryoupage foryourpage pourtoi pourtoii pourtoiii pourtoipage viral viralvideo virale
tiktok tiktokfr tiktokfrance trend trending tendance tendances xyzbca explore explorepage parati capcut duet duo
stitch
""".split())
GENERIC_MIN_PANEL = 10  # en dessous, la part de comptes qui utilisent un hashtag ne veut rien dire
PHASES = ("emergent", "en_croissance", "stable", "en_declin", "eteint")

HASHTAG_COLS = ["hashtag", "forme", "generique", "famille", "n_posts", "n_comptes", "n_communautes",
                "entropie_communautes", "premier_compte", "premier_post", "deja_present", "debut", "pic", "fin",
                "duree_de_vie_h", "t50_adoption_h", "phase", "portee_vues", "derive", "narratifs_lies"]
FAMILY_COLS = ["famille", "n_variantes", "variantes", "racine", "lanceurs", "n_comptes", "n_posts", "debut",
               "fin", "phase", "portee_vues"]


def normalize(tag: str) -> str:
    """Clé de comparaison : minuscules, sans accents ni tirets bas (#Été_2024 -> ete2024)."""
    return _strip_accents(tag).replace("_", "")


def extract(text) -> list[tuple[str, str]]:
    """(clé normalisée, forme d'origine) des hashtags d'un texte, sans doublon, dans l'ordre d'apparition."""
    out, seen = [], set()
    for raw in HASHTAG.findall(text if isinstance(text, str) else ""):
        key = normalize(raw)
        if len(key) < 2 or key.isdigit() or key in seen:
            continue
        seen.add(key)
        out.append((key, "#" + raw))
    return out


def post_hashtags(posts: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (post, hashtag). Source : le texte, plus la colonne facultative `hashtags` des posts
    (séparateurs : espace, virgule ou point-virgule ; le # est facultatif)."""
    extra = posts["hashtags"] if "hashtags" in posts else repeat("")
    rows = []
    for pid, text, more in zip(posts["post_id"], posts["text"], extra):
        found = extract(text)
        if isinstance(more, str) and more.strip():
            found += extract(" ".join("#" + t.lstrip("#") for t in re.split(r"[\s,;]+", more) if t))
        seen = set()
        for key, form in found:
            if key not in seen:
                seen.add(key)
                rows.append((pid, key, form))
    return pd.DataFrame(rows, columns=["post_id", "hashtag", "forme"])


def families(tags, prefix: int = 7, min_root: int = 5) -> dict[str, str]:
    """hashtag -> famille (« balanceton* »), pour les familles d'au moins deux hashtags."""
    tags = sorted(set(tags))
    tagset = set(tags)
    parent = {t: t for t in tags}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_with_key: dict[str, str] = {}
    for t in tags:
        if len(t) >= prefix:  # mêmes `prefix` premières lettres (un hashtag racine aussi long en fait partie)
            union(first_with_key.setdefault(t[:prefix], t), t)
        for k in range(min_root, min(len(t), prefix)):  # racine plus courte : #metoo -> #metooinceste
            if t[:k] in tagset:
                union(t[:k], t)
    groups: dict[str, list[str]] = {}
    for t in tags:
        groups.setdefault(find(t), []).append(t)
    out = {}
    for members in groups.values():
        if len(members) >= 2:
            stem = os.path.commonprefix(members) + "*"
            out.update(dict.fromkeys(members, stem))
    return out


def phase(times: pd.Series, now: pd.Timestamp, cfg: Config) -> str:
    """Phase d'un hashtag d'après ses dates d'utilisation (triées)."""
    dead = pd.Timedelta(hours=cfg.hashtag_dead_h)
    if now - times.iloc[-1] > dead:
        return "eteint"
    if now - times.iloc[0] <= dead:
        return "emergent"
    w = pd.Timedelta(hours=cfg.hashtag_trend_window_h)
    recent = int((times > now - w).sum())
    before = int(((times > now - 2 * w) & (times <= now - w)).sum())
    if recent > before:
        return "en_croissance"
    return "stable" if recent == before else "en_declin"


def _derive(rows: np.ndarray, vecs: np.ndarray) -> float:
    """1 − similarité moyenne des posts tardifs (après la médiane) au noyau (premiers 20 % des posts)."""
    if len(rows) < 5:
        return np.nan
    core = vecs[rows[: max(1, len(rows) // 5)]].sum(axis=0)
    norm = np.linalg.norm(core)
    late = rows[len(rows) // 2 + 1:]
    if norm == 0 or not len(late):
        return np.nan
    return float(1.0 - np.mean(vecs[late] @ (core / norm)))


def _linked_narratives(narr: pd.Series, top: int = 2) -> str:
    """Narratifs détectés dans le texte des posts du hashtag : « N0005 (80 %), N0012 (10 %) »."""
    counts = narr.dropna().value_counts()
    if counts.empty:
        return ""
    share = counts / len(narr)
    return ", ".join(f"{n} ({s:.0%})".replace("%", " %") for n, s in share.head(top).items())


def hashtags(posts: pd.DataFrame, latest: pd.DataFrame, communities: pd.Series, narrative_of_post: pd.Series,
             cfg: Config, now: pd.Timestamp, embedder: Embedder | None = None):
    """Renvoie (table des hashtags, table des familles, table post↔hashtag, table par post)."""
    ph = post_hashtags(posts)
    per_post = pd.DataFrame({"hashtags": "", "n_hashtags": 0}, index=pd.Index(posts["post_id"], name="post_id"))
    if ph.empty:
        return (pd.DataFrame(columns=HASHTAG_COLS), pd.DataFrame(columns=FAMILY_COLS),
                ph[["post_id", "hashtag"]], per_post)

    meta = posts.set_index("post_id")
    ph["account_id"] = ph["post_id"].map(meta["account_id"])
    ph["t"] = ph["post_id"].map(meta["published_at"])
    ph["vues"] = ph["post_id"].map(latest["views"])
    ph = ph.sort_values(["t", "post_id"], kind="stable").reset_index(drop=True)

    grouped = ph.groupby("post_id", sort=False)
    per_post["hashtags"] = grouped["forme"].agg(" ".join).reindex(per_post.index).fillna("")
    per_post["n_hashtags"] = grouped.size().reindex(per_post.index).fillna(0).astype(int)

    # Génériques : liste connue + hashtags présents chez au moins la moitié des comptes du panel.
    n_panel = posts["account_id"].nunique()
    share = ph.groupby("hashtag")["account_id"].nunique() / n_panel
    generic = (GENERIC | {normalize(t.lstrip("#")) for t in cfg.hashtag_generic_extra}) & set(share.index)
    if n_panel >= GENERIC_MIN_PANEL:
        generic |= set(share.index[share >= cfg.hashtag_generic_share])
    fam = families(set(share.index) - generic, cfg.hashtag_family_prefix, cfg.hashtag_family_min_root)

    # Vecteurs des textes sans leurs hashtags (sinon le hashtag commun gonfle la similarité) : pour la dérive.
    clean = [HASHTAG.sub(" ", t) if isinstance(t, str) else "" for t in posts["text"]]
    emb = embedder or HashingEmbedder().fit(clean)
    vecs = np.asarray(emb(clean), dtype=np.float32)
    row_of = {pid: i for i, pid in enumerate(posts["post_id"])}

    comm = communities.to_dict()
    censor = posts["published_at"].min() + pd.Timedelta(days=cfg.hashtag_censor_days)
    rows = []
    for tag, g in ph.groupby("hashtag", sort=False):
        t = g["t"]
        h = (t - t.iloc[0]).dt.total_seconds().to_numpy() / 3600
        firsts = g.drop_duplicates("account_id")  # g est trié par date : 1re utilisation de chaque compte
        n_comm, h_comm = community_spread(firsts["account_id"], comm)
        delays = np.sort(h[g.index.get_indexer(firsts.index)]) if len(firsts) > 1 else np.array([])
        daily = t.dt.floor("D").value_counts().sort_index()
        rows.append({
            "hashtag": tag,
            "forme": g["forme"].value_counts().index[0],
            "generique": tag in generic,
            "famille": fam.get(tag, ""),
            "n_posts": len(g),
            "n_comptes": len(firsts),
            "n_communautes": n_comm,
            "entropie_communautes": h_comm,
            "premier_compte": g["account_id"].iloc[0],
            "premier_post": g["post_id"].iloc[0],
            "deja_present": bool(t.iloc[0] < censor),
            "debut": t.iloc[0],
            "pic": daily.idxmax(),
            "fin": t.iloc[-1],
            "duree_de_vie_h": float(np.quantile(h, 0.95)),
            "t50_adoption_h": float(np.quantile(delays, 0.5, method="lower")) if len(delays) else np.nan,
            "phase": phase(t, now, cfg),
            "portee_vues": float(np.nansum(g["vues"])),
            "derive": _derive(np.array([row_of[p] for p in g["post_id"]]), vecs),
            "narratifs_lies": _linked_narratives(narrative_of_post.reindex(g["post_id"])),
        })
    tags = (pd.DataFrame(rows, columns=HASHTAG_COLS)
            .sort_values(["generique", "n_comptes", "portee_vues"], ascending=[True, False, False])
            .reset_index(drop=True))
    return tags, _family_table(tags, ph, now, cfg), ph[["post_id", "hashtag"]], per_post


def _family_table(tags: pd.DataFrame, ph: pd.DataFrame, now: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    rows = []
    for name, members in tags[tags["famille"] != ""].groupby("famille"):
        members = members.sort_values("debut")
        g = ph[ph["hashtag"].isin(members["hashtag"])].drop_duplicates("post_id")
        rows.append({
            "famille": name,
            "n_variantes": len(members),
            "variantes": ", ".join(members["forme"]),
            "racine": members["forme"].iloc[0],
            "lanceurs": members["premier_compte"].nunique(),
            "n_comptes": g["account_id"].nunique(),
            "n_posts": len(g),
            "debut": members["debut"].iloc[0],
            "fin": members["fin"].max(),
            "phase": phase(g["t"], now, cfg),
            "portee_vues": float(np.nansum(g["vues"])),
        })
    return (pd.DataFrame(rows, columns=FAMILY_COLS)
            .sort_values(["n_comptes", "portee_vues"], ascending=False).reset_index(drop=True))
