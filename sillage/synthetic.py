"""Générateur de corpus synthétique réaliste, AVEC vérité terrain, pour valider le moteur
avant d'avoir des données scrapées.

Injecte : outliers, posts à longue traîne, engagement gonflé (bots), et des narratifs qui se propagent
(cascades mono-communauté et multi-communautés) à partir d'un compte initiateur.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import Dataset

SYLL = ["ka", "lo", "mi", "ra", "tu", "ne", "so", "vi", "pa", "de", "ri", "mo", "be", "la", "zu", "fi", "go", "na"]
FILLER = ["vraiment", "aujourd", "maintenant", "toujours", "encore", "franchement", "simple", "rapide",
          "incroyable", "important", "nouveau", "conseil", "astuce", "video", "histoire", "secret", "erreur",
          "methode", "resultat", "semaine"]
COMMENTS = {
    "question": ["c'est quoi exactement le {w} ?", "tu as une source pour {w} ?", "ça marche aussi avec {w} ?"],
    "accord": ["trop vrai", "merci pour {w}", "exactement ce que je pensais sur {w}", "top la vidéo", "enfin quelqu'un qui en parle"],
    "desaccord": ["c'est faux pour {w}", "pas d'accord du tout", "n'importe quoi ce {w}"],
    "ajout": ["perso j'ai testé {w} pendant deux mois et franchement le résultat dépend beaucoup de la façon dont on s'y prend au départ"],
    "tag": ["@user{j} regarde ça", "@user{j} @user{k} c'est pour vous"],
    "bruit": ["🔥🔥", "😂", "wow", "👏"],
}
COMMENT_P = {"question": .15, "accord": .45, "desaccord": .10, "ajout": .10, "tag": .10, "bruit": .10}
SPAM = ["super contenu 🔥 check my profile", "follow back stp", "gagne des followers lien en bio"]
AGES = np.array([1, 3, 6, 24, 72, 168, 336], dtype=float)


@dataclass
class Truth:
    outliers: set = field(default_factory=set)
    suspects: set = field(default_factory=set)
    long_tail: set = field(default_factory=set)
    topic_of_post: dict = field(default_factory=dict)
    propagating: dict = field(default_factory=dict)      # topic -> "multi" | "mono"
    origin_post: dict = field(default_factory=dict)      # topic -> post_id
    origin_account: dict = field(default_factory=dict)   # topic -> account_id


def generate(seed: int = 7, n_accounts: int = 40, n_communities: int = 4, n_topics: int = 16, days: int = 60,
             now: str = "2026-12-01") -> tuple[Dataset, Truth]:
    rng = np.random.default_rng(seed)
    now_ts = pd.Timestamp(now, tz="UTC")
    start = now_ts - pd.Timedelta(days=days)
    truth = Truth()

    # Vocabulaire : chaque topic a 4 mots « cœur » (toujours présents) + 4 mots « satellites ».
    vocab = set()
    while len(vocab) < n_topics * 8:
        vocab.add("".join(rng.choice(SYLL, size=3)))
    vocab = sorted(vocab)
    rng.shuffle(vocab)
    topics = [(vocab[k * 8:k * 8 + 4], vocab[k * 8 + 4:k * 8 + 8]) for k in range(n_topics)]

    def text_for(t: int) -> str:
        core, sat = topics[t]
        # Formulation cœur dans l'ordre (le « message »), entourée de mots variables.
        extra = list(rng.choice(sat, 2, replace=False)) + list(rng.choice(FILLER, 3, replace=False))
        rng.shuffle(extra)
        cut = int(rng.integers(0, len(extra) + 1))
        return " ".join(extra[:cut] + list(core) + extra[cut:])

    # Comptes.
    acc_rows = []
    for i in range(n_accounts):
        acc_rows.append({
            "account_id": f"a{i:03d}", "handle": f"createur{i}", "platform": "tiktok", "niche": "synthetique",
            "community": f"c{i % n_communities}",
            "followers": int(np.exp(rng.normal(np.log(30000), 1.1))) + 100,
        })
    accounts = pd.DataFrame(acc_rows)
    acc_param = {r["account_id"]: {"reach": np.exp(rng.normal(np.log(0.25), 0.5)),
                                   "like_rate": np.exp(rng.normal(np.log(0.05), 0.3)),
                                   "comm": r["community"], "followers": r["followers"]} for r in acc_rows}
    by_comm: dict[str, list[str]] = {}
    for a, p in acc_param.items():
        by_comm.setdefault(p["comm"], []).append(a)
    topic_comm = {t: f"c{t % n_communities}" for t in range(n_topics)}

    posts: list[dict] = []
    edges: list[dict] = []
    boost: dict[str, float] = {}

    def add_post(acc: str, t_pub: pd.Timestamp, topic: int, mult: float = 1.0) -> str:
        pid = f"p{len(posts):05d}"
        posts.append({"post_id": pid, "account_id": acc, "published_at": t_pub,
                      "format": rng.choice(["video", "carrousel"], p=[0.8, 0.2]), "text": text_for(topic)})
        truth.topic_of_post[pid] = topic
        boost[pid] = mult
        return pid

    # Posts « normaux » : chaque compte parle surtout des topics de sa communauté.
    for a, p in acc_param.items():
        home = [t for t in range(n_topics) if topic_comm[t] == p["comm"]]
        for _ in range(rng.integers(15, 36)):
            t_pub = start + pd.Timedelta(hours=float(rng.uniform(0, days * 24 - 2)))
            add_post(a, t_pub, int(rng.choice(home)))

    # Narratifs qui se propagent : 2 multi-communautés, 2 mono-communauté.
    prop_topics = rng.choice(n_topics, 4, replace=False)
    for j, t in enumerate(prop_topics):
        kind = "multi" if j < 2 else "mono"
        comm = topic_comm[int(t)]
        origin_acc = str(rng.choice(by_comm[comm]))
        t0 = start + pd.Timedelta(days=float(rng.uniform(12, days - 14)))
        origin = add_post(origin_acc, t0, int(t), mult=8.0)
        truth.propagating[int(t)] = kind
        truth.origin_post[int(t)] = origin
        truth.origin_account[int(t)] = origin_acc
        pool = [a for a in acc_param if a != origin_acc and (kind == "multi" or acc_param[a]["comm"] == comm)]
        adopters = rng.choice(pool, min(len(pool), 14 if kind == "multi" else 8), replace=False)
        cascade = [(origin, t0)]
        t_prev = t0
        for a in adopters:
            t_prev = t_prev + pd.Timedelta(hours=float(rng.exponential(10)) + 0.5)
            pid = add_post(str(a), t_prev, int(t), mult=2.0)
            if rng.random() < 0.75:  # reprise explicite (sinon reprise implicite : même message, sans lien)
                parent = origin if rng.random() < 0.45 else cascade[int(rng.integers(len(cascade)))][0]
                edges.append({"source_post": parent, "target_post": pid,
                              "type": str(rng.choice(["stitch", "duo", "citation"])), "created_at": t_prev})
            cascade.append((pid, t_prev))

    posts_df = pd.DataFrame(posts)

    # Métriques et snapshots.
    snaps, comments = [], []
    for r in posts_df.itertuples():
        p = acc_param[r.account_id]
        mult = boost[r.post_id]
        if mult == 1.0 and rng.random() < 0.05:
            mult = float(np.exp(rng.normal(2.3, 0.3)))
            truth.outliers.add(r.post_id)
        suspect = mult == 1.0 and r.post_id not in truth.outliers and rng.random() < 0.04
        if suspect:
            truth.suspects.add(r.post_id)
        v7 = p["followers"] * p["reach"] * np.exp(rng.normal(0, 0.5)) * mult + 50
        tau = float(np.exp(rng.normal(np.log(10), 0.5)))
        if rng.random() < 0.10:
            tau *= 8
            truth.long_tail.add(r.post_id)
        frac = lambda a: 1 - np.exp(-(a / tau) ** 0.7)
        like_rate = p["like_rate"] * np.exp(rng.normal(0, 0.2)) * (6 if suspect else 1)
        comm_rate = 0.04 * np.exp(rng.normal(0, 0.3)) * (4 if suspect else 1)
        share_rate = 0.003 * np.exp(rng.normal(0, 0.4)) * (3 if mult > 1.5 else 1)
        save_rate = 0.005 * np.exp(rng.normal(0, 0.4))

        age_now = (now_ts - r.published_at).total_seconds() / 3600
        tracked = r.published_at >= start + pd.Timedelta(days=10)
        ages = AGES * np.exp(rng.normal(0, 0.08, AGES.size)) if tracked else np.array([])
        ages = np.append(ages[ages < age_now], age_now)
        for a in ages:
            v = v7 * frac(a) / frac(168)
            likes = v * like_rate
            snaps.append({"post_id": r.post_id, "captured_at": r.published_at + pd.Timedelta(hours=float(a)),
                          "views": int(v), "likes": int(likes), "comments": int(likes * comm_rate),
                          "shares": int(v * share_rate), "saves": int(v * save_rate)})

        # Commentaires (échantillon ≤ 30).
        n_final = int(v7 * like_rate * comm_rate)
        ids = []
        for k in range(min(30, n_final)):
            if suspect and rng.random() < 0.7:
                author, text = f"bot{rng.integers(15)}", str(rng.choice(SPAM))
            else:
                lab = rng.choice(list(COMMENT_P), p=list(COMMENT_P.values()))
                author = f"user{rng.integers(5000)}"
                w = topics[truth.topic_of_post[r.post_id]][0][0]
                text = str(rng.choice(COMMENTS[lab])).format(w=w, j=rng.integers(5000), k=rng.integers(5000))
            cid = f"{r.post_id}_c{k}"
            parent = str(rng.choice(ids)) if ids and rng.random() < 0.15 else None
            comments.append({"comment_id": cid, "post_id": r.post_id, "author": author, "text": text,
                             "created_at": r.published_at + pd.Timedelta(hours=float(rng.exponential(10))),
                             "parent_id": parent})
            ids.append(cid)
            if rng.random() < 0.08:  # réponse du créateur
                comments.append({"comment_id": f"{cid}_r", "post_id": r.post_id,
                                 "author": f"createur{int(r.account_id[1:])}", "text": "merci beaucoup !",
                                 "created_at": r.published_at + pd.Timedelta(hours=float(rng.exponential(12))),
                                 "parent_id": cid})

    ds = Dataset(accounts, posts_df, pd.DataFrame(snaps), pd.DataFrame(comments), pd.DataFrame(edges))
    return ds, truth
