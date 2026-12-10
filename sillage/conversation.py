"""Conversation : qualité de l'engagement dans les commentaires.

Le classifieur est interchangeable : n'importe quel callable list[str] -> list[label] (ex. un LLM).
Le classifieur heuristique par défaut sert de base de comparaison.
Les taux sont calculés sur l'échantillon de commentaires collectés puis rapportés au total
(metric `comments`), ce qui reste juste si on ne scrape qu'une partie des commentaires.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config
from .stats import smoothed_rate

LABELS = ("question", "accord", "desaccord", "ajout", "tag", "bruit", "suspect")
SUBSTANTIVE = ("question", "desaccord", "ajout")

MENTION = re.compile(r"@[\w.]+")
WORD = re.compile(r"[a-zà-ÿ0-9']+")
DISAGREE = ("faux", "pas d'accord", "n'importe quoi", "pas vrai", "mensonge", "arnaque", "fake", "wrong",
            "disagree", "bullshit", "tu te trompes", "c'est nul")
SPAM = ("check my profile", "follow back", "lien en bio", "link in bio", "dm pour", "dm me", "promo code",
        "gagne des followers", "free followers", "visit my", "abonne toi a moi")

Classifier = Callable[[list[str]], list[str]]


def heuristic_classifier(texts: list[str]) -> list[str]:
    labels = []
    for t in texts:
        s = t.strip().lower()
        words = WORD.findall(MENTION.sub(" ", s))
        if any(sp in s for sp in SPAM):
            labels.append("suspect")
        elif MENTION.search(s):
            labels.append("tag")
        elif len(words) < 2:
            labels.append("bruit")
        elif "?" in s:
            labels.append("question")
        elif any(d in s for d in DISAGREE):
            labels.append("desaccord")
        elif len(words) >= 15:
            labels.append("ajout")
        else:
            labels.append("accord")
    return labels


def _normalize(t: str) -> str:
    return " ".join(WORD.findall(t.lower()))


def label_comments(comments: pd.DataFrame, posts: pd.DataFrame, accounts: pd.DataFrame,
                   classifier: Classifier) -> pd.DataFrame:
    """Ajoute `label` et `est_createur`. La mention du créateur est retirée avant classification
    (taguer le créateur n'est pas un partage)."""
    if comments.empty:
        return comments.assign(label=pd.Series(dtype=str), est_createur=pd.Series(dtype=bool))
    handle = posts.set_index("post_id")["account_id"].map(accounts.set_index("account_id")["handle"])
    h = comments["post_id"].map(handle).fillna("")
    texts = [re.sub(rf"@{re.escape(x)}\b", " ", t, flags=re.I) if x else t for t, x in zip(comments["text"], h)]
    labels = list(classifier(texts))
    if len(labels) != len(texts):
        raise ValueError("le classifieur doit renvoyer une étiquette par commentaire")
    out = comments.assign(label=labels, est_createur=comments["author"].eq(h) & h.ne(""))

    # Même auteur, même texte, sur ≥3 posts différents → comportement de bot.
    norm = out["text"].map(_normalize)
    n_posts = out.assign(n=norm).groupby(["author", "n"])["post_id"].transform("nunique")
    out.loc[(n_posts >= 3) & norm.str.len().gt(0), "label"] = "suspect"
    return out


def conversation(labeled: pd.DataFrame, posts: pd.DataFrame, latest: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    idx = pd.Index(posts["post_id"], name="post_id")
    cols = ["commentaires_collectes", "ratio_auteurs_uniques", "profondeur_fils", "taux_conversation",
            "score_conversation", *[f"part_{l}" for l in LABELS], "part_substantiel"]
    if labeled.empty:
        return pd.DataFrame(np.nan, index=idx, columns=cols)

    c = labeled[~labeled["est_createur"]]
    g = c.groupby("post_id")
    out = pd.DataFrame(index=idx)
    out["commentaires_collectes"] = g.size().reindex(idx).fillna(0).astype(int)
    out["ratio_auteurs_uniques"] = g["author"].nunique() / g.size()
    shares = pd.crosstab(c["post_id"], c["label"], normalize="index")
    for l in LABELS:
        out[f"part_{l}"] = shares[l] if l in shares.columns else 0.0
    present = out["commentaires_collectes"] > 0
    out.loc[~present, [f"part_{l}" for l in LABELS]] = np.nan
    out["part_substantiel"] = out[[f"part_{l}" for l in SUBSTANTIVE]].sum(axis=1, min_count=1)

    # Profondeur : part des commentaires de premier niveau qui reçoivent au moins une réponse.
    replied = set(labeled["parent_id"].dropna().astype(str))
    top = c[c["parent_id"].isna()]
    out["profondeur_fils"] = top.assign(r=top["comment_id"].isin(replied)).groupby("post_id")["r"].mean()

    # Taux de conversation = commentateurs uniques estimés / vues (lissé).
    lat = latest.reindex(idx)
    est_unique = lat["comments"] * out["ratio_auteurs_uniques"]
    ok = est_unique.notna() & lat["views"].gt(0)
    prior = est_unique[ok].sum() / lat["views"][ok].sum() if ok.any() else 0.0
    out["taux_conversation"] = smoothed_rate(est_unique, lat["views"], prior, cfg.rate_prior_weight)
    out["score_conversation"] = out["part_substantiel"] * out["taux_conversation"] * 1000
    return out
