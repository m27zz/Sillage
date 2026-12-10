"""Format des données d'entrée. C'est le contrat entre la brique de collecte (scraping, API, OAuth) et le moteur.

Tables (CSV dans un dossier, ou DataFrames) :
  accounts.csv   account_id, followers, [platform, handle, community, niche]
  posts.csv      post_id, account_id, published_at, [format, text]
  snapshots.csv  post_id, captured_at, [views, likes, comments, shares, saves]
  comments.csv   comment_id, post_id, author, text, [created_at, parent_id]      (optionnel)
  edges.csv      source_post, target_post, [type, created_at]                    (optionnel)

edges : target_post reprend source_post (stitch, duo, citation, repost...).
Les dates sont converties en UTC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import METRICS

REQUIRED = {
    "accounts": ["account_id", "followers"],
    "posts": ["post_id", "account_id", "published_at"],
    "snapshots": ["post_id", "captured_at"],
    "comments": ["comment_id", "post_id", "author", "text"],
    "edges": ["source_post", "target_post"],
}
OPTIONAL = {
    "accounts": {"platform": "inconnue", "handle": "", "community": None, "niche": "toutes"},
    "posts": {"format": "defaut", "text": ""},
    "comments": {"created_at": None, "parent_id": None},
    "edges": {"type": "reprise", "created_at": None},
}


def _empty(table: str) -> pd.DataFrame:
    cols = REQUIRED[table] + list(OPTIONAL.get(table, {}))
    return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _handle(s: pd.Series) -> pd.Series:
    """Pseudo normalisé : sans @, en minuscules."""
    return s.fillna("").astype(str).str.lstrip("@").str.lower()


def _check(df: pd.DataFrame, table: str) -> pd.DataFrame:
    missing = [c for c in REQUIRED[table] if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: colonnes manquantes {missing}")
    df = df.copy()
    for col, default in OPTIONAL.get(table, {}).items():
        if col not in df.columns:
            df[col] = default
    return df


@dataclass
class Dataset:
    accounts: pd.DataFrame
    posts: pd.DataFrame
    snapshots: pd.DataFrame
    comments: pd.DataFrame | None = None
    edges: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_dir(cls, path: str | Path) -> "Dataset":
        path = Path(path)

        def read(name: str, required: bool) -> pd.DataFrame | None:
            f = path / f"{name}.csv"
            if not f.exists():
                if required:
                    raise FileNotFoundError(f)
                return None
            return pd.read_csv(f, dtype={"post_id": str, "account_id": str, "source_post": str,
                                         "target_post": str, "comment_id": str, "parent_id": str})

        return cls(read("accounts", True), read("posts", True), read("snapshots", True),
                   read("comments", False), read("edges", False))

    def to_dir(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name in ("accounts", "posts", "snapshots", "comments", "edges"):
            df = getattr(self, name)
            if df is not None:
                df.to_csv(path / f"{name}.csv", index=False)

    # ----------------------------------------------------------- validation
    def validated(self) -> "Dataset":
        warn: list[str] = []

        acc = _check(self.accounts, "accounts")
        acc["account_id"] = acc["account_id"].astype(str)
        acc["followers"] = pd.to_numeric(acc["followers"], errors="coerce")
        acc["handle"] = _handle(acc["handle"])
        if acc["account_id"].duplicated().any():
            raise ValueError("accounts: account_id dupliqués")

        posts = _check(self.posts, "posts")
        posts["post_id"] = posts["post_id"].astype(str)
        posts["account_id"] = posts["account_id"].astype(str)
        posts["published_at"] = _utc(posts["published_at"])
        posts["format"] = posts["format"].fillna("defaut").astype(str)
        posts["text"] = posts["text"].fillna("").astype(str)
        if posts["post_id"].duplicated().any():
            raise ValueError("posts: post_id dupliqués")
        unknown = ~posts["account_id"].isin(acc["account_id"])
        if unknown.any():
            raise ValueError(f"posts: {int(unknown.sum())} posts avec un account_id inconnu")
        if posts["published_at"].isna().any():
            raise ValueError("posts: published_at invalide")

        snaps = _check(self.snapshots, "snapshots")
        snaps["post_id"] = snaps["post_id"].astype(str)
        snaps["captured_at"] = _utc(snaps["captured_at"])
        for m in METRICS:
            snaps[m] = pd.to_numeric(snaps[m], errors="coerce") if m in snaps.columns else np.nan
        bad = ~snaps["post_id"].isin(posts["post_id"]) | snaps["captured_at"].isna()
        if bad.any():
            warn.append(f"snapshots: {int(bad.sum())} lignes ignorées (post inconnu ou date invalide)")
            snaps = snaps[~bad]

        com = _empty("comments") if self.comments is None else _check(self.comments, "comments")
        com["post_id"] = com["post_id"].astype(str)
        com["comment_id"] = com["comment_id"].astype(str)
        com["author"] = _handle(com["author"])
        com["text"] = com["text"].fillna("").astype(str)
        com["created_at"] = _utc(com["created_at"])
        com["parent_id"] = com["parent_id"].where(com["parent_id"].notna(), None)
        bad = ~com["post_id"].isin(posts["post_id"])
        if bad.any():
            warn.append(f"comments: {int(bad.sum())} lignes ignorées (post inconnu)")
            com = com[~bad]

        edges = _empty("edges") if self.edges is None else _check(self.edges, "edges")
        edges["source_post"] = edges["source_post"].astype(str)
        edges["target_post"] = edges["target_post"].astype(str)
        edges["created_at"] = _utc(edges["created_at"])
        edges["type"] = edges["type"].fillna("reprise").astype(str)
        bad = (~edges["source_post"].isin(posts["post_id"]) | ~edges["target_post"].isin(posts["post_id"])
               | (edges["source_post"] == edges["target_post"]))
        if bad.any():
            warn.append(f"edges: {int(bad.sum())} arêtes ignorées (post inconnu ou boucle)")
            edges = edges[~bad]

        return Dataset(acc.reset_index(drop=True), posts.reset_index(drop=True), snaps.reset_index(drop=True),
                       com.reset_index(drop=True), edges.reset_index(drop=True), self.warnings + warn)
