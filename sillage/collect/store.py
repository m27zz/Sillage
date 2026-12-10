"""Stockage SQLite des relevés. Les dates sont stockées en ISO 8601 UTC.

Les relevés s'accumulent (un snapshot n'est jamais écrasé) ; `to_dataset()` produit directement
l'entrée du moteur.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..schema import Dataset
from .base import AccountRecord, CommentRecord, PostRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY, platform TEXT NOT NULL, handle TEXT NOT NULL, followers INTEGER,
    community TEXT, niche TEXT, followers_at TEXT, listed_at TEXT, last_error TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS accounts_handle ON accounts(platform, handle);
CREATE TABLE IF NOT EXISTS follower_history (account_id TEXT, captured_at TEXT, followers INTEGER);
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, published_at TEXT NOT NULL, format TEXT,
    text TEXT, url TEXT, first_seen_at TEXT);
CREATE INDEX IF NOT EXISTS posts_account ON posts(account_id, published_at);
CREATE TABLE IF NOT EXISTS snapshots (
    post_id TEXT NOT NULL, captured_at TEXT NOT NULL, views INTEGER, likes INTEGER, comments INTEGER,
    shares INTEGER, saves INTEGER, PRIMARY KEY (post_id, captured_at));
CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY, post_id TEXT NOT NULL, author TEXT, text TEXT, created_at TEXT, parent_id TEXT);
CREATE TABLE IF NOT EXISTS labels (
    post_id TEXT NOT NULL, question TEXT NOT NULL, value TEXT NOT NULL, labeled_at TEXT,
    PRIMARY KEY (post_id, question));
CREATE TABLE IF NOT EXISTS edges (
    source_post TEXT NOT NULL, target_post TEXT NOT NULL, type TEXT, created_at TEXT,
    PRIMARY KEY (source_post, target_post));
"""


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ---------------------------------------------------------------- comptes
    def account_by_handle(self, platform: str, handle: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM accounts WHERE platform=? AND handle=?", (platform, handle)).fetchone()

    def upsert_account(self, platform: str, rec: AccountRecord, community: str | None, niche: str | None,
                       now: datetime) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO accounts (account_id, platform, handle, followers, community, niche, followers_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(account_id) DO UPDATE SET handle=excluded.handle,
                     followers=COALESCE(excluded.followers, accounts.followers),
                     community=excluded.community, niche=excluded.niche, followers_at=excluded.followers_at""",
                (rec.account_id, platform, rec.handle, rec.followers, community, niche, iso(now)))
            if rec.followers is not None:
                self.db.execute("INSERT INTO follower_history VALUES (?, ?, ?)",
                                (rec.account_id, iso(now), rec.followers))

    def mark_listed(self, account_id: str, now: datetime, error: str | None = None) -> None:
        with self.db:
            if error is None:
                self.db.execute("UPDATE accounts SET listed_at=?, last_error=NULL WHERE account_id=?",
                                (iso(now), account_id))
            else:
                self.db.execute("UPDATE accounts SET last_error=? WHERE account_id=?", (error[:500], account_id))

    # ------------------------------------------------------------------ posts
    def last_snapshot_at(self, post_id: str) -> datetime | None:
        row = self.db.execute("SELECT MAX(captured_at) FROM snapshots WHERE post_id=?", (post_id,)).fetchone()
        return parse_iso(row[0])

    def newest_post_at(self, account_id: str) -> datetime | None:
        row = self.db.execute("SELECT MAX(published_at) FROM posts WHERE account_id=?", (account_id,)).fetchone()
        return parse_iso(row[0])

    def save_post(self, account_id: str, post: PostRecord, now: datetime, with_snapshot: bool) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO posts (post_id, account_id, published_at, format, text, url, first_seen_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(post_id) DO UPDATE SET text=excluded.text""",
                (post.post_id, account_id, iso(post.published_at), post.format, post.text, post.url, iso(now)))
            if with_snapshot:
                self.db.execute("INSERT OR IGNORE INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (post.post_id, iso(now), post.views, post.likes, post.comments, post.shares,
                                 post.saves))

    def has_comments(self, post_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM comments WHERE post_id=? LIMIT 1", (post_id,)).fetchone() is not None

    def save_comments(self, comments: list[CommentRecord]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO comments VALUES (?, ?, ?, ?, ?, ?)",
                [(c.comment_id, c.post_id, c.author, c.text, iso(c.created_at), c.parent_id) for c in comments])

    # ------------------------------------------------------------ étiquettes
    def set_label(self, post_id: str, question: str, value: str, now: datetime) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?)", (post_id, question, value, iso(now)))

    def labels(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM labels", self.db)

    # ----------------------------------------------------------------- export
    def counts(self) -> dict[str, int]:
        return {t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("accounts", "posts", "snapshots", "comments", "edges")}

    def to_dataset(self) -> Dataset:
        q = lambda sql: pd.read_sql_query(sql, self.db)
        return Dataset(
            accounts=q("SELECT account_id, platform, handle, followers, community, niche FROM accounts"),
            posts=q("SELECT post_id, account_id, published_at, format, text, url FROM posts"),
            snapshots=q("SELECT * FROM snapshots"),
            comments=q("SELECT * FROM comments"),
            edges=q("SELECT * FROM edges"),
        )
