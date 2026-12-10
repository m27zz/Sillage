"""Interface d'une source de données (plateforme). Le collecteur ne connaît que ce contrat."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, Protocol


@dataclass(frozen=True)
class AccountRecord:
    account_id: str          # identifiant stable, préfixé par la plateforme (ex. "tiktok:107955")
    handle: str              # pseudo, sans @, en minuscules
    followers: int | None


@dataclass(frozen=True)
class PostRecord:
    post_id: str             # préfixé par la plateforme (ex. "tiktok:7715596235788307725")
    published_at: datetime   # UTC
    text: str
    url: str
    format: str
    views: int | None
    likes: int | None
    comments: int | None
    shares: int | None
    saves: int | None


@dataclass(frozen=True)
class CommentRecord:
    comment_id: str
    post_id: str
    author: str
    text: str
    created_at: datetime | None
    parent_id: str | None


class Source(Protocol):
    platform: str

    def account(self, handle: str) -> AccountRecord:
        """Profil d'un compte (identifiant stable et nombre d'abonnés)."""
        ...

    def recent_posts(self, handle: str, since: datetime) -> Iterator[PostRecord]:
        """Posts du compte, du plus récent au plus ancien, jusqu'à `since` (exclu), statistiques incluses."""
        ...

    def comments(self, post: PostRecord, limit: int) -> list[CommentRecord]:
        """Commentaires d'un post. Lever NotImplementedError si la source ne sait pas le faire."""
        ...
