"""Source TikTok, via yt-dlp (dépendance optionnelle : pip install -e ".[tiktok]").

- Liste des vidéos d'un compte : statistiques incluses (vues, likes, commentaires, partages,
  enregistrements), donc une seule requête relève toutes les vidéos récentes d'un compte.
  TikTok arrondit les grands compteurs affichés (ex. 745 100 vues) : précision ≈ 0,1 %.
- Profil : nombre d'abonnés exact, lu dans les données de la page publique.
- Commentaires : pas encore pris en charge (yt-dlp ne les extrait pas pour TikTok).
- `cookies` : fichier cookies.txt (format Netscape) d'un compte connecté, facultatif.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Iterator

from .base import AccountRecord, CommentRecord, PostRecord

PROFILE_URL = "https://www.tiktok.com/@{}"
MAX_PINNED = 3  # vidéos épinglées en tête de liste, possiblement anciennes
UNIVERSAL_DATA = re.compile(r'<script[^>]+id="__UNIVERSAL_DATA_FOR_REHYDRATION__"[^>]*>(.*?)</script>', re.S)

log = logging.getLogger("sillage.collect.tiktok")


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def parse_profile(html: str, handle: str) -> AccountRecord:
    m = UNIVERSAL_DATA.search(html)
    if not m:
        raise ValueError("données du profil introuvables (page bloquée ou format changé)")
    detail = json.loads(m.group(1)).get("__DEFAULT_SCOPE__", {}).get("webapp.user-detail", {})
    info = detail.get("userInfo") or {}
    user = info.get("user") or {}
    if not user.get("id"):
        raise ValueError(f"profil introuvable ou privé (statusCode={detail.get('statusCode')})")
    followers = _int((info.get("statsV2") or {}).get("followerCount"))
    if followers is None:
        followers = _int((info.get("stats") or {}).get("followerCount"))
    return AccountRecord(account_id=f"tiktok:{user['id']}", handle=(user.get("uniqueId") or handle).lower(),
                         followers=followers)


def entry_to_post(e: dict) -> PostRecord | None:
    """Entrée « plate » de la liste yt-dlp -> PostRecord (None si l'entrée est inexploitable)."""
    if not e.get("id") or e.get("timestamp") is None:
        return None
    return PostRecord(
        post_id=f"tiktok:{e['id']}",
        published_at=datetime.fromtimestamp(int(e["timestamp"]), tz=timezone.utc),
        text=e.get("description") or "",
        url=e.get("url") or e.get("webpage_url") or "",
        format="video",  # la liste ne distingue pas vidéo / diaporama de façon fiable
        views=_int(e.get("view_count")), likes=_int(e.get("like_count")), comments=_int(e.get("comment_count")),
        shares=_int(e.get("repost_count")), saves=_int(e.get("save_count")),
    )


def until_horizon(posts: Iterator[PostRecord | None], since: datetime) -> Iterator[PostRecord]:
    """Posts publiés après `since`. La liste est antéchronologique sauf les épinglées en tête :
    on ne s'arrête qu'après MAX_PINNED + 1 posts trop anciens d'affilée."""
    old_streak = 0
    for post in posts:
        if post is None:
            continue
        if post.published_at < since:
            old_streak += 1
            if old_streak > MAX_PINNED:
                return
            continue
        old_streak = 0
        yield post


class _Logger:
    def debug(self, msg): log.debug(msg)
    def info(self, msg): log.debug(msg)
    def warning(self, msg): log.debug(msg)
    def error(self, msg): log.error(msg)


class TikTokSource:
    platform = "tiktok"

    def __init__(self, cookies: str | None = None, pause_between_requests_s: float = 1.0):
        try:
            import yt_dlp
        except ImportError as exc:
            raise ImportError('yt-dlp manquant : pip install -e ".[tiktok]"') from exc
        opts = {"quiet": True, "extract_flat": True, "skip_download": True, "logger": _Logger(),
                "sleep_interval_requests": pause_between_requests_s}
        if cookies:
            opts["cookiefile"] = cookies
        self._ydl = yt_dlp.YoutubeDL(opts)

    def account(self, handle: str) -> AccountRecord:
        from yt_dlp.networking import Request
        html = self._ydl.urlopen(Request(PROFILE_URL.format(handle))).read().decode("utf-8", "replace")
        rec = parse_profile(html, handle)
        if rec.handle != handle:
            raise ValueError(f"le profil renvoyé est @{rec.handle}, pas @{handle}")
        return rec

    def recent_posts(self, handle: str, since: datetime) -> Iterator[PostRecord]:
        info = self._ydl.extract_info(PROFILE_URL.format(handle), download=False, process=False)
        yield from until_horizon(map(entry_to_post, info.get("entries") or []), since)

    def comments(self, post: PostRecord, limit: int) -> list[CommentRecord]:
        raise NotImplementedError("commentaires TikTok pas encore pris en charge")
