"""Logique de collecte : quand interroger un compte, quand enregistrer un relevé.

Prévu pour être lancé régulièrement (cron toutes les 5 à 15 min) : `python -m sillage collect tick`.
Chaque passage n'interroge que les comptes dont c'est le tour :
  - toutes les `poll_fresh_min` minutes si le compte a un post de moins de `fresh_age_h` heures
    (pour capter les relevés 1h / 3h / 6h) ;
  - toutes les `poll_idle_min` minutes sinon (découverte des nouveaux posts).
Un relevé est enregistré quand le post vient de franchir un des âges cibles (1h, 3h, 6h, 24h, 72h, 7j, 14j)
depuis son dernier relevé, ou s'il n'a jamais été relevé.
"""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .base import Source
from .store import Store, parse_iso

log = logging.getLogger("sillage.collect")

SNAPSHOT_AGES_H = (1, 3, 6, 24, 72, 168, 336)


@dataclass
class CollectConfig:
    snapshot_ages_h: tuple[float, ...] = SNAPSHOT_AGES_H
    horizon_h: float = 360.0        # au-delà, un post n'est plus relevé
    backfill_days: int = 60         # 1er passage sur un compte : historique récupéré (1 relevé par post)
    fresh_age_h: float = 7.0
    poll_fresh_min: float = 15.0
    poll_idle_min: float = 60.0
    followers_every_h: float = 24.0
    pause_s: float = 3.0            # pause entre deux comptes
    comments_after_h: float = 24.0  # commentaires collectés une fois, quand le post a passé cet âge
    comments_limit: int = 30


@dataclass
class AccountSpec:
    handle: str
    community: str | None = None
    niche: str | None = None


@dataclass
class TickReport:
    polled: list[str] = field(default_factory=list)
    skipped: int = 0
    posts_seen: int = 0
    new_posts: int = 0
    snapshots: int = 0
    comments: int = 0
    errors: dict[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        s = (f"{len(self.polled)} comptes interrogés ({self.skipped} pas encore à leur tour), "
             f"{self.posts_seen} posts vus dont {self.new_posts} nouveaux, {self.snapshots} relevés, "
             f"{self.comments} commentaires")
        if self.errors:
            s += f", {len(self.errors)} erreurs : " + "; ".join(f"@{h} : {e}" for h, e in self.errors.items())
        return s


def load_accounts(path: str | Path) -> list[AccountSpec]:
    """CSV avec en-tête `handle[,community,niche]`, ou un pseudo par ligne."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if lines and "handle" in lines[0].lower().split(","):
        rows = csv.DictReader(lines)
        return [AccountSpec(r["handle"].strip().lstrip("@").lower(), (r.get("community") or "").strip() or None,
                            (r.get("niche") or "").strip() or None) for r in rows]
    return [AccountSpec(l.strip().lstrip("@").lower()) for l in lines]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Collector:
    def __init__(self, source: Source, store: Store, config: CollectConfig | None = None,
                 clock: Callable[[], datetime] = utcnow, sleep: Callable[[float], None] = time.sleep):
        self.source, self.store, self.cfg = source, store, config or CollectConfig()
        self.clock, self.sleep = clock, sleep
        self._comments_supported = True

    # ------------------------------------------------------------- décisions
    def snapshot_due(self, age_h: float, last_age_h: float | None) -> bool:
        if last_age_h is None:
            return True
        if age_h > self.cfg.horizon_h:
            return False
        return any(last_age_h < t <= age_h for t in self.cfg.snapshot_ages_h)

    def poll_interval(self, account_id: str, now: datetime) -> timedelta:
        newest = self.store.newest_post_at(account_id)
        fresh = newest is not None and now - newest < timedelta(hours=self.cfg.fresh_age_h)
        return timedelta(minutes=self.cfg.poll_fresh_min if fresh else self.cfg.poll_idle_min)

    # ---------------------------------------------------------------- passage
    def tick(self, accounts: list[AccountSpec]) -> TickReport:
        report = TickReport()
        platform = self.source.platform
        for i, spec in enumerate(accounts):
            now = self.clock()
            try:
                row = self.store.account_by_handle(platform, spec.handle)
                stale = row is None or row["followers_at"] is None or \
                    now - parse_iso(row["followers_at"]) > timedelta(hours=self.cfg.followers_every_h)
                if stale:
                    self.store.upsert_account(platform, self.source.account(spec.handle), spec.community,
                                              spec.niche, now)
                    row = self.store.account_by_handle(platform, spec.handle)
                    if row is None:
                        raise RuntimeError("le profil renvoyé ne correspond pas au pseudo demandé")
                listed_at = parse_iso(row["listed_at"])
                if listed_at is not None and now - listed_at < self.poll_interval(row["account_id"], now):
                    report.skipped += 1
                    continue
                self._poll(row["account_id"], spec.handle, listed_at is None, now, report)
                self.store.mark_listed(row["account_id"], now)
                report.polled.append(spec.handle)
            except Exception as exc:  # un compte en erreur ne bloque pas les autres
                log.warning("@%s : %s", spec.handle, exc)
                report.errors[spec.handle] = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
                if (row := self.store.account_by_handle(platform, spec.handle)) is not None:
                    self.store.mark_listed(row["account_id"], now, error=str(exc))
            if i < len(accounts) - 1:
                self.sleep(self.cfg.pause_s)
        return report

    def _poll(self, account_id: str, handle: str, first_visit: bool, now: datetime, report: TickReport) -> None:
        since = now - (timedelta(days=self.cfg.backfill_days) if first_visit else timedelta(hours=self.cfg.horizon_h))
        for post in self.source.recent_posts(handle, since):
            report.posts_seen += 1
            age_h = (now - post.published_at).total_seconds() / 3600
            last = self.store.last_snapshot_at(post.post_id)
            report.new_posts += last is None
            due = self.snapshot_due(age_h, None if last is None else (last - post.published_at).total_seconds() / 3600)
            self.store.save_post(account_id, post, now, with_snapshot=due)
            report.snapshots += due
            if due and age_h >= self.cfg.comments_after_h and self._comments_supported \
                    and not self.store.has_comments(post.post_id):
                try:
                    comments = self.source.comments(post, self.cfg.comments_limit)
                except NotImplementedError:
                    self._comments_supported = False
                    continue
                self.store.save_comments(comments)
                report.comments += len(comments)
