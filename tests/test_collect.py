"""Collecte : fausse source + horloge simulée (aucun accès réseau)."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from sillage import Engine
from sillage.collect import AccountRecord, AccountSpec, CollectConfig, Collector, PostRecord, Store, load_accounts
from sillage.collect.tiktok import entry_to_post, parse_profile, until_horizon

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class FakeSource:
    """Comptes simulés : un post toutes les `every_h` heures, vues = 1000·(1 − e^(−âge/10h))."""
    platform = "fake"

    def __init__(self, clock, handles, every_h=30.0, start=T0 - timedelta(days=90), broken=()):
        self.clock, self.handles, self.every_h, self.start, self.broken = clock, handles, every_h, start, set(broken)
        self.calls = 0

    def account(self, handle):
        if handle in self.broken:
            raise RuntimeError("compte bloqué")
        return AccountRecord(f"fake:{handle}", handle, 1000 + len(handle))

    def _post(self, handle, k):
        pub = self.start + timedelta(hours=k * self.every_h + len(handle))
        age = (self.clock() - pub).total_seconds() / 3600
        v = int(1000 * (1 - 2.718 ** (-age / 10)))
        return PostRecord(f"fake:{handle}:{k}", pub, f"post {k} de {handle}", "", "video", v, v // 10, v // 100,
                          v // 200, v // 300)

    def recent_posts(self, handle, since):
        self.calls += 1
        k = 0
        while self.start + timedelta(hours=(k + 1) * self.every_h + len(handle)) <= self.clock():
            k += 1
        for i in range(k, -1, -1):
            post = self._post(handle, i)
            if post.published_at < since:
                return
            yield post

    def comments(self, post, limit):
        raise NotImplementedError


@pytest.fixture
def setup(tmp_path):
    clock = Clock(T0)
    source = FakeSource(clock, ["alice", "bob"])
    store = Store(tmp_path / "s.db")
    collector = Collector(source, store, CollectConfig(pause_s=0), clock=clock, sleep=lambda s: None)
    accounts = [AccountSpec("alice", "c1", "test"), AccountSpec("bob", "c2", "test")]
    return clock, source, store, collector, accounts


def run_ticks(clock, collector, accounts, hours, step_min=10):
    for _ in range(int(hours * 60 / step_min)):
        collector.tick(accounts)
        clock.t += timedelta(minutes=step_min)


def snapshot_ages(store, post_id):
    pub = datetime.fromisoformat(store.db.execute("SELECT published_at FROM posts WHERE post_id=?",
                                                  (post_id,)).fetchone()[0])
    rows = store.db.execute("SELECT captured_at FROM snapshots WHERE post_id=? ORDER BY captured_at", (post_id,))
    return [(datetime.fromisoformat(r[0]) - pub).total_seconds() / 3600 for r in rows]


def test_snapshot_due_rule(setup):
    collector = setup[3]
    assert collector.snapshot_due(0.4, None)
    assert not collector.snapshot_due(0.9, 0.4)
    assert collector.snapshot_due(1.05, 0.9)
    assert collector.snapshot_due(30, 7)        # 24h franchi
    assert not collector.snapshot_due(400, 340)  # au-delà de l'horizon


def test_backfill_then_snapshots_at_target_ages(setup):
    clock, source, store, collector, accounts = setup
    run_ticks(clock, collector, accounts, hours=16 * 24)

    # Posts antérieurs au 1er passage et hors horizon : un seul relevé (collecte après coup).
    old = "fake:alice:40"  # publié ~40 jours avant le 1er passage : dans l'historique, hors horizon
    assert len(snapshot_ages(store, old)) == 1

    # Post né pendant la collecte : un relevé juste après chaque âge cible, jamais au-delà de l'horizon.
    pub_k = int((T0 + timedelta(days=1) - source.start).total_seconds() / 3600 / source.every_h) + 1
    ages = snapshot_ages(store, f"fake:alice:{pub_k}")
    targets = CollectConfig().snapshot_ages_h
    assert ages[0] < 1.0 + 1.0                      # découvert en moins d'une heure de sondage
    for t in targets:
        after = [a for a in ages if a >= t]
        assert after and after[0] - t <= 1.0 + 10 / 60, (t, ages)  # au plus un intervalle de sondage de retard
    assert max(ages) <= CollectConfig().horizon_h + 1
    assert len(ages) <= len(targets) + 1


def test_polling_is_throttled(setup):
    clock, source, store, collector, accounts = setup
    run_ticks(clock, collector, accounts, hours=24, step_min=5)
    # 288 passages × 2 comptes ; on interroge au plus toutes les 15 min (post frais) : ≤ 2·(24·4 + 1).
    assert source.calls <= 2 * (24 * 4 + 1)


def test_broken_account_does_not_block_others(tmp_path):
    clock = Clock(T0)
    source = FakeSource(clock, ["alice", "bob"], broken={"bob"})
    collector = Collector(source, Store(tmp_path / "s.db"), CollectConfig(pause_s=0), clock=clock, sleep=lambda s: None)
    report = collector.tick([AccountSpec("bob"), AccountSpec("alice")])
    assert report.polled == ["alice"] and "bob" in report.errors and report.snapshots > 0


def test_export_feeds_the_engine(setup):
    clock, source, store, collector, accounts = setup
    run_ticks(clock, collector, accounts, hours=10 * 24, step_min=20)
    ds = store.to_dataset()
    assert set(ds.accounts["community"]) == {"c1", "c2"}
    res = Engine().run(ds)
    assert len(res.posts) == store.counts()["posts"]
    assert res.posts["z"].notna().sum() > 10


def test_load_accounts(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("handle,community,niche\n@Alice,c1,food\nbob,,\n")
    assert load_accounts(f) == [AccountSpec("alice", "c1", "food"), AccountSpec("bob")]
    f.write_text("# commentaire\n@carol\n\ndave\n")
    assert [a.handle for a in load_accounts(f)] == ["carol", "dave"]


# --------------------------------------------------------------- TikTok (hors réseau)
def test_parse_profile():
    data = {"__DEFAULT_SCOPE__": {"webapp.user-detail": {"userInfo": {
        "user": {"id": "107955", "uniqueId": "TikTok"},
        "stats": {"followerCount": 97700000}, "statsV2": {"followerCount": "97669553"}}}}}
    html = f'<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__" type="application/json">{json.dumps(data)}</script>'
    assert parse_profile(html, "tiktok") == AccountRecord("tiktok:107955", "tiktok", 97669553)
    with pytest.raises(ValueError):
        parse_profile("<html></html>", "tiktok")


def test_entry_to_post():
    e = {"id": "77", "timestamp": 1796427247, "description": "salut", "url": "u", "view_count": 745100,
         "like_count": 22700, "comment_count": 3012, "repost_count": 1876, "save_count": 2051}
    p = entry_to_post(e)
    assert p.post_id == "tiktok:77" and p.shares == 1876 and p.saves == 2051
    assert p.published_at == datetime.fromtimestamp(1796427247, tz=timezone.utc)
    assert entry_to_post({"id": "78"}) is None


def test_until_horizon_skips_old_pinned_videos():
    since = T0
    mk = lambda h: PostRecord(f"p{h}", T0 + timedelta(hours=h), "", "", "video", 1, 1, 1, 1, 1)
    pinned_old = [mk(-500), mk(-400)]
    recent = [mk(5), mk(3), mk(1)]
    older = [mk(-1), mk(-2), mk(-3), mk(-4), mk(-5)]
    got = [p.post_id for p in until_horizon(iter(pinned_old + recent + older), since)]
    assert got == ["p5", "p3", "p1"]
