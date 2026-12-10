"""Validation de bout en bout contre la vérité terrain du corpus synthétique."""

import numpy as np
import pandas as pd
import pytest

from sillage import Config, Dataset, Engine
from sillage.synthetic import generate


@pytest.fixture(scope="module")
def run():
    ds, truth = generate(seed=7)
    return ds, truth, Engine().run(ds)


def test_outliers_have_high_z(run):
    _, truth, res = run
    z = res.posts["z"]
    out_z = z.reindex(list(truth.outliers)).dropna()
    normal = z.drop(list(truth.outliers), errors="ignore").dropna()
    assert len(out_z) > 10
    assert out_z.median() > 3
    assert normal.median() == pytest.approx(0, abs=0.5)


def test_z_is_not_explosive_on_small_references(run):
    assert run[2].posts["z"].abs().max() < 15


def test_cascade_origins_detected(run):
    _, truth, res = run
    for topic, pid in truth.origin_post.items():
        row = res.posts.loc[pid]
        assert row["classe_diffusion"] in ("cascade", "cascade_multi")
        assert res.profile.loc[pid, "viralite"] > 80
        assert res.profile.loc[pid, "impact"] > 95
        if truth.propagating[topic] == "multi":
            assert row["classe_diffusion"] == "cascade_multi"


def test_narratives_recover_topics(run):
    ds, truth, res = run
    pn = res.post_narratives.drop_duplicates("post_id").assign(topic=lambda d: d["post_id"].map(truth.topic_of_post))
    purity = pn.groupby("narratif_id")["topic"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(pn)
    assert purity > 0.95
    assert res.narratives["narratif_id"].nunique() <= 2 * len(set(truth.topic_of_post.values()))


def test_suspect_engagement_flagged(run):
    _, truth, res = run
    flagged = set(res.profile.index[res.profile["suspect"]])
    recall = len(flagged & truth.suspects) / len(truth.suspects)
    false_pos = len(flagged - truth.suspects) / (len(res.profile) - len(truth.suspects))
    assert recall > 0.8 and false_pos < 0.02


def test_long_tail_posts_have_longer_tail(run):
    _, truth, res = run
    traine = res.posts["traine"]
    assert traine.reindex(list(truth.long_tail)).median() > traine.drop(list(truth.long_tail)).median()


def test_early_prediction_beats_nothing(run):
    _, truth, res = run
    resid = res.posts["residu"].drop(list(truth.outliers | truth.long_tail), errors="ignore").dropna()
    assert len(resid) > 100
    assert resid.abs().median() < 0.5  # erreur médiane < ×1,65


def test_initiators_rank_high(run):
    _, truth, res = run
    pct = res.accounts["score_influence"].rank(pct=True)
    assert pct.reindex(list(truth.origin_account.values())).mean() > 0.7


def test_profile_axes_are_percentiles(run):
    prof = run[2].profile
    for axis in ("performance", "velocite", "viralite", "conversation", "impact"):
        vals = prof[axis].dropna()
        assert len(vals) > 0 and vals.between(0, 100).all()


def test_roundtrip_csv(tmp_path):
    ds, _ = generate(seed=3, n_accounts=8, n_topics=4)
    ds.to_dir(tmp_path)
    res = Engine().run(Dataset.from_dir(tmp_path))
    assert len(res.posts) == len(ds.posts)
    res.save(tmp_path / "out")
    assert (tmp_path / "out" / "profils.csv").exists()


def test_minimal_dataset_without_comments_or_edges():
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    accounts = pd.DataFrame({"account_id": ["a"], "followers": [1000]})
    posts = pd.DataFrame({"post_id": [f"p{i}" for i in range(8)], "account_id": "a",
                          "published_at": [t0 + pd.Timedelta(days=i) for i in range(8)]})
    snaps = pd.DataFrame({"post_id": posts["post_id"], "captured_at": t0 + pd.Timedelta(days=30),
                          "views": [100, 120, 90, 110, 1000, 105, 95, 100]})
    res = Engine().run(Dataset(accounts, posts, snaps))
    assert res.posts["z"].idxmax() == "p4"
    assert res.narratives.empty
