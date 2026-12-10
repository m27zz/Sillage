import math

import numpy as np
import pandas as pd
import pytest

from sillage.config import Config
from sillage.performance import rarity_weights, reference_sets
from sillage.preprocess import interpolate_at_ages, snapshot_ages
from sillage.stats import entropy, percentile_of, robust_z, shrink_scale, smoothed_rate
from sillage.influence import pagerank
from sillage.virality import Forest, build_forest, structural_virality, subtree_sizes


# ------------------------------------------------------------------ stats
def test_robust_z_basic():
    ref = [1, 2, 3, 4, 5]  # médiane 3, MAD 1
    assert robust_z(5.0, ref) == pytest.approx(2 / 1.4826)


def test_robust_z_mad_zero_falls_back_to_mean_abs_dev():
    ref = [3, 3, 3, 3, 7]  # MAD = 0, écart absolu moyen = 0.8
    assert robust_z(4.0, ref) == pytest.approx(1 / (1.2533 * 0.8))


def test_robust_z_constant_ref_is_nan_without_prior():
    assert math.isnan(robust_z(4.0, [3, 3, 3]))
    assert robust_z(4.0, [3, 3, 3], prior_scale=0.5, prior_weight=10) == pytest.approx(1 / 0.5)


def test_shrink_scale_tends_to_prior_for_small_samples():
    assert shrink_scale(0.01, 5, 0.5, 10) == pytest.approx(math.sqrt((5 * 0.01**2 + 10 * 0.25) / 15))
    assert shrink_scale(0.3, 10_000, 0.5, 10) == pytest.approx(0.3, rel=1e-3)


def test_percentile_and_rates():
    assert percentile_of(3, [1, 2, 3, 4]) == pytest.approx(62.5)
    assert smoothed_rate(0, 0, 0.05, 1000) == pytest.approx(0.05)
    assert entropy(["a", "a"]) == 0
    assert entropy(["a", "b"]) == pytest.approx(math.log(2))


# --------------------------------------------------------- interpolation
def _snap(ages, views):
    return pd.DataFrame({"post_id": "p", "age_h": ages, "views": views,
                         **{m: np.nan for m in ("likes", "comments", "shares", "saves")}})


def test_interpolation_exact_inside_and_nan_outside():
    s = _snap([1.0, 24.0], [100.0, 1000.0])
    out = interpolate_at_ages(s, (1, 3, 24, 168), ("views",), final_age_h=168).set_index("age_h")["views"]
    assert out[1] == pytest.approx(100)
    assert out[24] == pytest.approx(1000)
    assert 100 < out[3] < 1000
    assert math.isnan(out[168])


def test_snapshot_ages_enforces_monotonicity():
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    posts = pd.DataFrame({"post_id": ["p"], "published_at": [t0]})
    snaps = pd.DataFrame({"post_id": "p", "captured_at": [t0 + pd.Timedelta(hours=h) for h in (1, 3, 6)],
                          "views": [100.0, 90.0, 200.0], "likes": [-5.0, 1.0, 2.0],  # bruit de collecte
                          **{m: np.nan for m in ("comments", "shares", "saves")}})
    s = snapshot_ages(posts, snaps)
    assert s["views"].tolist() == [100, 100, 200] and s["likes"].tolist() == [0, 1, 2]


def test_backfilled_post_gets_approx_final_value():
    s = _snap([400.0], [5000.0])
    out = interpolate_at_ages(s, (1, 24, 168), ("views",), final_age_h=168).set_index("age_h")
    assert out.loc[168, "views"] == pytest.approx(5000)
    assert bool(out.loc[168, "approx"]) and math.isnan(out.loc[24, "views"])


# ------------------------------------------------------------- références
def test_reference_sets_use_only_past_posts():
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    posts = pd.DataFrame({"post_id": [f"p{i}" for i in range(10)], "account_id": "a",
                          "published_at": [t0 + pd.Timedelta(days=i) for i in range(10)], "format": "video"})
    refs, modes = reference_sets(posts, Config(ref_min=5, ref_size=5))
    assert modes["p7"] == "historique_format" and refs["p7"] == ["p2", "p3", "p4", "p5", "p6"]
    assert modes["p2"] == "compte_loo" and "p2" not in refs["p2"]


def test_rarity_weights():
    latest = pd.DataFrame({"likes": [100.0] * 6, "comments": [10.0] * 6, "shares": [2.0] * 6, "saves": [0.0] * 6})
    w = rarity_weights(latest, Config())
    assert w["comments"] == pytest.approx(10) and w["shares"] == pytest.approx(50)
    assert w["saves"] == Config().default_weights["saves"]  # aucune donnée exploitable -> repli


# ---------------------------------------------------------------- viralité
def _forest(pairs):
    f = Forest()
    for s, t in pairs:
        f.parent[t] = s
        f.children[s].append(t)
    return f


def test_structural_virality_star_and_chain():
    star = _forest([("r", f"x{i}") for i in range(3)])  # n=4 -> 2(n-1)/n = 1.5
    assert structural_virality("r", star.descendants("r"), subtree_sizes(star, ["r"])) == pytest.approx(1.5)
    chain = _forest([("a", "b"), ("b", "c")])  # n=3 -> W=4 -> 2·4/6
    assert structural_virality("a", chain.descendants("a"), subtree_sizes(chain, ["a"])) == pytest.approx(8 / 6)
    assert structural_virality("c", chain.descendants("c"), subtree_sizes(chain, ["c"])) == 0


def test_build_forest_rejects_time_travel_and_keeps_first_parent():
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    posts = pd.DataFrame({"post_id": ["a", "b", "c"], "published_at": [t0, t0 + pd.Timedelta(hours=1),
                                                                        t0 + pd.Timedelta(hours=2)]})
    edges = pd.DataFrame({"source_post": ["c", "a", "b"], "target_post": ["a", "c", "c"],
                          "created_at": [pd.NaT, t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(hours=3)]})
    f = build_forest(posts, edges)
    assert "a" not in f.parent  # c -> a remonterait le temps
    assert f.parent["c"] == "a"


def test_pagerank_favours_reshared_accounts():
    pr = pagerank(["a", "b", "c"], [("b", "a", 1.0), ("c", "a", 1.0)])
    assert pr["a"] > pr["b"] and sum(pr.values()) == pytest.approx(1.0)
