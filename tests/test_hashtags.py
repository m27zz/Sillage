"""Hashtags : extraction, familles, phase, et validation sur le corpus synthétique (vérité terrain)."""

import pandas as pd
import pytest

from sillage import Config, Engine
from sillage.hashtags import extract, families, phase, post_hashtags
from sillage.synthetic import generate


def test_extract_normalizes_and_dedupes():
    text = "Témoignage #BalanceTonPorc et #balancetonporc, #MeToo! #2024 #Été_2024 a#b &#39; #x"
    assert extract(text) == [("balancetonporc", "#BalanceTonPorc"), ("metoo", "#MeToo"), ("ete2024", "#Été_2024")]
    assert extract(None) == []


def test_hashtags_column_is_merged_with_text():
    posts = pd.DataFrame({"post_id": ["p1"], "text": ["texte #metoo"], "hashtags": ["metoo, #NousToutes;stop"]})
    assert post_hashtags(posts)["hashtag"].tolist() == ["metoo", "noustoutes", "stop"]


def test_families():
    fam = families(["balancetonporc", "balancetonbar", "balancetonmetier", "metoo", "metooinceste",
                    "metoopolitique", "cuisine", "cuisson", "football"])
    assert {t for t, f in fam.items() if f == "balanceton*"} == {"balancetonporc", "balancetonbar", "balancetonmetier"}
    assert {t for t, f in fam.items() if f == "metoo*"} == {"metoo", "metooinceste", "metoopolitique"}
    assert not {"cuisine", "cuisson", "football"} & set(fam)  # 7 premières lettres différentes, isolés


def test_phase():
    now = pd.Timestamp("2026-12-10", tz="UTC")
    at = lambda *days: pd.Series([now - pd.Timedelta(days=d) for d in days])
    cfg = Config()
    assert phase(at(30, 20, 10), now, cfg) == "eteint"
    assert phase(at(5, 2, 1), now, cfg) == "emergent"
    assert phase(at(30, 20, 2, 1, 0.5), now, cfg) == "en_croissance"
    assert phase(at(30, 20, 5, 4, 1), now, cfg) == "en_declin"


@pytest.fixture(scope="module")
def run():
    ds, truth = generate(seed=7)
    return Engine().run(ds), truth


def test_movement_hashtags_recovered(run):
    res, truth = run
    h = res.hashtags.set_index("hashtag")
    for tag, origin in truth.movement_tags.items():
        assert h.loc[tag, "premier_compte"] == origin
        assert not h.loc[tag, "generique"] and not h.loc[tag, "deja_present"]
        assert h.loc[tag, "n_comptes"] >= 5
    assert set(h.index[h["generique"]]) == truth.generic_tags  # liste connue + #astuce, présent partout


def test_families_recovered(run):
    res, truth = run
    fam = res.hashtag_families.set_index("famille")
    for name, members in truth.tag_families.items():
        assert fam.loc[name, "n_variantes"] == len(members)
    assert set(res.hashtags.loc[res.hashtags["famille"] != "", "hashtag"]) == set().union(*truth.tag_families.values())


def test_hashtag_launchers_credited(run):
    res, truth = run
    launched = res.accounts["hashtags_lances"]
    for origin in set(truth.movement_tags.values()):
        assert launched[origin] >= 1
    # Seuls les mouvements comptent : niche et génériques étaient déjà là au début de la collecte.
    assert launched.sum() == len(truth.movement_tags)


def test_per_post_columns(run):
    res, _ = run
    assert {"hashtags", "n_hashtags"} <= set(res.posts.columns)
    assert "bourrage_hashtags" in res.profile.columns
    tagged = res.posts[res.posts["n_hashtags"] > 0]
    assert len(tagged) and tagged["hashtags"].str.startswith("#").all()
