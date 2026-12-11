"""Interface : couche de données, graphiques, et pages exécutées avec le banc de test de Streamlit."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from sillage.stats import auc
from sillage.synthetic import generate

pytest.importorskip("streamlit")
from sillage.ui import charts  # noqa: E402
from sillage.ui.data import (calibration, cascade_dot, family_posts, hashtag_posts, hashtags_table,  # noqa: E402
                             labeling_queue, load, narrative_posts, posts_table, reference_curve)

APP = Path(__file__).parents[1] / "sillage" / "ui" / "app.py"


@pytest.fixture(scope="module")
def bundle():
    return load("demo"), generate(seed=7)[1]


def test_auc():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert auc([1, 1], [True, False]) == 0.5
    assert pd.isna(auc([1, 2], [True, True]))


def test_tables_and_detail_views(bundle):
    b, truth = bundle
    t = posts_table(b)
    assert len(t) == len(b.results.posts) and t["compte"].str.startswith("@").all()

    origin = next(iter(truth.origin_post.values()))
    dot = cascade_dot(b, origin)
    assert dot.startswith("digraph") and "->" in dot
    lonely = b.results.posts.index[b.results.posts["n_cascade"] == 1][0]
    assert cascade_dot(b, lonely) is None

    tracked = b.results.at_age.dropna(subset=["views"]).groupby("post_id").size().idxmax()
    curve = reference_curve(b, tracked)
    assert curve["post"].notna().sum() >= 5 and curve["mediane"].notna().any()

    nid = b.results.narratives.iloc[0]["narratif_id"]
    np_ = narrative_posts(b, nid)
    assert len(np_) == b.results.narratives.iloc[0]["n_posts"] and np_["publie"].is_monotonic_increasing


def test_charts_compile_in_both_modes(bundle):
    b, _ = bundle
    tracked = b.results.at_age.dropna(subset=["views"]).groupby("post_id").size().idxmax()
    acc = b.results.accounts.assign(compte=lambda d: d.index.map(b.handles))
    per_day = pd.DataFrame({"jour": pd.to_datetime(["2026-12-01", "2026-12-02"]), "releves": [10, 20]})
    for mode in ("light", "dark"):
        for chart in (charts.reference_curve_chart(reference_curve(b, tracked), mode),
                      charts.profile_chart(b.results.profile.loc[tracked], mode),
                      charts.influence_chart(acc, mode),
                      charts.narrative_timeline(narrative_posts(b, b.results.narratives.iloc[0]["narratif_id"]), mode),
                      charts.snapshots_per_day_chart(per_day, mode)):
            assert chart.to_dict()  # spécification Vega-Lite valide


def test_labeling_queue_and_calibration(bundle):
    b, truth = bundle
    empty = pd.DataFrame(columns=["post_id", "question", "value", "labeled_at"])
    q = labeling_queue(b, empty, "contraste")
    vir = b.results.profile["viralite"]
    assert vir[q[0]] == vir.max() and vir[q[1]] == vir.min()
    assert sorted(labeling_queue(b, empty, "aleatoire")) == sorted(b.results.posts.index)

    # Étiquettes « parfaites » : seuls les posts d'origine des cascades sont viraux / repris.
    origins = set(truth.origin_post.values())
    sample = list(origins) + [p for p in q[-40:] if p not in origins]
    labels = pd.DataFrame([{"post_id": p, "question": qu, "value": "oui" if p in origins else "non"}
                           for p in sample for qu in ("viral", "reprise")])
    cal = calibration(b, labels).set_index(["question", "axe"])["auc"]
    assert cal[("viral", "viralite")] > 0.9 and cal[("reprise", "impact")] > 0.9
    done = labels.assign(labeled_at=None)
    assert not set(sample) & set(labeling_queue(b, done, "aleatoire"))


def test_hashtag_views(bundle):
    b, truth = bundle
    shown = hashtags_table(b, min_accounts=2)
    assert not shown["generique"].any() and shown["premier"].str.startswith("@").all()
    assert hashtags_table(b, 1, show_generic=True)["generique"].sum() == len(truth.generic_tags)

    tag, origin = next(iter(truth.movement_tags.items()))
    posts = hashtag_posts(b, tag)
    assert posts["publie"].is_monotonic_increasing and posts["compte"].iloc[0] == b.handles[origin]

    fam = family_posts(b, "balanceton*")
    assert set(fam["variante"].str.lower()) == {"#" + t for t in truth.tag_families["balanceton*"]}
    for mode in ("light", "dark"):
        assert charts.narrative_timeline(fam, mode, row="variante").to_dict()
        assert charts.narrative_timeline(posts, mode).to_dict()


@pytest.mark.parametrize("page", ["vue", "posts", "comptes", "narratifs", "etiquetage"])
def test_pages_run(page, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["app", "--page", page])
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]


def test_labeling_form_saves_labels(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from sillage.collect.store import Store
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["app", "--page", "etiquetage"])
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    question_radios = [r for r in at.radio if r.options == ["oui", "non", "incertain"]]
    assert len(question_radios) == 2
    question_radios[0].set_value("oui")
    question_radios[1].set_value("non")
    at.button[0].click().run()  # « Enregistrer »
    assert not at.exception
    store = Store(tmp_path / "out" / "demo" / "etiquettes.db")
    try:
        assert sorted(store.labels()["value"]) == ["non", "oui"]
    finally:
        store.close()
