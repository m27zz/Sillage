"""Graphiques Altair. Couleurs : palette de référence validée (bleu = série, gris = référence,
divergent bleu ↔ gris ↔ rouge), avec un jeu de teintes par mode clair / sombre."""

from __future__ import annotations

import altair as alt
import pandas as pd

PALETTES = {
    "light": {"serie": "#257de0", "ref": "#666666", "bande": "#d9d9d9", "neutre": "#efefef", "rouge": "#ec4647",
              "texte": "#31333f"},
    "dark": {"serie": "#338ced", "ref": "#9c9c9c", "bande": "#454545", "neutre": "#383838", "rouge": "#eb6263",
             "texte": "#fafafa"},
}
AGE_LABELS = {1: "1h", 3: "3h", 6: "6h", 24: "24h", 72: "72h", 168: "7j", 336: "14j"}


def _pal(mode: str) -> dict:
    return PALETTES.get(mode, PALETTES["light"])


def reference_curve_chart(curve: pd.DataFrame, mode: str = "light") -> alt.Chart:
    """Vues du post face à la médiane de ses posts de référence (bande = quartiles), échelle log."""
    pal = _pal(mode)
    d = curve.assign(age=curve["age_h"].map(AGE_LABELS).fillna(curve["age_h"].astype(str) + "h"))
    order = d["age"].tolist()
    x = alt.X("age:N", sort=order, title="Âge du post", axis=alt.Axis(labelAngle=0))
    y_scale = alt.Scale(type="log")
    y_axis = alt.Axis(tickCount=5, format="~s")
    band = alt.Chart(d.dropna(subset=["q1", "q3"])).mark_area(color=pal["bande"], opacity=0.6).encode(
        x=x, y=alt.Y("q1:Q", scale=y_scale, axis=y_axis, title="Vues (échelle log)"), y2="q3:Q")
    long = d.melt(id_vars=["age", "n_ref"], value_vars=["mediane", "post"], var_name="serie", value_name="vues")
    long["serie"] = long["serie"].map({"post": "Ce post", "mediane": "Médiane de référence"})
    long = long.dropna(subset=["vues"])
    color = alt.Color("serie:N", title=None, legend=alt.Legend(orient="top", symbolType="stroke"),
                      scale=alt.Scale(domain=["Ce post", "Médiane de référence"],
                                      range=[pal["serie"], pal["ref"]]))
    dash = alt.StrokeDash("serie:N", legend=None, scale=alt.Scale(
        domain=["Ce post", "Médiane de référence"], range=[[1, 0], [4, 3]]))
    y = alt.Y("vues:Q", scale=y_scale, axis=y_axis)
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(x=x, y=y, color=color, strokeDash=dash)
    points = alt.Chart(long).mark_point(filled=True, size=70, shape="circle").encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("serie:N", title="Série"), alt.Tooltip("age:N", title="Âge"),
                 alt.Tooltip("vues:Q", title="Vues", format=",.0f"),
                 alt.Tooltip("n_ref:Q", title="Posts de référence")])
    return (band + lines + points).properties(height=280)


def profile_chart(profile_row: pd.Series, mode: str = "light") -> alt.Chart:
    """Les 5 axes du profil d'un post, en percentile du corpus (0-100)."""
    pal = _pal(mode)
    axes = ["performance", "velocite", "viralite", "conversation", "impact"]
    names = ["Performance", "Vélocité", "Viralité", "Conversation", "Impact"]
    d = pd.DataFrame({"axe": names, "percentile": [profile_row.get(a) for a in axes]})
    base = alt.Chart(d).encode(y=alt.Y("axe:N", sort=names, title=None, axis=alt.Axis(labelOverlap=False)))
    bars = base.mark_bar(color=pal["serie"], cornerRadiusEnd=4, height=16).encode(
        x=alt.X("percentile:Q", scale=alt.Scale(domain=[0, 100]), title="Percentile dans le corpus"),
        tooltip=[alt.Tooltip("axe:N", title="Axe"), alt.Tooltip("percentile:Q", title="Percentile", format=".0f")])
    labels = base.mark_text(align="left", dx=4, color=pal["texte"]).encode(
        x="percentile:Q", text=alt.Text("percentile:Q", format=".0f"))
    return (bars + labels).properties(height=210)


def influence_chart(accounts: pd.DataFrame, mode: str = "light") -> alt.Chart:
    """Score d'influence face à l'audience ; couleur = écart influence − audience (bleu = sous-coté)."""
    pal = _pal(mode)
    d = accounts.reset_index()
    # Anneau gris : les points proches de 0 (gris neutre) restent visibles sur la surface.
    return alt.Chart(d).mark_circle(size=110, opacity=0.95, stroke=pal["ref"], strokeWidth=1).encode(
        x=alt.X("abonnes:Q", scale=alt.Scale(type="log"), title="Abonnés (échelle log)"),
        y=alt.Y("score_influence:Q", scale=alt.Scale(domain=[0, 100]), title="Score d'influence (percentile moyen)"),
        color=alt.Color("ecart_influence_audience:Q", title="Écart influence − audience",
                        scale=alt.Scale(domain=[-60, 0, 60], range=[pal["rouge"], pal["neutre"], pal["serie"]],
                                        clamp=True),
                        legend=alt.Legend(orient="top", gradientLength=220)),
        tooltip=[alt.Tooltip("compte:N", title="Compte"), alt.Tooltip("abonnes:Q", title="Abonnés", format=",.0f"),
                 alt.Tooltip("score_influence:Q", title="Influence", format=".0f"),
                 alt.Tooltip("ecart_influence_audience:Q", title="Écart", format="+.0f")],
    ).properties(height=380)


def narrative_timeline(posts: pd.DataFrame, mode: str = "light", row: str = "compte") -> alt.Chart:
    """Adoption d'un narratif ou d'un hashtag : chaque point est un post (taille = vues), une ligne par `row`
    (compte, ou variante d'une famille de hashtags), dans l'ordre d'apparition."""
    pal = _pal(mode)
    d = posts.assign(publie=posts["publie"].dt.tz_convert(None))
    order = d.sort_values("publie").drop_duplicates(row)[row].tolist()
    return alt.Chart(d).mark_circle(color=pal["serie"], opacity=0.8, stroke=pal["neutre"], strokeWidth=1).encode(
        # Au plus une graduation par jour : sinon « 16/11 » apparaît deux fois sur un intervalle court.
        x=alt.X("publie:T", title="Publication (UTC)",
                axis=alt.Axis(format="%d/%m", tickCount=alt.TickCount(interval="day", step=1), labelOverlap=True)),
        y=alt.Y(f"{row}:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        size=alt.Size("vues:Q", title="Vues", scale=alt.Scale(range=[60, 600]), legend=None),
        tooltip=[alt.Tooltip("compte:N", title="Compte"), alt.Tooltip("publie:T", title="Publié", format="%d/%m %H:%M"),
                 alt.Tooltip("vues:Q", title="Vues", format=",.0f"), alt.Tooltip("texte:N", title="Texte")],
    ).properties(height=max(160, 26 * len(order)))


def snapshots_per_day_chart(per_day: pd.DataFrame, mode: str = "light") -> alt.Chart:
    pal = _pal(mode)
    return alt.Chart(per_day).mark_bar(color=pal["serie"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("jour:T", title=None, axis=alt.Axis(format="%d/%m")), y=alt.Y("releves:Q", title="Relevés"),
        tooltip=[alt.Tooltip("jour:T", title="Jour", format="%d/%m/%Y"), alt.Tooltip("releves:Q", title="Relevés")],
    ).properties(height=200)
