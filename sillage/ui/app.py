"""Interface Sillage (Streamlit). Lancement : python -m sillage ui [--db data/sillage.db | --demo]"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from sillage.collect.store import Store
from sillage.ui import charts
from sillage.ui.data import (ANSWERS, PHASE_LABELS, QUESTIONS, Bundle, calibration, cascade_dot, family_posts,
                             hashtag_posts, hashtags_table, labeling_queue, load, narrative_posts, posts_table,
                             reference_curve)

st.set_page_config(page_title="Sillage", page_icon=":material/waves:", layout="wide")


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/sillage.db")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--page", default="vue", help="page d'ouverture : vue, posts, comptes, narratifs, etiquetage")
    return ap.parse_known_args(sys.argv[1:])[0]


ARGS = _args()


@st.cache_resource(show_spinner="Calcul des scores…")
def get_bundle(mode: str, db: str, mtime: float) -> Bundle:  # mtime : recalcul automatique si la base change
    return load(mode, db)


def theme() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:
        return "light"


def n(x) -> str:
    """Nombre entier au format français (espace insécable fine)."""
    return "—" if pd.isna(x) else f"{x:,.0f}".replace(",", " ")


# ------------------------------------------------------------------- source
db_exists = Path(ARGS.db).exists()
with st.sidebar:
    st.title(":material/waves: Sillage")
    options = (["Base de collecte"] if db_exists else []) + ["Démo synthétique"]
    default = 1 if (ARGS.demo and db_exists) else 0
    choice = st.radio("Données", options, index=default)
    mode = "base" if choice == "Base de collecte" else "demo"
    if mode == "base":
        st.caption(f"`{ARGS.db}`")
    if st.button("Recalculer les scores", width="stretch"):
        get_bundle.clear()

try:
    B = get_bundle(mode, ARGS.db, Path(ARGS.db).stat().st_mtime if mode == "base" else 0.0)
except ValueError as exc:
    st.warning(str(exc))
    st.stop()
TABLE = posts_table(B)
MODE = theme()


# -------------------------------------------------------------------- pages
def page_overview():
    st.header("Vue d'ensemble")
    if B.mode == "demo":
        st.info("Mode démo : corpus synthétique avec vérité terrain. Pour les vraies données, lancer la collecte "
                "puis choisir « Base de collecte ».")
    r = B.results
    c = st.columns(5)
    c[0].metric("Comptes", n(len(r.accounts)))
    c[1].metric("Posts", n(len(r.posts)))
    c[2].metric("Relevés", n(len(B.dataset.snapshots)))
    c[3].metric("Narratifs", n(len(r.narratives)))
    c[4].metric("Engagement suspect", n(r.profile["suspect"].sum()))
    st.caption("Poids d'engagement (rareté des actions) : "
               + ", ".join(f"{k} ×{v:.1f}" for k, v in r.weights.items()))
    for w in r.warnings:
        st.warning(w)

    if B.mode == "base":
        st.subheader("Collecte")
        store = Store(ARGS.db)
        try:
            acc = pd.read_sql_query("SELECT handle, followers, listed_at, last_error FROM accounts ORDER BY handle",
                                    store.db)
            per_day = pd.read_sql_query("SELECT substr(captured_at, 1, 10) AS jour, COUNT(*) AS releves "
                                        "FROM snapshots GROUP BY jour ORDER BY jour", store.db)
        finally:
            store.close()
        acc["listed_at"] = pd.to_datetime(acc["listed_at"], utc=True)
        st.dataframe(acc, hide_index=True, width="stretch", column_config={
            "handle": st.column_config.TextColumn("Compte"),
            "followers": st.column_config.NumberColumn("Abonnés", format="localized"),
            "listed_at": st.column_config.DatetimeColumn("Dernier passage (UTC)", format="DD/MM HH:mm"),
            "last_error": st.column_config.TextColumn("Dernière erreur"),
        })
        if not per_day.empty:
            per_day["jour"] = pd.to_datetime(per_day["jour"])
            st.markdown("**Relevés par jour**")
            st.altair_chart(charts.snapshots_per_day_chart(per_day, MODE), width="stretch")


def _post_detail(pid: str):
    r = B.results
    row, prof = r.posts.loc[pid], r.profile.loc[pid]
    text = B.dataset.posts.set_index("post_id")["text"].get(pid, "")
    st.subheader(f"{B.handles.get(row['account_id'], row['account_id'])} · "
                 f"{row['published_at']:%d/%m/%Y %H:%M} UTC")
    if B.urls.get(pid):
        st.markdown(f"[Ouvrir le post]({B.urls[pid]})")
    if text:
        st.markdown(f"> {text}")
    c = st.columns(5)
    for col, (label, key) in zip(c, [("Vues", "views"), ("Likes", "likes"), ("Commentaires", "comments"),
                                     ("Partages", "shares"), ("Enregistrements", "saves")]):
        col.metric(label, n(row[f"dernier_{key}"]))
    flags = []
    if prof["suspect"]:
        flags.append(":material/warning: engagement suspect")
    if prof["longue_traine"]:
        flags.append(":material/hourglass_bottom: longue traîne")
    if row["valeur_finale_approx"]:
        flags.append(":material/info: collecté après coup : valeur à 7j estimée")
    if prof["bourrage_hashtags"]:
        flags.append(f":material/tag: bourrage de hashtags ({int(row['n_hashtags'])})")
    if flags:
        st.caption(" · ".join(flags))

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Profil** (percentile dans le corpus)")
        st.altair_chart(charts.profile_chart(prof, MODE), width="stretch")
        st.caption(f"z robuste : {row['z']:.2f} · ×{row['ratio']:.1f} la médiane du compte · diffusion : "
                   f"{prof['classe_diffusion']}" if pd.notna(row["z"]) else
                   f"Pas assez de posts de référence pour un score. Diffusion : {prof['classe_diffusion']}")
    with right:
        st.markdown("**Vues à âge égal, face aux posts de référence du compte**")
        curve = reference_curve(B, pid)
        if curve["post"].notna().any():
            st.altair_chart(charts.reference_curve_chart(curve, MODE), width="stretch")
            st.caption("Bande grise : 25e à 75e percentile des posts de référence.")
        else:
            st.caption("Pas de relevé aux âges standards pour ce post.")

    dot = cascade_dot(B, pid)
    if dot:
        st.markdown(f"**Cascade de reprises** : {int(row['n_cascade']) - 1} reprises, profondeur "
                    f"{int(row['profondeur'])}, {int(row['n_communautes'])} communautés")
        st.graphviz_chart(dot)
    com = r.comments[r.comments["post_id"] == pid] if not r.comments.empty else r.comments
    if not com.empty:
        with st.expander(f"Commentaires collectés ({len(com)})"):
            st.dataframe(com[["author", "text", "label"]], hide_index=True, width="stretch", column_config={
                "author": "Auteur", "text": "Commentaire", "label": "Type"})


def page_posts():
    st.header("Posts")
    t = TABLE
    f = st.columns([2, 2, 2, 3])
    comptes = f[0].multiselect("Compte", sorted(t["compte"].dropna().unique()), placeholder="Tous")
    classes = f[1].multiselect("Diffusion", sorted(t["diffusion"].dropna().unique()), placeholder="Toutes")
    drapeaux = f[2].multiselect("Drapeaux", ["engagement suspect", "longue traîne", "bourrage de hashtags"],
                                placeholder="Aucun filtre")
    texte = f[3].text_input("Rechercher dans le texte")
    if comptes:
        t = t[t["compte"].isin(comptes)]
    if classes:
        t = t[t["diffusion"].isin(classes)]
    if "engagement suspect" in drapeaux:
        t = t[t["suspect"]]
    if "longue traîne" in drapeaux:
        t = t[t["longue_traine"]]
    if "bourrage de hashtags" in drapeaux:
        t = t[t["bourrage"]]
    if texte:
        t = t[t["texte"].str.contains(texte, case=False, na=False, regex=False)]
    st.caption(f"{n(len(t))} posts · cliquer sur une ligne pour le détail")

    pct = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.0f")
    event = st.dataframe(
        t, hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="single-row",
        key="posts_table",
        column_order=["compte", "publie", "texte", "hashtags", "vues", "ratio", "performance", "velocite", "viralite",
                      "conversation", "impact", "diffusion", "suspect", "lien"],
        column_config={
            "compte": "Compte",
            "publie": st.column_config.DatetimeColumn("Publié (UTC)", format="DD/MM/YY HH:mm"),
            "texte": st.column_config.TextColumn("Texte", width="medium"),
            "hashtags": st.column_config.TextColumn("Hashtags", width="small"),
            "vues": st.column_config.NumberColumn("Vues", format="localized"),
            "ratio": st.column_config.NumberColumn("× médiane", format="%.1f"),
            "performance": pct("Perf."), "velocite": pct("Vélocité"), "viralite": pct("Viralité"),
            "conversation": pct("Conversation"), "impact": pct("Impact"),
            "diffusion": "Diffusion", "suspect": st.column_config.CheckboxColumn("Suspect"),
            "lien": st.column_config.LinkColumn("Lien", display_text="ouvrir"),
        })
    rows = event.selection.rows
    if rows:
        st.divider()
        _post_detail(t.index[rows[0]])


def page_accounts():
    st.header("Comptes : influence face à audience")
    a = B.results.accounts.assign(compte=lambda d: d.index.map(B.handles))
    st.caption("L'influence se mesure par l'effet produit : régularité au-dessus de son habitude, reprises "
               "déclenchées, narratifs et hashtags lancés, place dans le graphe des reprises. **Bleu = plus influent que son "
               "audience ne le laisse croire** (sous-coté), rouge = l'inverse.")
    st.altair_chart(charts.influence_chart(a, MODE), width="stretch")
    st.dataframe(
        a[["compte", "abonnes", "n_posts", "score_influence", "ecart_influence_audience", "constance",
           "declenchement", "initiateur", "hashtags_lances", "communaute"]],
        hide_index=True, width="stretch", column_config={
            "compte": "Compte", "abonnes": st.column_config.NumberColumn("Abonnés", format="localized"),
            "n_posts": "Posts (fenêtre)",
            "score_influence": st.column_config.ProgressColumn("Influence", min_value=0, max_value=100, format="%.0f"),
            "ecart_influence_audience": st.column_config.NumberColumn("Écart", format="%+.0f"),
            "constance": st.column_config.NumberColumn("Constance", format="percent"),
            "declenchement": st.column_config.NumberColumn("Reprises / post", format="%.2f"),
            "initiateur": st.column_config.NumberColumn("Narratifs lancés", format="%d",
                                                        help="Narratifs détectés et hashtags confondus"),
            "hashtags_lances": st.column_config.NumberColumn("dont hashtags", format="%d"),
            "communaute": "Communauté",
        })


POST_COLUMNS = {
    "compte": "Compte", "publie": st.column_config.DatetimeColumn("Publié (UTC)", format="DD/MM/YY HH:mm"),
    "vues": st.column_config.NumberColumn("Vues", format="localized"),
    "impact": st.column_config.ProgressColumn("Impact", min_value=0, max_value=100, format="%.0f"),
    "texte": "Texte", "variante": "Variante"}


def page_narratives():
    st.header("Narratifs")
    st.caption("Deux façons de suivre un message : les **hashtags**, des narratifs nommés par les créateurs "
               "eux-mêmes (#balanceton…), et les narratifs **détectés dans le texte**, quand un même message "
               "circule sans étiquette commune.")
    tab_tags, tab_fam, tab_text = st.tabs(["Hashtags", "Familles de hashtags", "Détectés dans le texte"])
    with tab_tags:
        _hashtags_tab()
    with tab_fam:
        _families_tab()
    with tab_text:
        _text_narratives_tab()


def _hashtags_tab():
    tags = B.results.hashtags
    if tags.empty:
        st.info("Aucun hashtag dans les textes collectés.")
        return
    c = st.columns([3, 2])
    top = int(max(2, tags["n_comptes"].max()))
    min_c = c[0].slider("Comptes minimum", 1, top, 2, key="tags_min")
    show_generic = c[1].toggle("Afficher les génériques (#fyp, #pourtoi…)", value=False)
    shown = hashtags_table(B, min_c, show_generic)
    st.caption(f"{n(len(shown))} hashtags · cliquer sur une ligne pour voir son adoption")
    event = st.dataframe(
        shown, hide_index=True, width="stretch", height=320, on_select="rerun", selection_mode="single-row",
        key="tags_table",
        column_order=["forme", "phase", "n_comptes", "n_communautes", "premier", "deja_present", "debut", "pic",
                      "duree_de_vie_h", "t50_adoption_h", "portee_vues", "derive", "famille", "narratifs_lies"],
        column_config={
            "forme": "Hashtag", "phase": "Phase", "n_comptes": "Comptes", "n_communautes": "Communautés",
            "premier": st.column_config.TextColumn("Premier compte", help="Premier compte du panel à l'utiliser"),
            "deja_present": st.column_config.CheckboxColumn(
                "Déjà présent", help="Apparu dès le début de la collecte : il circulait sans doute avant, le "
                                     "premier compte observé ne l'a pas forcément lancé"),
            "debut": st.column_config.DatetimeColumn("Début (UTC)", format="DD/MM/YY"),
            "pic": st.column_config.DatetimeColumn("Pic", format="DD/MM/YY", help="Jour où il a été le plus utilisé"),
            "duree_de_vie_h": st.column_config.NumberColumn("Durée de vie (h)", format="%.0f"),
            "t50_adoption_h": st.column_config.NumberColumn(
                "Adoption 50 % (h)", format="%.0f", help="Délai pour que la moitié des comptes l'aient adopté"),
            "portee_vues": st.column_config.NumberColumn("Portée (vues)", format="localized"),
            "derive": st.column_config.NumberColumn(
                "Dérive", format="%.2f", help="À quel point le message des derniers posts s'éloigne des premiers"),
            "famille": "Famille",
            "narratifs_lies": st.column_config.TextColumn("Narratifs liés", help="Narratifs détectés dans le texte "
                                                                                 "de ses posts"),
        })
    rows = event.selection.rows
    if not rows:
        return
    row = shown.iloc[rows[0]]
    st.subheader(f"Adoption de {row['forme']}")
    facts = [f"premier compte observé : {row['premier']}", f"{row['n_comptes']} comptes",
             f"{row['n_communautes']} communautés", f"phase : {row['phase']}"]
    if row["famille"]:
        facts.append(f"famille {row['famille']}")
    st.caption(" · ".join(facts))
    if row["deja_present"]:
        st.caption(":material/info: Déjà en circulation au début de la collecte : le premier compte observé ne "
                   "l'a pas forcément lancé.")
    posts = hashtag_posts(B, row["hashtag"])
    st.altair_chart(charts.narrative_timeline(posts, MODE), width="stretch")
    st.dataframe(posts, hide_index=True, width="stretch", column_config=POST_COLUMNS)


def _families_tab():
    fam = B.results.hashtag_families
    st.caption("Une famille regroupe les variantes d'un même modèle (#balancetonporc, #balancetonbar…) ou d'une "
               "même racine (#metoo, #metooinceste). **Lanceurs** : nombre de comptes différents ayant lancé une "
               "variante, signe que le modèle est repris et décliné. Le rapprochement se fait sur les lettres : "
               "le vérifier à l'œil.")
    if fam.empty:
        st.info("Aucune famille de hashtags détectée.")
        return
    shown = fam.assign(phase=fam["phase"].map(PHASE_LABELS))
    event = st.dataframe(
        shown, hide_index=True, width="stretch", height=min(320, 38 + 35 * len(shown)), on_select="rerun",
        selection_mode="single-row", key="fam_table",
        column_order=["famille", "n_variantes", "variantes", "lanceurs", "n_comptes", "n_posts", "debut", "phase",
                      "portee_vues"],
        column_config={
            "famille": "Famille", "n_variantes": "Variantes", "variantes": st.column_config.TextColumn(
                "Dans l'ordre d'apparition", width="large"),
            "lanceurs": "Lanceurs", "n_comptes": "Comptes", "n_posts": "Posts",
            "debut": st.column_config.DatetimeColumn("Début (UTC)", format="DD/MM/YY"), "phase": "Phase",
            "portee_vues": st.column_config.NumberColumn("Portée (vues)", format="localized"),
        })
    rows = event.selection.rows
    if not rows:
        return
    name = shown.iloc[rows[0]]["famille"]
    st.subheader(f"Variantes de {name}")
    posts = family_posts(B, name)
    st.altair_chart(charts.narrative_timeline(posts, MODE, row="variante"), width="stretch")
    st.dataframe(posts, hide_index=True, width="stretch",
                 column_order=["variante", "compte", "publie", "vues", "impact", "texte"], column_config=POST_COLUMNS)


def _text_narratives_tab():
    narr = B.results.narratives
    if narr.empty:
        st.info("Aucun narratif détecté (pas de texte exploitable).")
        return
    min_comptes = st.slider("Comptes minimum", 1, int(max(2, narr["n_comptes"].max())), 2 if
                            narr["n_comptes"].max() >= 2 else 1)
    shown = narr[narr["n_comptes"] >= min_comptes]
    event = st.dataframe(
        shown, hide_index=True, width="stretch", height=320, on_select="rerun", selection_mode="single-row",
        key="narr_table",
        column_order=["mots_cles", "n_comptes", "n_posts", "n_communautes", "debut", "duree_de_vie_h",
                      "t50_adoption_h", "derive", "portee_vues"],
        column_config={
            "mots_cles": st.column_config.TextColumn("Mots-clés", width="large"),
            "n_comptes": "Comptes", "n_posts": "Posts", "n_communautes": "Communautés",
            "debut": st.column_config.DatetimeColumn("Début (UTC)", format="DD/MM/YY"),
            "duree_de_vie_h": st.column_config.NumberColumn("Durée de vie (h)", format="%.0f"),
            "t50_adoption_h": st.column_config.NumberColumn("Adoption 50 % (h)", format="%.0f"),
            "derive": st.column_config.NumberColumn("Dérive", format="%.2f"),
            "portee_vues": st.column_config.NumberColumn("Portée (vues)", format="localized"),
        })
    rows = event.selection.rows
    if not rows:
        st.caption("Cliquer sur un narratif pour voir son adoption dans le temps.")
        return
    nid = shown.iloc[rows[0]]["narratif_id"]
    posts = narrative_posts(B, nid)
    st.subheader(f"Adoption du narratif {nid}")
    st.altair_chart(charts.narrative_timeline(posts, MODE), width="stretch")
    st.dataframe(posts, hide_index=True, width="stretch", column_config=POST_COLUMNS)


def page_labels():
    st.header("Étiquetage")
    st.caption("Étiqueter des posts à la main pour vérifier que les scores mesurent bien ce qu'ils prétendent. "
               "Les scores sont masqués pendant l'étiquetage pour ne pas influencer le jugement. "
               "Objectif : environ 100 posts.")
    store = Store(B.label_path)
    try:
        labels = store.labels()
        done = labels["post_id"].nunique() if not labels.empty else 0
        st.progress(min(done / 100, 1.0), text=f"{done} posts étiquetés")
        order = st.radio("Ordre", ["aleatoire", "contraste"], horizontal=True,
                         format_func={"aleatoire": "Aléatoire", "contraste": "Contrastes (extrêmes d'abord)"}.get)
        skipped = st.session_state.setdefault("skipped", set())
        queue = [p for p in labeling_queue(B, labels, order) if p not in skipped]
        if not queue:
            st.success("Tous les posts sont étiquetés.")
        else:
            pid = queue[0]
            row = B.results.posts.loc[pid]
            with st.container(border=True):
                st.markdown(f"**{B.handles.get(row['account_id'], row['account_id'])}** · "
                            f"{row['published_at']:%d/%m/%Y %H:%M} UTC · {n(row['dernier_views'])} vues · "
                            f"{n(row['dernier_shares'])} partages")
                if B.urls.get(pid):
                    st.markdown(f"[Ouvrir le post]({B.urls[pid]})")
                st.markdown(f"> {B.dataset.posts.set_index('post_id')['text'].get(pid, '') or '(sans texte)'}")
                with st.form(f"form_{pid}", border=False):
                    answers = {q: st.radio(text, ANSWERS, index=None, horizontal=True, key=f"{pid}_{q}")
                               for q, text in QUESTIONS.items()}
                    c = st.columns([1, 1, 4])
                    save = c[0].form_submit_button("Enregistrer", type="primary")
                    skip = c[1].form_submit_button("Passer")
                if save:
                    if any(v is None for v in answers.values()):
                        st.error("Répondre aux deux questions (ou « incertain »).")
                    else:
                        now = datetime.now(timezone.utc)
                        for q, v in answers.items():
                            store.set_label(pid, q, v, now)
                        st.rerun()
                if skip:
                    skipped.add(pid)
                    st.rerun()

        st.subheader("Calibration")
        cal = calibration(B, labels)
        if cal.empty or cal["auc"].isna().all():
            st.caption("Il faut au moins un « oui » et un « non » par question pour mesurer quoi que ce soit.")
        else:
            st.caption("AUC = probabilité qu'un post étiqueté « oui » ait un score plus élevé qu'un post « non ». "
                       "0,5 = le score ne sépare rien ; au-delà de 0,8 = il sépare bien. "
                       "Peu fiable en dessous de ~20 réponses par classe.")
            pivot = cal.pivot(index="axe", columns="question", values="auc").reindex(
                ["performance", "velocite", "viralite", "conversation", "impact"])
            counts = cal.groupby("question")[["oui", "non"]].first()
            st.dataframe(pivot, width="stretch", column_config={
                q: st.column_config.NumberColumn(
                    f"{q} ({counts.loc[q, 'oui']} oui / {counts.loc[q, 'non']} non)", format="%.2f")
                for q in pivot.columns})
        if not labels.empty:
            st.download_button("Exporter les étiquettes (CSV)", labels.to_csv(index=False).encode(),
                               "etiquettes.csv", "text/csv")
    finally:
        store.close()


PAGES = [(page_overview, "Vue d'ensemble", ":material/dashboard:", "vue"),
         (page_posts, "Posts", ":material/movie:", "posts"),
         (page_accounts, "Comptes", ":material/group:", "comptes"),
         (page_narratives, "Narratifs", ":material/forum:", "narratifs"),
         (page_labels, "Étiquetage", ":material/label:", "etiquetage")]
st.navigation([st.Page(f, title=t, icon=i, url_path=u, default=(u == ARGS.page)) for f, t, i, u in PAGES]).run()
