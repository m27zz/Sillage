"""Orchestration : Dataset -> Results."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from .config import METRICS, Config
from .conversation import Classifier, conversation, heuristic_classifier, label_comments
from .hashtags import hashtags
from .influence import influence
from .narratives import ClaimExtractor, Embedder, narratives
from .performance import performance, rarity_weights, ref_positions, reference_sets
from .preprocess import interpolate_at_ages, latest_values, snapshot_ages, wide
from .schema import Dataset
from .stats import pct_rank
from .velocity import velocity
from .virality import account_communities, build_forest, virality

@dataclass
class Results:
    posts: pd.DataFrame          # toutes les métriques par post
    profile: pd.DataFrame        # profil à 5 axes (percentiles corpus) + drapeaux
    accounts: pd.DataFrame       # influence par compte
    narratives: pd.DataFrame     # narratifs détectés
    post_narratives: pd.DataFrame
    comments: pd.DataFrame       # commentaires étiquetés
    at_age: pd.DataFrame         # métriques interpolées aux âges standards
    weights: dict
    config: Config
    warnings: list[str] = field(default_factory=list)
    references: dict = field(default_factory=dict)  # post_id -> ids des posts de référence
    hashtags: pd.DataFrame = field(default_factory=pd.DataFrame)         # hashtags : narratifs déclarés
    hashtag_families: pd.DataFrame = field(default_factory=pd.DataFrame)  # familles de variantes
    post_hashtags: pd.DataFrame = field(default_factory=pd.DataFrame)     # post_id, hashtag

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.posts.to_csv(path / "posts_scores.csv")
        self.profile.to_csv(path / "profils.csv")
        self.accounts.to_csv(path / "influence_comptes.csv")
        self.narratives.to_csv(path / "narratifs.csv", index=False)
        self.post_narratives.to_csv(path / "post_narratifs.csv", index=False)
        self.comments.to_csv(path / "commentaires_etiquetes.csv", index=False)
        self.at_age.to_csv(path / "metriques_par_age.csv", index=False)
        self.hashtags.to_csv(path / "hashtags.csv", index=False)
        self.hashtag_families.to_csv(path / "familles_hashtags.csv", index=False)
        self.post_hashtags.to_csv(path / "post_hashtags.csv", index=False)
        (path / "meta.json").write_text(json.dumps(
            {"poids_engagement": self.weights, "config": asdict(self.config), "avertissements": self.warnings},
            indent=2, ensure_ascii=False, default=str))

    def summary(self, top: int = 5) -> str:
        p, a, n = self.posts, self.accounts, self.narratives
        lines = [f"Corpus : {len(a)} comptes, {len(p)} posts, {len(n)} narratifs",
                 "Poids d'engagement (rareté) : " + ", ".join(f"{k}×{v:.1f}" for k, v in self.weights.items()), ""]

        def block(title, df, cols):
            lines.append(f"── {title}")
            lines.append(df[cols].head(top).to_string(float_format=lambda x: f"{x:,.2f}"))
            lines.append("")

        block("Posts les plus au-dessus de leur habitude (z robuste)",
              p.sort_values("z", ascending=False), ["account_id", "z", "ratio", "age_score_h"])
        block("Plus fortes cascades", p.sort_values(["viralite_structurelle", "n_cascade"], ascending=False),
              ["account_id", "classe_diffusion", "n_cascade", "profondeur", "viralite_structurelle", "n_communautes"])
        block("Impact informationnel", p.sort_values("impact", ascending=False), ["account_id", "narratif_id", "impact"])
        block("Influence (effet produit, pas abonnés)", a,
              ["abonnes", "score_influence", "ecart_influence_audience", "initiateur", "declenchement"])
        block("Narratifs les plus repris", n, ["narratif_id", "n_comptes", "n_communautes", "duree_de_vie_h", "mots_cles"])
        if not self.hashtags.empty:
            h = self.hashtags[~self.hashtags["generique"]]
            block("Hashtags les plus repris (hors génériques)", h,
                  ["forme", "n_comptes", "n_communautes", "premier_compte", "phase", "famille"])
        if not self.hashtag_families.empty:
            block("Familles de hashtags", self.hashtag_families, ["famille", "n_variantes", "lanceurs", "n_comptes",
                                                                  "variantes"])
        flags = self.profile
        lines.append(f"Drapeaux : {int(flags['suspect'].sum())} posts à engagement suspect, "
                     f"{int(flags['longue_traine'].sum())} en longue traîne")
        if self.warnings:
            lines += ["", "Avertissements :", *[f"  - {w}" for w in self.warnings]]
        return "\n".join(lines)


class Engine:
    def __init__(self, config: Config | None = None, comment_classifier: Classifier | None = None,
                 claim_extractor: ClaimExtractor | None = None, embedder: Embedder | None = None):
        self.cfg = config or Config()
        self.classifier = comment_classifier or heuristic_classifier
        self.claim_extractor = claim_extractor
        self.embedder = embedder

    def run(self, dataset: Dataset) -> Results:
        cfg = self.cfg
        ds = dataset.validated()
        posts, accounts = ds.posts, ds.accounts

        s = snapshot_ages(posts, ds.snapshots)
        at_age = interpolate_at_ages(s, cfg.ages_h, METRICS, cfg.age_tolerance, cfg.final_age_h, cfg.backfill_as_final)
        latest = latest_values(s).reindex(posts["post_id"])
        views_wide = wide(at_age, "views")

        refs, modes = reference_sets(posts, cfg)
        ref_pos = ref_positions(views_wide.index, refs)
        weights = rarity_weights(latest, cfg)
        perf = performance(posts, accounts, latest, views_wide, ref_pos, modes, weights, cfg)
        vel = velocity(posts["post_id"], s, views_wide, ref_pos, cfg)

        communities = account_communities(accounts, posts, ds.edges, ds.comments, cfg)
        forest = build_forest(posts, ds.edges)
        platform_of = accounts.set_index("account_id")["platform"]
        vir = virality(posts, latest, forest, communities, cfg, platform_of)

        labeled = label_comments(ds.comments, posts, accounts, self.classifier)
        conv = conversation(labeled, posts, latest, cfg)

        narr, post_narr, narr_by_post = narratives(posts, latest, communities, forest, cfg,
                                                   self.claim_extractor, self.embedder)

        now = pd.concat([posts["published_at"], ds.snapshots["captured_at"]]).max()
        tags, tag_families, post_tags, tags_by_post = hashtags(
            posts, latest, communities, narr_by_post["narratif_id"], cfg, now, self.embedder)

        base = posts.set_index("post_id")[["account_id", "published_at", "format"]]
        # Valeur finale estimée sur un post collecté après coup (1er relevé > âge final).
        base["valeur_finale_approx"] = at_age.groupby("post_id")["approx"].any().reindex(base.index, fill_value=False)
        table = (base.join(latest.add_prefix("dernier_"))
                 .join(perf).join(vel).join(vir).join(conv).join(narr_by_post).join(tags_by_post))
        table["communaute"] = table["account_id"].map(communities)

        # Un hashtag (hors générique, et apparu pendant la collecte) se lance comme un narratif : id « #hashtag ».
        launchable = tags.loc[~tags["generique"] & ~tags["deja_present"], "hashtag"] if len(tags) else []
        launches = pd.concat([post_narr[["post_id", "narratif_id"]],
                              post_tags[post_tags["hashtag"].isin(launchable)]
                              .assign(narratif_id=lambda d: "#" + d["hashtag"])[["post_id", "narratif_id"]]])
        accounts_out = influence(accounts, posts, table, forest, launches, cfg)
        accounts_out["communaute"] = communities

        return Results(table, self._profile(table), accounts_out, narr, post_narr, labeled, at_age, weights, cfg,
                       ds.warnings, refs, tags, tag_families, post_tags)

    def _profile(self, t: pd.DataFrame) -> pd.DataFrame:
        """Profil à 5 axes, chacun en percentile du corpus, plus les drapeaux."""
        cfg = self.cfg
        prof = pd.DataFrame(index=t.index)
        prof["account_id"] = t["account_id"]
        prof["performance"] = pct_rank(t["z"])
        prof["velocite"] = pct_rank(t[f"ratio_{cfg.velocity_age_h}h"])
        prof["viralite"] = pct_rank(t["score_viralite"])
        prof["conversation"] = pct_rank(t["score_conversation"])
        prof["impact"] = pct_rank(t["impact"])
        prof["classe_diffusion"] = t["classe_diffusion"]
        prof["suspect"] = t["part_suspect"].fillna(0) >= cfg.suspect_threshold
        prof["longue_traine"] = t["traine"].fillna(0) >= cfg.long_tail_threshold
        prof["surprise"] = t["residu"]
        prof["bourrage_hashtags"] = t["n_hashtags"] >= cfg.hashtag_stuffing
        return prof
