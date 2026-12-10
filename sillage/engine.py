"""Orchestration : Dataset -> Results."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import METRICS, Config
from .conversation import Classifier, conversation, heuristic_classifier, label_comments
from .influence import influence
from .narratives import ClaimExtractor, Embedder, narratives
from .performance import performance, rarity_weights, reference_sets
from .preprocess import interpolate_at_ages, latest_values, snapshot_ages, wide
from .schema import Dataset
from .stats import pct_rank
from .velocity import velocity
from .virality import account_communities, build_forest, virality

PROFILE_AXES = {
    "performance": "z",
    "velocite": None,  # rempli dynamiquement : velocite_{velocity_age_h}h
    "viralite": "score_viralite",
    "conversation": "score_conversation",
    "impact": "impact",
}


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
        weights = rarity_weights(latest, cfg)
        perf = performance(posts, accounts, latest, views_wide, refs, modes, weights, cfg)
        vel = velocity(posts["post_id"], s, views_wide, perf, refs, cfg)

        communities = account_communities(accounts, posts, ds.edges, ds.comments, cfg)
        forest = build_forest(posts, ds.edges)
        platform_of = accounts.set_index("account_id")["platform"]
        vir = virality(posts, latest, forest, communities, cfg, platform_of)

        labeled = label_comments(ds.comments, posts, accounts, self.classifier)
        conv = conversation(labeled, posts, latest, cfg)

        narr, post_narr, impact = narratives(posts, latest, communities, forest, cfg,
                                             self.claim_extractor, self.embedder)
        main_narr = (post_narr.sort_values("similarite", ascending=False)
                     .drop_duplicates("post_id").set_index("post_id")["narratif_id"])

        base = posts.set_index("post_id")[["account_id", "published_at", "format"]]
        table = (base.join(latest.add_prefix("dernier_"))
                 .join(perf).join(vel).join(vir).join(conv)
                 .join(main_narr).join(impact))
        table["communaute"] = table["account_id"].map(communities)

        accounts_out = influence(accounts, posts, table, forest, post_narr, cfg)
        accounts_out["communaute"] = communities

        return Results(table, self._profile(table), accounts_out, narr, post_narr, labeled, at_age, weights, cfg,
                       ds.warnings)

    def _profile(self, t: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        axes = dict(PROFILE_AXES, velocite=f"velocite_{cfg.velocity_age_h}h")
        prof = pd.DataFrame(index=t.index)
        prof["account_id"] = t["account_id"]
        for name, col in axes.items():
            prof[name] = pct_rank(t[col]) if col in t.columns else np.nan
            if name == "viralite":
                prof[name] = t[col]  # déjà une moyenne de percentiles
        prof["classe_diffusion"] = t["classe_diffusion"]
        prof["suspect"] = t["part_suspect"].fillna(0) >= cfg.suspect_threshold
        prof["longue_traine"] = t["traine"].fillna(0) >= cfg.long_tail_threshold
        prof["surprise"] = t["residu"]
        return prof
