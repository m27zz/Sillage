"""Paramètres du moteur. Toutes les valeurs par défaut sont des choix défendables, à recalibrer sur données réelles."""

from dataclasses import dataclass, field

AGES_H: tuple[int, ...] = (1, 3, 6, 24, 72, 168)
METRICS: tuple[str, ...] = ("views", "likes", "comments", "shares", "saves")


@dataclass
class Config:
    # Âges standards (heures) auxquels chaque post est ramené.
    ages_h: tuple[int, ...] = AGES_H
    final_age_h: int = 168
    # Tolérance (relative) pour accepter un âge cible juste hors de la plage des snapshots.
    age_tolerance: float = 0.10
    # Post collecté après coup (1er relevé > âge final) : utiliser ce relevé comme valeur à l'âge final.
    backfill_as_final: bool = True

    # Référence : N derniers posts du compte, même format si possible.
    ref_size: int = 30
    ref_min: int = 5
    ref_min_values: int = 3  # nb minimal de valeurs de référence pour calculer un score
    scale_prior_weight: float = 10.0  # poids (en posts) de l'échelle a priori du corpus

    # Lissage bayésien.
    er_prior_weight: float = 500.0     # poids du prior (en vues) pour le taux d'engagement
    rate_prior_weight: float = 1000.0  # idem pour partages / conversation

    # Pondération par rareté : valeurs de repli et bornes.
    default_weights: dict = field(default_factory=lambda: {"comments": 3.0, "shares": 5.0, "saves": 5.0})
    weight_bounds: tuple[float, float] = (1.0, 100.0)

    # Vélocité / prédiction.
    velocity_age_h: int = 1
    early_age_h: int = 3
    tail_base_age_h: int = 24  # traîne = V(final) / V(tail_base)
    max_first_snapshot_h: float = 6.0  # au-delà, pas de demi-vie calculable

    # Influence.
    influence_window_days: int = 90
    initiator_quantile: float = 0.05
    initiator_min_adopters: int = 3

    # Narratifs / impact informationnel.
    # Seuil de similarité : None = celui de l'embedder (attribut `threshold`), 0.8 pour un embedder qui n'en a pas.
    narrative_threshold: float | None = None
    impact_tau_h: float = 48.0
    impact_edge_bonus: float = 3.0
    descendant_min_sim: float = 0.5

    # Hashtags (narratifs déclarés par les créateurs).
    hashtag_generic_share: float = 0.5           # présent chez ≥ 50 % des comptes (panel ≥ 10 comptes) -> générique
    hashtag_generic_extra: tuple[str, ...] = ()  # à traiter comme génériques en plus de la liste connue
    hashtag_family_prefix: int = 7               # mêmes 7 premières lettres -> même famille (#balanceton…)
    hashtag_family_min_root: int = 5             # hashtag d'au moins 5 lettres au début d'un autre (#metoo…)
    hashtag_censor_days: float = 7.0             # apparu dans les 7 premiers jours de la collecte -> déjà présent
    hashtag_dead_h: float = 168.0                # inutilisé depuis 7 j -> éteint ; apparu depuis < 7 j -> émergent
    hashtag_trend_window_h: float = 72.0         # croissance / déclin : 72 dernières heures face aux 72 précédentes
    hashtag_stuffing: int = 8                    # drapeau « bourrage de hashtags » à partir de 8

    # Communautés.
    min_shared_commenters: int = 2
    seed: int = 0

    # Drapeaux.
    suspect_threshold: float = 0.30
    long_tail_threshold: float = 2.0
    cascade_multi_min_communities: int = 3

    def __post_init__(self):
        special = {"final_age_h": self.final_age_h, "velocity_age_h": self.velocity_age_h,
                   "early_age_h": self.early_age_h, "tail_base_age_h": self.tail_base_age_h}
        missing = {k: v for k, v in special.items() if v not in self.ages_h}
        if missing:
            raise ValueError(f"ces âges doivent faire partie de ages_h={self.ages_h} : {missing}")
