# Sillage

Moteur de recherche-mesure sur les posts des réseaux sociaux : **performance, vélocité, viralité, conversation, influence et impact informationnel**.

Sillage ne se contente pas de dire si un post a performé : il mesure si son **message s'est propagé, a été repris et a duré**.

## Principes

1. **Comparaison à âge égal** : un post de 3h n'est jamais comparé à un post de 7 jours.
2. **Statistiques robustes en log** (médiane, MAD avec rétrécissement vers l'échelle du corpus).
3. **Tout finit en percentile**, donc c'est comparable d'une plateforme à l'autre.
4. **Pas de score magique** : un profil à 5 axes plus des drapeaux.
5. **Poids d'abord défendables** (rareté), puis appris sur les données.

## Installation

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m sillage demo          # corpus synthétique -> moteur -> résumé
.venv/bin/python -m sillage run DONNEES   # dossier de CSV -> moteur -> résumé
.venv/bin/python -m pytest
```

```python
from sillage import Dataset, Engine
res = Engine().run(Dataset.from_dir("donnees/"))
print(res.summary()); res.save("out/")
```

## Données d'entrée (contrat avec la brique de collecte)

| Fichier | Colonnes (entre crochets : optionnelles) |
|---|---|
| `accounts.csv` | account_id, followers, [platform, handle, community, niche] |
| `posts.csv` | post_id, account_id, published_at, [format, text] |
| `snapshots.csv` | post_id, captured_at, [views, likes, comments, shares, saves] |
| `comments.csv` | comment_id, post_id, author, text, [created_at, parent_id] |
| `edges.csv` | source_post, target_post, [type, created_at] : target reprend source |

**Relever plusieurs fois chaque post** (≈1h, 3h, 6h, 24h, 72h, 7j) : c'est ce qui rend possibles la vélocité et la comparaison à âge égal. Un post collecté après coup (un seul relevé après 7 jours) est accepté, avec la colonne `valeur_finale_approx` à vrai.

## Ce que calcule le moteur

| Module | Indicateurs |
|---|---|
| `performance` | engagement pondéré par la rareté (`w_k = médiane(likes)/médiane(k)`), taux d'engagement lissé (bayésien), **z robuste / ratio / percentile à âge égal** par rapport aux N derniers posts du compte (même format) ; la vélocité est `ratio_1h` ; percentile dans la niche |
| `velocity` | vitesse max, demi-vie, traîne (V7j/V24h), **prédiction précoce** de V7j à partir de V3h, et son résidu (« outlier inexpliqué » v0) |
| `virality` | forêt de diffusion, profondeur, amplification, **viralité structurelle** (Goel et al. 2016), communautés touchées et leur entropie, taux de partage lissé, classe `aucune / directe / cascade / cascade_multi` |
| `conversation` | classification des commentaires (interchangeable, ex. un LLM), commentateurs uniques, profondeur des fils, part substantielle, détection de bots |
| `narratives` | extraction des affirmations, embeddings, regroupement en ligne en **narratifs**, adoption, durée de vie, dérive, **impact informationnel** `I_p` |
| `influence` | constance, déclenchement, portée déclenchée, initiateur de narratifs, PageRank sur le graphe des reprises, **écart influence − audience** |

Le profil par post (`profils.csv`) contient : `performance, velocite, viralite, conversation, impact` (percentiles), plus `classe_diffusion`, `suspect`, `longue_traine` et `surprise`.

## Briques interchangeables

```python
Engine(comment_classifier=mon_llm,       # list[str] -> list[label]
       claim_extractor=extraire,         # str -> list[str]
       embedder=modele_semantique)       # list[str] -> matrice normalisée
```

Par défaut : un classifieur heuristique et un TF-IDF haché, sans dépendance. Le seuil de regroupement des narratifs appartient à l'embedder (attribut `threshold` : 0,40 pour le TF-IDF haché, 0,8 par défaut pour un embedder qui n'en déclare pas). `Config.narrative_threshold` le force si besoin.

## Validation

`sillage/synthetic.py` génère un corpus réaliste **avec vérité terrain** (outliers, longue traîne, bots, cascades mono- et multi-communautés). Les tests vérifient que le moteur retrouve :
- les outliers ;
- les cascades et leurs initiateurs ;
- les sujets (pureté > 0,95) ;
- l'engagement suspect (rappel > 0,8, moins de 2 % de faux positifs) ;
- et que la prédiction précoce reste sous ×1,65 d'erreur médiane.

## Limites connues

- Les seuils sont calibrés sur du synthétique : il faudra **les recalibrer sur données réelles** (100 posts étiquetés à la main).
- `I_p` est une heuristique temporelle, **pas une mesure causale**.
- Les narratifs mélangent sujet récurrent et message ponctuel : une segmentation en pics est à ajouter.
- Le mode de référence `compte_loo` (comptes avec peu d'historique) utilise des posts postérieurs : à exclure des analyses strictes.
