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

## Collecte (TikTok)

```bash
.venv/bin/pip install -e ".[tiktok]"
printf 'handle,community,niche\ncompte1,c1,ma_niche\ncompte2,c2,ma_niche\n' > comptes.csv
.venv/bin/python -m sillage collect tick --comptes comptes.csv   # un passage
.venv/bin/python -m sillage collect status                       # état de la base
.venv/bin/python -m sillage run --db data/sillage.db             # moteur sur les données collectées
```

Le principe est de lancer un passage toutes les 10 minutes avec cron. Chaque passage n'interroge que les comptes dont c'est le tour :

```
*/10 * * * * cd /chemin/vers/sillage && .venv/bin/python -m sillage collect tick --comptes comptes.csv >> data/collecte.log 2>&1
```

- **Une requête par compte** : la liste des vidéos contient déjà vues, likes, commentaires, partages et enregistrements.
- **Fréquence** : toutes les 15 min si le compte a un post de moins de 7h, sinon toutes les 60 min. Le relevé à 1h n'est donc garanti que pour les posts découverts à temps.
- **Relevés** : juste après 1h, 3h, 6h, 24h, 72h, 7j et 14j ; plus rien au-delà de 15 jours.
- **1er passage sur un compte** : 60 jours d'historique, un relevé par post (`valeur_finale_approx`).
- **Abonnés** : rafraîchis une fois par jour, avec historique (`follower_history`).
- **Compte connecté** : facultatif, `--cookies cookies.txt` (format Netscape).
- **Base** : SQLite, `data/sillage.db` par défaut ; les relevés s'accumulent et ne sont jamais écrasés.

Pas encore collectés : **les commentaires** et **les reprises** (stitch, duo), d'où les axes conversation et viralité vides sur TikTok pour l'instant. TikTok arrondit les grands compteurs (précision ≈ 0,1 %). Toutes les vidéos ont le format `video` (la liste ne distingue pas les diaporamas de façon fiable).

Pour une nouvelle plateforme : implémenter `sillage/collect/base.py:Source` (`account`, `recent_posts`, `comments`).

## Interface

```bash
.venv/bin/pip install -e ".[ui]"
.venv/bin/python -m sillage ui                  # base de collecte (data/sillage.db), sinon démo
.venv/bin/python -m sillage ui --demo           # corpus synthétique
```

S'ouvre sur http://localhost:8501. Cinq pages :

- **Vue d'ensemble** : volumes, poids d'engagement, état de la collecte par compte, relevés par jour.
- **Posts** : tableau filtrable des scores (percentiles). Cliquer sur un post pour voir son profil, sa courbe de vues à âge égal face aux posts de référence du compte (médiane et quartiles), sa cascade de reprises et ses commentaires.
- **Comptes** : influence face à audience. Bleu = plus influent que son nombre d'abonnés ne le laisse croire.
- **Narratifs** : thèmes détectés, avec leur adoption dans le temps compte par compte.
- **Étiquetage** : étiquetage à l'aveugle (scores masqués), puis calibration. On répond à « s'est-il propagé ? » et « a-t-il été repris ? ». L'AUC dit si chaque score sépare les « oui » des « non ». Les étiquettes vont dans la table `labels` de la base (`out/demo/etiquettes.db` en démo) et s'exportent en CSV.

Les scores sont mis en cache et recalculés automatiquement quand la base change. Le bouton « Recalculer les scores » force le recalcul.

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
