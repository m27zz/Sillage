# Sillage

Outil de mesure des posts sur les réseaux sociaux : **performance, vélocité, viralité, conversation, influence et impact informationnel**.

Sillage ne se contente pas de dire si un post a performé. Il mesure si son **message s'est propagé, a été repris et a duré**, quels comptes ont réellement de l'influence, indépendamment de leur nombre d'abonnés, et comment naissent et se déclinent les **hashtags de mouvement** (#balanceton…, #metoo…).

**Sommaire**

1. [Démarrage rapide](#1-démarrage-rapide)
2. [Installation](#2-installation)
3. [Essayer sur la démo](#3-essayer-sur-la-démo)
4. [Choisir les comptes à suivre](#4-choisir-les-comptes-à-suivre)
5. [Collecter les données](#5-collecter-les-données)
6. [Explorer les résultats dans l'interface](#6-explorer-les-résultats-dans-linterface)
7. [Comprendre les scores](#7-comprendre-les-scores)
8. [Valider les scores : l'étiquetage](#8-valider-les-scores--létiquetage)
9. [Exporter en CSV et utiliser en Python](#9-exporter-en-csv-et-utiliser-en-python)
10. [Utiliser ses propres données](#10-utiliser-ses-propres-données)
11. [Référence des commandes](#11-référence-des-commandes)
12. [Dépannage](#12-dépannage)
13. [Fonctionnement du moteur](#13-fonctionnement-du-moteur)

---

## 1. Démarrage rapide

```bash
git clone https://github.com/m27zz/Sillage.git && cd Sillage
python3 -m venv .venv && .venv/bin/pip install -e ".[tiktok,ui]"

printf 'handle\ncompte1\ncompte2\n' > comptes.csv                  # les comptes TikTok à suivre
.venv/bin/python -m sillage collect tick --comptes comptes.csv   # premier passage de collecte
.venv/bin/python -m sillage ui                                   # puis ouvrir http://localhost:8501
```

Ensuite, programmer la collecte toutes les 10 minutes ([section 5.4](#54-automatiser-avec-cron)) : les scores deviennent fiables quand chaque post a été relevé plusieurs fois.

---

## 2. Installation

Il faut **Python 3.11 ou plus récent**. Sous Windows, travailler dans WSL.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[tiktok,ui]"
```

Les dépendances sont découpées en options, à installer selon les besoins :

| Option | Sert à | Installe |
|---|---|---|
| *(aucune)* | le moteur de calcul seul | pandas, numpy, networkx |
| `tiktok` | la collecte sur TikTok | yt-dlp |
| `ui` | l'interface web | streamlit |
| `dev` | lancer les tests | pytest |

Toutes les commandes se lancent **depuis le dossier du projet**, avec `.venv/bin/python -m sillage …`. Pour raccourcir, on peut activer l'environnement une fois par terminal (`source .venv/bin/activate`) puis taper `python -m sillage …`.

---

## 3. Essayer sur la démo

Avant de collecter quoi que ce soit, on peut tout essayer sur un **corpus synthétique** : 40 comptes, environ 1 000 posts, des cascades de reprises, des narratifs et des bots injectés volontairement.

```bash
.venv/bin/python -m sillage ui --demo     # l'interface, sur http://localhost:8501
.venv/bin/python -m sillage demo          # ou : un résumé dans le terminal, et des CSV dans out/demo/
```

Les noms de comptes (`@createur12`) et les textes (mots inventés) sont factices. La démo sert à prendre l'outil en main et à vérifier que le moteur retrouve ce qui a été injecté.

---

## 4. Choisir les comptes à suivre

La liste des comptes est un simple fichier CSV, par exemple `comptes.csv` à la racine du projet :

```csv
handle,community,niche
compte_info_1,info,actu
compte_info_2,info,actu
compte_humour_1,divertissement,humour
```

| Colonne | Obligatoire | Rôle |
|---|---|---|
| `handle` | oui | le pseudo TikTok, tel qu'il apparaît dans l'URL `tiktok.com/@pseudo`. Le `@` est facultatif et les majuscules sont ignorées. |
| `community` | non | un groupe de comptes proches (même audience, même camp). Sert à savoir si une reprise **sort de sa communauté** : c'est ce qui distingue une cascade `cascade_multi`. |
| `niche` | non | le secteur ou le thème. Sert à classer un post face aux autres posts de sa niche (`pct_niche`). |

Format minimal accepté : un pseudo par ligne, sans en-tête. Les lignes qui commencent par `#` sont ignorées, ce qui permet de mettre un compte en pause sans le supprimer.

**Bien choisir ses comptes**

- **Suivre un écosystème, pas des comptes isolés.** La viralité, les narratifs et l'influence se mesurent par les **reprises entre comptes suivis**. Dix comptes d'un même sujet en disent plus que dix comptes sans rapport.
- **Mélanger les tailles.** L'écart influence − audience n'a de sens que si on compare des petits et des gros comptes.
- **Prévoir au moins 5 posts par compte.** En dessous, le compte n'a pas assez d'historique pour servir de référence, et ses posts n'ont pas de score de performance.

**Ajouter ou retirer un compte** : modifier le CSV, c'est tout. Un compte ajouté est pris au passage suivant, avec 60 jours d'historique. Un compte retiré n'est plus interrogé, mais ses données restent dans la base.

---

## 5. Collecter les données

### 5.1 Premier passage

```bash
.venv/bin/python -m sillage collect tick --comptes comptes.csv
```

Un « passage » (*tick*) interroge chaque compte **dont c'est le tour**. Il enregistre les nouveaux posts et les compteurs des posts récents : vues, likes, commentaires, partages, enregistrements. Au premier passage sur un compte, Sillage récupère aussi **60 jours d'historique**, avec un seul relevé par post.

Les données vont dans une base SQLite, `data/sillage.db`. Les relevés s'accumulent et ne sont jamais écrasés. Pour utiliser une autre base : `--db chemin/vers/base.db`, à passer aussi aux commandes `status`, `run` et `ui`.

### 5.2 Vérifier l'état de la collecte

```bash
.venv/bin/python -m sillage collect status
```

Cette commande affiche :
- le nombre de comptes, de posts et de relevés ;
- pour chaque compte : abonnés, date du dernier passage et **dernière erreur**, s'il y en a eu une (compte introuvable, blocage temporaire…).

La même information est dans l'interface, page **Vue d'ensemble**.

### 5.3 Pourquoi plusieurs relevés par post

Sillage compare chaque post **à âge égal** : ses vues à 1h, 3h, 6h, 24h, 72h et 7 jours face à celles des posts habituels du compte au même âge. Il faut donc relever chaque post plusieurs fois après sa publication.

| Règle | Valeur |
|---|---|
| Âges visés | juste après 1h, 3h, 6h, 24h, 72h, 7j et 14j |
| Fréquence d'interrogation d'un compte | toutes les **15 min** s'il a un post de moins de 7h, sinon toutes les **60 min** |
| Arrêt du suivi d'un post | après 15 jours |
| Abonnés | rafraîchis une fois par jour, avec historique |
| Pause entre deux comptes | 3 s (`--pause`) |

Une seule requête par compte suffit : la liste des vidéos contient déjà tous les compteurs.

Conséquence : **le relevé à 1h n'existe que pour les posts découverts dans l'heure**, d'où l'intérêt d'un passage toutes les 10 minutes. Les posts de l'historique (collectés après coup) ont seulement une valeur finale estimée : ils sont marqués `valeur_finale_approx` et n'ont pas de vélocité.

### 5.4 Automatiser avec cron

Ouvrir la table cron avec `crontab -e` et ajouter (en remplaçant le chemin) :

```
*/10 * * * * cd /chemin/vers/Sillage && .venv/bin/python -m sillage collect tick --comptes comptes.csv >> data/collecte.log 2>&1
```

Un passage toutes les 10 minutes n'interroge que les comptes dont c'est le tour : la plupart des passages ne font presque rien. Pour suivre ce qui se passe : `tail -f data/collecte.log`.

> **WSL** : le service cron n'est pas démarré par défaut. Le lancer avec `sudo service cron start`. Il s'arrête quand WSL s'éteint, donc la machine doit rester allumée pour que la collecte continue.

### 5.5 Collecter avec un compte connecté (facultatif)

Sans connexion, la collecte fonctionne pour les comptes publics. Avec un compte connecté, elle est plus robuste :

1. Se connecter à TikTok dans son navigateur.
2. Exporter les cookies au format **Netscape** (`cookies.txt`) avec une extension d'export de cookies.
3. Ajouter `--cookies cookies.txt` à la commande `collect tick` (et dans la ligne cron).

Le fichier `cookies*.txt` est ignoré par git. **Ne jamais le partager** : il donne accès au compte.

### 5.6 Ce qui n'est pas encore collecté

- **Les commentaires** et **les reprises** (stitch, duo) sur TikTok : les axes **conversation** et **viralité** restent donc vides sur données réelles pour l'instant.
- TikTok arrondit les grands compteurs (précision d'environ 0,1 %).
- Toutes les vidéos ont le format `video` : la liste ne distingue pas les diaporamas de façon fiable.

---

## 6. Explorer les résultats dans l'interface

```bash
.venv/bin/python -m sillage ui                # base data/sillage.db (sinon, la démo)
.venv/bin/python -m sillage ui --demo         # corpus synthétique
.venv/bin/python -m sillage ui --port 8502    # autre port
```

Ouvrir **http://localhost:8501** dans le navigateur. `Ctrl+C` dans le terminal arrête l'interface.

Dans la barre latérale, on choisit les **données** (base de collecte ou démo). Les scores sont calculés à l'ouverture, puis **recalculés automatiquement** quand la base change. Le bouton **Recalculer les scores** force le recalcul.

### Vue d'ensemble
- Volumes : comptes, posts, relevés, narratifs, posts à engagement suspect.
- **Poids d'engagement** : combien vaut un commentaire, un partage ou un enregistrement par rapport à un like dans ce corpus (voir [section 7](#7-comprendre-les-scores)).
- **État de la collecte** (base seulement) : abonnés, dernier passage et dernière erreur par compte, nombre de relevés par jour. Une journée creuse signale une collecte interrompue.

### Posts
- Le tableau liste tous les posts avec leurs 5 scores, de 0 à 100. Cliquer sur un en-tête de colonne pour trier, par exemple sur **Perf.** pour voir les posts les plus au-dessus de leur habitude.
- **Filtres** : compte, classe de diffusion, drapeaux (engagement suspect, longue traîne, bourrage de hashtags), recherche dans le texte (hashtags compris).
- **Cliquer sur une ligne** ouvre le détail du post :
  - les compteurs actuels et les drapeaux ;
  - le **profil** : les 5 scores en barres ;
  - la **courbe à âge égal** : les vues du post (en bleu) face à la médiane des posts de référence du compte (en pointillés), avec en gris la zone où se situe la moitié de ses posts habituels. Une courbe bleue au-dessus de la bande signale un post au-dessus de l'habitude du compte ;
  - la **cascade de reprises**, s'il y en a, et les commentaires collectés.
- Le lien **ouvrir** mène au post sur la plateforme.

### Comptes
- Nuage de points **influence × abonnés** :
  - à droite, beaucoup d'abonnés ; en haut, beaucoup d'influence réelle ;
  - **bleu** : plus influent que son audience ne le laisse croire (sous-coté) ;
  - **rouge** : moins influent que son audience (surcoté).
- Le tableau détaille ce qui compose l'influence de chaque compte : constance, reprises déclenchées par post, narratifs lancés.

### Narratifs
Un **narratif** est un message repris par plusieurs comptes. La page en montre deux sortes, dans trois onglets.

**Hashtags** : les narratifs que les créateurs nomment eux-mêmes (#balancetonporc, #metoo…).
- Les hashtags génériques (#fyp, #pourtoi…) sont masqués par défaut : ils ne disent rien du sujet.
- Le curseur **Comptes minimum** masque les hashtags d'un seul compte.
- Colonnes :
  - **phase** (émergent, en croissance, stable, en déclin, éteint) ;
  - nombre de comptes et de communautés ;
  - **premier compte** du panel à l'avoir utilisé, et la case **déjà présent** quand il circulait dès le début de la collecte : dans ce cas, le premier compte observé ne l'a pas forcément lancé ;
  - début, **pic** (le jour où il a été le plus utilisé), durée de vie, délai pour que la moitié des comptes l'adoptent ;
  - portée en vues, **dérive**, famille, et les narratifs détectés dans le texte de ses posts.
- **Cliquer sur un hashtag** affiche son adoption dans le temps : une ligne par compte, un point par post (taille = vues). On voit qui l'a lancé et dans quel ordre les autres l'ont repris.

**Familles de hashtags** : les variantes d'un même modèle (#balancetonporc → #balancetonbar) ou d'une même racine (#metoo → #metooinceste).
- **Lanceurs** : nombre de comptes différents ayant lancé une variante. Plus il est élevé, plus le modèle est repris et décliné par d'autres.
- **Cliquer sur une famille** affiche les variantes dans l'ordre où elles sont apparues.

**Détectés dans le texte** : les narratifs repérés automatiquement quand un même message circule, avec ou sans hashtag commun.
- Colonnes : nombre de comptes et de communautés, durée de vie, délai d'adoption, dérive, portée en vues.
- **Cliquer sur un narratif** affiche son adoption dans le temps, comme pour un hashtag.

### Étiquetage
Voir [section 8](#8-valider-les-scores--létiquetage).

---

## 7. Comprendre les scores

### Le profil d'un post : 5 axes

Chaque score est un **percentile de 0 à 100 dans le corpus**. 90 veut dire « mieux que 90 % des posts ». Il n'y a pas de score unique : un post peut très bien performer sans se propager, ou l'inverse.

| Axe | Question | Calcul en une phrase |
|---|---|---|
| **Performance** | Ce post a-t-il fait mieux que d'habitude pour ce compte ? | Vues comparées à âge égal aux 30 derniers posts du compte (z robuste). |
| **Vélocité** | Est-il parti vite ? | Vues à 1h rapportées à la médiane du compte à 1h. |
| **Viralité** | S'est-il propagé au-delà du compte ? | Taille et forme de la cascade de reprises, nombre de communautés touchées. |
| **Conversation** | A-t-il fait parler, et pas seulement liker ? | Volume, diversité et profondeur des commentaires, hors bruit et bots. |
| **Impact** | Son message a-t-il été repris ensuite ? | Posts ultérieurs qui reprennent le même narratif, pondérés par leur proximité, leur délai et leurs vues. |

Pour lire un post, il faut regarder **la combinaison** des axes :
- **performance haute, viralité basse** : un bon post auprès de sa propre audience, qui ne sort pas ;
- **viralité haute, performance moyenne** : un post moyen en vues mais très repris, souvent plus important qu'il n'y paraît ;
- **impact haut** : le message a lancé ou porté un narratif.

### Les drapeaux

| Drapeau | Signification |
|---|---|
| **Engagement suspect** | Au moins 30 % de commentaires suspects : bots, mêmes messages copiés sur plusieurs posts. |
| **Longue traîne** | Le post a au moins doublé ses vues entre 24h et 7 jours : il continue de vivre, sans doute grâce à la recherche ou à des reprises tardives. |
| **Surprise** | Écart entre les vues à 7j et la prédiction faite à 3h. Très positif : quelque chose a relancé le post après coup. |
| **Valeur finale estimée** | Post collecté après coup (historique) : sa valeur à 7 jours est approximative et il n'a pas de vélocité. |
| **Bourrage de hashtags** | 8 hashtags ou plus : signe de chasse à l'algorithme plutôt que de message. |

### Classe de diffusion

- `aucune` : pas de reprise ;
- `directe` : des reprises, mais toutes en direct depuis le post d'origine ;
- `cascade` : des reprises de reprises, dans une seule communauté ;
- `cascade_multi` : une cascade qui touche au moins 3 communautés. C'est le signe d'une vraie viralité.

### L'influence d'un compte

L'influence se mesure **par l'effet produit**, pas par le nombre d'abonnés :

| Composante | Question |
|---|---|
| **Constance** | Quelle part de ses posts dépasse nettement son habitude ? |
| **Déclenchement** | Combien de reprises un post provoque-t-il en moyenne ? |
| **Portée déclenchée** | Combien de vues ces reprises génèrent-elles ? |
| **Initiateur** | Combien de narratifs a-t-il lancés, hashtags compris ? (colonne « dont hashtags » à part) |
| **Centralité** | Quelle place a-t-il dans le graphe des reprises (PageRank) ? |

Le **score d'influence** (0 à 100) combine ces composantes. L'**écart influence − audience** le compare au rang du compte en nombre d'abonnés : un écart positif signale un compte **sous-coté**, souvent la cible la plus intéressante.

### Les hashtags de mouvement

Un hashtag comme #balancetonporc est un **narratif déclaré** : les créateurs nomment eux-mêmes le message qu'ils reprennent. Sillage le suit donc comme un narratif, avec quelques mesures en plus.

| Mesure | Ce qu'elle dit |
|---|---|
| **Premier compte** | Le premier compte du panel à l'utiliser. C'est le lanceur probable, sauf si le hashtag est **déjà présent** : apparu dans les 7 premiers jours de la collecte, il circulait sans doute avant. |
| **Comptes, communautés** | Jusqu'où il s'est diffusé. Plusieurs communautés touchées veut dire qu'il est sorti de son milieu d'origine. |
| **Adoption 50 %** | Le délai pour que la moitié des comptes qui l'utilisent l'aient adopté : la vitesse de diffusion. |
| **Pic, durée de vie, phase** | Son cycle de vie. **Émergent** : apparu depuis moins de 7 jours. **En croissance**, **stable** ou **en déclin** : plus ou moins utilisé sur les 72 dernières heures que sur les 72 précédentes. **Éteint** : plus utilisé depuis 7 jours. |
| **Dérive** | À quel point le texte des derniers posts s'éloigne de celui des premiers : le message a-t-il changé, ou a-t-il été détourné, en circulant ? |
| **Famille** | Les variantes d'un même modèle. Deux hashtags sont de la même famille s'ils commencent par les mêmes 7 lettres (#balancetonporc, #balancetonbar), ou si l'un est le début de l'autre (#metoo, #metooinceste). C'est un rapprochement par les lettres : il peut réunir à tort #entrepreneur et #entreprise, donc à vérifier à l'œil. |
| **Narratifs liés** | Les narratifs détectés dans le texte de ses posts : le hashtag nomme-t-il un seul message, ou plusieurs ? |

Un hashtag est **générique** s'il fait partie de la liste connue (#fyp, #pourtoi, #viral, #tiktok…) ou s'il est utilisé par au moins la moitié des comptes du panel (à partir de 10 comptes). Les génériques sont exclus des familles et de l'influence. Pour en ajouter : `Config(hashtag_generic_extra=("monhashtag",))`.

Lancer un hashtag repris par au moins 3 autres comptes compte comme **lancer un narratif** dans le score d'influence. Les hashtags génériques ou déjà présents ne comptent pas.

### Les poids d'engagement

Un partage est plus rare qu'un like, donc il pèse plus. Le poids de chaque action vaut `médiane(likes) / médiane(action)`, calculé sur le corpus. Par exemple, « comments ×24,6 » veut dire qu'il y a en médiane 24,6 fois moins de commentaires que de likes : un commentaire vaut donc 24,6 likes dans l'engagement pondéré.

### Limites à garder en tête

- Les seuils ont été calibrés sur des données synthétiques : il faut **les vérifier sur données réelles**, d'où l'étiquetage.
- Un compte avec moins de 5 posts n'a pas de score de performance fiable.
- L'impact est une **corrélation dans le temps**, pas une preuve de causalité : un narratif repris peut l'être pour d'autres raisons.

---

## 8. Valider les scores : l'étiquetage

Un score ne vaut que s'il mesure ce qu'il prétend mesurer. La page **Étiquetage** sert à le vérifier sur ses propres données.

1. Ouvrir la page **Étiquetage**. Les scores sont **masqués** pour ne pas influencer le jugement.
2. Pour chaque post proposé, ouvrir le lien, regarder le post et répondre :
   - *Ce post s'est-il propagé au-delà de son audience habituelle ?*
   - *Son message a-t-il été repris par d'autres comptes ?*

   Réponses possibles : `oui`, `non` ou `incertain`. Les réponses « incertain » sont exclues du calcul.
3. **Enregistrer**, ou **Passer** si le post n'est pas jugeable.
4. Ordre de présentation :
   - **Aléatoire**, pour une évaluation honnête ;
   - **Contrastes**, pour aller plus vite au début : les posts les plus et les moins viraux d'abord.
5. Viser **environ 100 posts**, avec au moins une vingtaine de « oui » et une vingtaine de « non » par question.

Le tableau **Calibration** donne alors, pour chaque score et chaque question, une **AUC** : la probabilité qu'un post étiqueté « oui » ait un score plus élevé qu'un post étiqueté « non ».

| AUC | Lecture |
|---|---|
| 0,5 | le score ne sépare rien (pile ou face) |
| 0,7 | utile, mais bruité |
| 0,8 et plus | le score sépare bien |
| moins de 0,5 | le score mesure l'inverse : il y a un problème |

Les étiquettes sont enregistrées dans la base (table `labels`) et s'exportent en CSV. En mode démo, elles vont dans `out/demo/etiquettes.db`.

---

## 9. Exporter en CSV et utiliser en Python

### En ligne de commande

```bash
.venv/bin/python -m sillage run --db data/sillage.db --out out/run    # depuis la base de collecte
.venv/bin/python -m sillage run mon_dossier/ --out out/run            # depuis des CSV (section 10)
```

La commande affiche un résumé (meilleurs posts, plus fortes cascades, comptes les plus influents, narratifs les plus repris) et écrit dans `out/run/resultats/` :

| Fichier | Contenu |
|---|---|
| `profils.csv` | **le plus utile** : les 5 scores et les drapeaux de chaque post |
| `posts_scores.csv` | tous les indicateurs détaillés par post (z et ratio à chaque âge, engagement, cascade, conversation, narratif…) |
| `influence_comptes.csv` | l'influence de chaque compte et ses composantes |
| `narratifs.csv` | les narratifs détectés et leurs mots-clés |
| `post_narratifs.csv` | le lien entre posts et narratifs |
| `hashtags.csv` | chaque hashtag avec son premier compte, sa diffusion, sa phase, sa famille, sa dérive |
| `familles_hashtags.csv` | les familles de variantes (#balanceton…) |
| `post_hashtags.csv` | le lien entre posts et hashtags |
| `metriques_par_age.csv` | les compteurs de chaque post interpolés à 1h, 3h, 6h, 24h, 72h et 7j |
| `commentaires_etiquetes.csv` | les commentaires avec leur type (question, accord, désaccord, bruit, suspect…) |
| `meta.json` | les poids d'engagement, la configuration utilisée et les avertissements |

Ces fichiers s'ouvrent directement dans Excel ou Google Sheets.

### En Python

```python
from sillage import Config, Dataset, Engine
from sillage.collect import Store

store = Store("data/sillage.db")
ds = store.to_dataset()
store.close()

res = Engine(Config(ref_size=30, final_age_h=168)).run(ds)
print(res.summary())
res.profile.sort_values("viralite", ascending=False).head(10)   # DataFrames pandas
res.save("out/run/resultats")
```

Les réglages (taille de la référence, âges, seuils des drapeaux…) sont dans `sillage/config.py`.

---

## 10. Utiliser ses propres données

Le moteur ne dépend pas de TikTok. On peut lui donner des données d'une autre plateforme, ou d'un export d'outil tiers, sous forme d'un dossier de CSV :

| Fichier | Colonnes (entre crochets : facultatives) |
|---|---|
| `accounts.csv` | account_id, followers, [platform, handle, community, niche] |
| `posts.csv` | post_id, account_id, published_at, [format, text, url, hashtags] |
| `snapshots.csv` | post_id, captured_at, [views, likes, comments, shares, saves] |
| `comments.csv` *(facultatif)* | comment_id, post_id, author, text, [created_at, parent_id] |
| `edges.csv` *(facultatif)* | source_post, target_post, [type, created_at] : `target_post` reprend `source_post` |

- **Dates** : format ISO 8601 (`2026-12-10T14:30:00Z`). Elles sont converties en UTC.
- **Snapshots** : une ligne par relevé. Plus il y a de relevés par post (idéalement à 1h, 3h, 6h, 24h, 72h et 7j), meilleurs sont la vélocité et la comparaison à âge égal. Un seul relevé après 7 jours est accepté, avec une valeur marquée approximative.
- **Edges** : c'est ce qui alimente la viralité et l'influence. Sans eux, ces axes restent vides.
- **Hashtags** : extraits automatiquement du texte. Si la plateforme les fournit à part, les mettre dans la colonne `hashtags` (séparés par des espaces ou des virgules, `#` facultatif). Les majuscules, les accents et les tirets bas sont ignorés pour comparer : #MeToo, #metoo et #Me_Too sont le même hashtag.
- Exemple complet : lancer `python -m sillage demo`, puis regarder `out/demo/donnees/`.

```bash
.venv/bin/python -m sillage run mon_dossier/ --out out/mon_analyse
```

Pour collecter automatiquement une nouvelle plateforme, implémenter l'interface `Source` de `sillage/collect/base.py` (`account`, `recent_posts`, `comments`), sur le modèle de `sillage/collect/tiktok.py`.

---

## 11. Référence des commandes

| Commande | Effet |
|---|---|
| `python -m sillage ui [--db BASE] [--demo] [--port 8501] [--page posts]` | ouvre l'interface |
| `python -m sillage collect tick --comptes CSV [--db BASE] [--cookies FICHIER] [--pause 3]` | un passage de collecte |
| `python -m sillage collect status [--db BASE]` | état de la base et des comptes |
| `python -m sillage run --db BASE [--out DOSSIER]` | calcule les scores sur la base de collecte et exporte en CSV |
| `python -m sillage run DOSSIER_CSV [--out DOSSIER]` | calcule les scores sur des CSV et exporte |
| `python -m sillage demo [--out out/demo] [--seed 7]` | génère le corpus synthétique et calcule ses scores |
| `python -m sillage -v …` | mode verbeux (logs détaillés) |
| `python -m pytest` | lance les tests (option `dev`) |

Par défaut : `--db data/sillage.db`, `--out out/run` pour `run` et `out/demo` pour `demo`. La page d'ouverture de l'interface (`--page`) peut valoir `vue`, `posts`, `comptes`, `narratifs` ou `etiquetage`.

---

## 12. Dépannage

| Problème | Solution |
|---|---|
| `ModuleNotFoundError: yt_dlp` ou `streamlit` | Installer l'option manquante : `.venv/bin/pip install -e ".[tiktok,ui]"`. |
| `collect status` affiche une erreur pour un compte | Vérifier le pseudo dans l'URL TikTok. En cas de blocage temporaire, attendre : le compte sera retenté au passage suivant. Si ça persiste, utiliser `--cookies` ou augmenter `--pause`. |
| L'interface ne propose que la démo | La base n'existe pas encore : lancer un premier `collect tick`, ou passer `--db` avec le bon chemin. |
| Les colonnes vélocité ou performance sont vides | Pas encore assez de relevés : un post a besoin d'un relevé vers 1h pour la vélocité, et un compte de 5 posts pour la performance. Laisser tourner la collecte. |
| Conversation et viralité sont vides sur TikTok | Normal pour l'instant : commentaires et reprises ne sont pas encore collectés ([section 5.6](#56-ce-qui-nest-pas-encore-collecté)). |
| La collecte s'arrête la nuit | Vérifier `data/collecte.log`. Sous WSL, cron s'arrête avec WSL : relancer `sudo service cron start`. |
| L'interface ne reflète pas les dernières données | Cliquer sur **Recalculer les scores** dans la barre latérale. |
| Le port 8501 est déjà pris | `python -m sillage ui --port 8502`. |

---

## 13. Fonctionnement du moteur

### Principes

1. **Comparaison à âge égal** : un post de 3h n'est jamais comparé à un post de 7 jours.
2. **Statistiques robustes en log** : médiane et MAD, avec rétrécissement vers l'échelle du corpus quand l'historique est court.
3. **Tout finit en percentile**, donc tout est comparable d'une plateforme à l'autre.
4. **Pas de score magique** : un profil à 5 axes, plus des drapeaux.
5. **Des poids d'abord défendables** (rareté), qui seront ensuite appris sur les données.

### Modules

| Module | Indicateurs |
|---|---|
| `performance` | engagement pondéré par la rareté (`w_k = médiane(likes)/médiane(k)`), taux d'engagement lissé (bayésien), **z robuste / ratio / percentile à âge égal** par rapport aux N derniers posts du compte (même format) ; la vélocité est `ratio_1h` ; percentile dans la niche |
| `velocity` | vitesse max, demi-vie, traîne (V7j/V24h), **prédiction précoce** de V7j à partir de V3h, et son résidu (« outlier inexpliqué » v0) |
| `virality` | forêt de diffusion, profondeur, amplification, **viralité structurelle** (Goel et al. 2016), communautés touchées et leur entropie, taux de partage lissé, classe `aucune / directe / cascade / cascade_multi` |
| `conversation` | classification des commentaires (interchangeable, ex. un LLM), commentateurs uniques, profondeur des fils, part substantielle, détection de bots |
| `narratives` | extraction des affirmations, embeddings, regroupement en ligne en **narratifs**, adoption, durée de vie, dérive, **impact informationnel** `I_p` |
| `hashtags` | hashtags comme **narratifs déclarés** : premier compte, diffusion, adoption, pic, phase, dérive, **familles de variantes**, détection des génériques, narratifs liés |
| `influence` | constance, déclenchement, portée déclenchée, initiateur de narratifs, PageRank sur le graphe des reprises, **écart influence − audience** |

### Briques interchangeables

```python
Engine(comment_classifier=mon_llm,       # list[str] -> list[label]
       claim_extractor=extraire,         # str -> list[str]
       embedder=modele_semantique)       # list[str] -> matrice normalisée
```

Par défaut : un classifieur heuristique et un TF-IDF haché, sans dépendance. Le seuil de regroupement des narratifs appartient à l'embedder (attribut `threshold` : 0,40 pour le TF-IDF haché, 0,8 par défaut pour un embedder qui n'en déclare pas). `Config.narrative_threshold` le force si besoin.

### Validation

`sillage/synthetic.py` génère un corpus réaliste **avec vérité terrain** : outliers, longue traîne, bots, cascades mono- et multi-communautés, hashtags génériques, de niche et de mouvement (dont deux familles de variantes). Les tests (`python -m pytest`) vérifient que le moteur retrouve :
- les outliers ;
- les cascades et leurs initiateurs ;
- les sujets (pureté > 0,95) ;
- le premier compte de chaque hashtag de mouvement, les familles de variantes et les hashtags génériques ;
- l'engagement suspect (rappel > 0,8, moins de 2 % de faux positifs) ;
- et que la prédiction précoce reste sous ×1,65 d'erreur médiane.

### Limites connues

- Les seuils sont calibrés sur du synthétique : il faudra **les recalibrer sur données réelles** (environ 100 posts étiquetés à la main, [section 8](#8-valider-les-scores--létiquetage)).
- `I_p` est une heuristique temporelle, **pas une mesure causale**.
- Les narratifs mélangent sujet récurrent et message ponctuel : une segmentation en pics est à ajouter.
- Le **premier compte** d'un hashtag est le premier **du panel** : le vrai lanceur peut être un compte qu'on ne suit pas. Suivre largement l'écosystème d'un sujet réduit ce risque.
- Le mode de référence `compte_loo` (comptes avec peu d'historique) utilise des posts postérieurs : à exclure des analyses strictes.
