# Probably Wrong — IA Pau Data Challenge 2026, sujet Alstom

**Où la voie secoue-t-elle le moteur de traction ?** Deux méthodes comparées au tronçon de 20 m : une
étude statistique et un jumeau numérique IA (gradient boosting d'arbres de décision, scikit-learn).

Dépôt privé. Les données Alstom ne sont pas dans le dépôt (`data/`, ignoré par git) : elles sont montées
en lecture seule au moment de l'exécution.

## Démarche

**Pourquoi**

*Le problème.* Un défaut de voie secoue le moteur de traction à chaque passage. Les experts mécaniques veulent savoir où intervenir d'abord ; le service IA, si un modèle embarqué pourrait un jour faire ce tri seul.

*Nos choix.* Comparer chaque moteur à lui-même, à la même vitesse : deux trains, sept capteurs posés à des endroits différents, aucune autre comparaison n'est juste. Valider sur des kilomètres de voie entiers, jamais sur des mesures tirées au hasard.

*Nous.* Notre nom est notre méthode : une alerte est probablement fausse tant qu'elle n'a pas survécu à des tests conçus pour l'éliminer.

**Quoi**

Une carte des zones de voie à inspecter, explicable en une phrase, confirmée par une IA indépendante qui ne voit jamais la position, recalculée en 74 s sur un ordinateur personnel. Compromis assumé : explicabilité, robustesse et coût faible plutôt que le meilleur score brut.

**Comment**

**Observation.** Brut, le V_rms suit la vitesse (corrélation de rang médiane 0,59 sur 7 moteurs) : les tronçons rapides dominent le classement.

**Interprétation.** La vitesse masque les défauts : classements brut et corrigé n'ont qu'un tronçon commun dans leurs 10 premiers.

**Hypothèse.** Une anomalie est un moteur qui vibre plus que lui-même à la même vitesse. Excès E = V_rms mesuré / V_rms attendu par la courbe de vitesse du moteur, puis un score robuste z par tronçon de 20 m.

**Décisions.** Courbe de vitesse plutôt que loi puissance (R² hors bloc 0,25 à 0,87 contre 0,02 à 0,47). Blocs de 1 km, pas de découpage aléatoire. Courbure et distance à l'arrêt retirées du jumeau : avec elles, l'erreur de test monte (35,4 contre 33,1 mg).

**Expérimentation.** Un entonnoir de 4 tests (z > 3 ; au moins 2 moteurs d'accord ; borne basse du bootstrap sur les passages > 3 ; z > 3 par classe de vitesse) : 491 tronçons → 12 → 7 → 6 → 4. En parallèle, un jumeau numérique (arbres de décision boostés, scikit-learn) prédit le V_rms attendu sans connaître la position.

**Résultat.** Les deux méthodes signalent les mêmes 4 zones : 220 m de voie à inspecter sur 10,3 km, des chocs récurrents.

| Zone | Position | Excès E | Passages avec choc | Rang au V_rms brut |
|---|---|---|---|---|
| Z1 | PK 5,40 à 5,46 | ×3,8 | 90 % | 1er |
| Z2 | PK 5,60 à 5,64 | ×2,6 | 100 % | 16e |
| Z3 | PK −2,76 à −2,70 | ×2,6 | 57 % | 22e |
| Z4 | PK −4,60 à −4,54 | ×2,4 | 100 % | 96e |

**Validation.** Le même test appliqué aux tronçons anormalement calmes ne donne aucune alerte, pour tout seuil de 2 à 6. Sans n'importe lequel des 38 passages, au moins 9 des 10 premiers tronçons restent. Sur 2 km jamais vus, le jumeau obtient MAE 33,1 mg, RMSE 47,0 mg, R² 0,89, et rejoint la statistique (Spearman 0,855 ; 8 des 10 premiers en commun). Énergie de la chaîne complète : 1,0 Wh selon CodeCarbon, une estimation logicielle et non une mesure.

**Limites.** Le jumeau ne bat la seule courbe de vitesse que de 3 % en MAE de test (33,1 contre 34,0 mg). Sur le seul sens est, 2 des 10 premiers tronçons restent. Z3 et Z4 ne sont vues que par la seconde campagne : un train, une journée.

**Perspectives.** Plus de passages sur Z3 et Z4, un classement par sens, et le jumeau embarqué comme alerte : 408 ko, 1,4 µs par prédiction.

## La solution

**Ouvrir le support :** double-cliquer sur `presentation/soutenance.html` (aucune connexion requise).
Flèches pour naviguer, `P` pour imprimer. Version PDF : `presentation/soutenance.pdf`.

**Ouvrir le prototype « Rejouer la nuit » :** double-cliquer sur `presentation/demo.html` (un seul fichier,
sans serveur ni réseau). On rejoue un vrai passage de la rame : en 3D, elle avance et tremble selon la vibration
mesurée, une barre par tronçon de 20 m. Quatre étapes s'affichent en direct : 1. mesurer (V<sub>rms</sub>),
2. prédire (le niveau attendu par le jumeau, sans connaître la position), 3. comparer (excès E = mesuré ÷ attendu),
4. décider (une zone n'est retenue que si l'excès revient). Les courbes montrent les mêmes valeurs le long de la
ligne ; chaque zone Z1 à Z4 a sa fiche « pourquoi ».

### Les livrables

| Livrable | Où | Comment le produire |
|---|---|---|
| Prétraitement (CSV bruts → une mesure par moteur × passage × tronçon) | `src/pw/alstom_prep.py` | étape 1 |
| Étude statistique (V_rms, a_peak, D_rel, seuils, classement) | `src/pw/alstom_stats.py` | étape 2 |
| Entraînement et évaluation du modèle IA | `src/pw/alstom_twin.py` | étape 3 |
| Support de soutenance (10 slides) | `presentation/soutenance.html`, `presentation/soutenance.pdf` | étape 4 |
| Notebook de l'étude statistique (formules, tableaux, figures) | `notebooks/analyse_statistique.ipynb` | étape 5 |
| Prototype interactif « Rejouer la nuit » | `presentation/demo.html`, `src/pw/alstom_demo.py` | étape 6 |
| Image Docker | `Dockerfile` | `make docker-build` |

### Reproduire, dans l'ordre

```bash
make setup
# 1. Prétraitement : horloge, GPS, filtre passe-haut 1 Hz, tronçons de 20 m -> data/processed/cells.csv
uv run python -m pw.alstom_prep data/raw/vendredi/csv "data/Data Samedi Matin"
# 2. Méthode statistique -> data/processed/segments_stats.csv + experiments/runs/<id>/artifacts/stats.json
uv run python -m pw.alstom_stats data/processed/cells.csv
# 3. Méthode IA : entraîne le jumeau numérique, validation par blocs de 1 km, test final,
#    MAE / RMSE / R2 -> experiments/runs/<id>/artifacts/twin.json et twin_model.pkl
uv run python -m pw.alstom_twin data/processed/cells.csv
# 4. Support de soutenance, à partir des trois runs
uv run python -m pw.alstom_pitch --prep experiments/runs/20261205-183128-alstom-prep \
    --stats experiments/runs/20261206-012841-alstom-stats \
    --twin experiments/runs/20261205-200903-alstom-twin --out presentation/soutenance.html
# 5. Notebook
uv run --with jupyterlab jupyter lab notebooks/analyse_statistique.ipynb
# 6. Prototype « Rejouer la nuit » -> presentation/demo.html
uv run python -m pw.alstom_demo --stats experiments/runs/20261206-012841-alstom-stats \
    --twin experiments/runs/20261205-200903-alstom-twin --out presentation/demo.html
```

Avec Docker, les données montées en lecture seule :

```bash
docker build -t probably-wrong .
docker run --rm -v "$PWD/data:/app/data:ro" -v "$PWD/experiments:/app/experiments" \
    probably-wrong smoke
```

Chaque commande écrit un run tracé (`experiments/runs/<id>/run.json`) : hypothèse, configuration, empreinte
des données, métriques, temps, mémoire, énergie estimée. Le dépôt garde les trois runs dont viennent tous les
chiffres du support : `20261205-183128-alstom-prep`, `20261206-012841-alstom-stats`, `20261205-200903-alstom-twin`.

### Ce que le sujet demande, et où c'est fait

| Demande du sujet | Code |
|---|---|
| Collecter, combiner, compléter les données | `alstom_prep.py` |
| V_rms, a_peak par tronçon de 20 m, signal prétraité | `alstom_prep.py` |
| Indice D_rel | `alstom_stats.py` (`segment_stats`) |
| Méthode statistique, seuils chocs ponctuels / vibrations récurrentes | `alstom_stats.py` (`classify`, `flag`) |
| Jumeau numérique, sans découpage aléatoire | `alstom_twin.py` |
| MAE, RMSE, R² ; réel vs prédit ; distribution des erreurs ; validation et test séparés | `alstom_twin.py` (`metrics`) |
| Quand l'IA apporte, quand la statistique est plus fiable | `alstom_twin.py` (`compare`, `by_situation`) |
| Carte des zones les plus sollicitées, recommandations | `alstom_pitch.html` |

Règles respectées : gyroscope et thermocouples jamais en entrée de modèle ; aucun modèle entraîné sur des
données externes ; licences OSI seulement (`make licenses`) ; énergie CodeCarbon = estimation logicielle,
pas une mesure.

Vérifier le dépôt : `make setup` puis `make check` (lint, tests, audit des licences, essai à blanc).
Docker n'est nécessaire que pour l'image de livraison.
