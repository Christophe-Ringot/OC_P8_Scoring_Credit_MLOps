# Prêt à dépenser : mise en production et suivi d'un modèle de scoring

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.9-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-0.4-ED0500)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![CI/CD](https://github.com/Christophe-Ringot/OC_P8_Scoring_Credit_MLOps/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Christophe-Ringot/OC_P8_Scoring_Credit_MLOps/actions/workflows/ci-cd.yml)

Passage en production d'un modèle qui **estime le risque de défaut de paiement d'un
client**. Le projet couvre l'exposition du modèle par une API REST, l'enregistrement
de chaque prédiction, un tableau de bord de suivi, la **détection de dérive des
données**, la conteneurisation et un pipeline CI/CD.

> Projet 8 de la formation **AI Engineer** d'OpenClassrooms : « Confirmez vos
> compétences en MLOps (partie 2/2) ».
> Le scénario (société financière Prêt à dépenser) est pédagogique.

Ce projet prolonge le
[projet 6](https://github.com/Christophe-Ringot/OC_P6_Scoring_Credit_MLflow), où le modèle
a été construit et comparé.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Architecture](#architecture)
- [API](#api)
- [Suivi en production](#suivi-en-production)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Tests et CI/CD](#tests-et-cicd)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Le modèle de scoring de Prêt à dépenser est prêt et le département « Crédit Express »
veut l'utiliser en quasi temps réel. Quatre besoins en découlent :

1. **une API** qui reçoit les données d'un client et renvoie un score ;
2. **un déploiement reproductible**, avec des conteneurs et un pipeline automatisé ;
3. **une trace de chaque prédiction**, pour contrôler l'usage et les erreurs ;
4. **une surveillance dans le temps**, car un modèle se dégrade quand les clients ne
   ressemblent plus à ceux de son entraînement.

Les données sont celles de la compétition Kaggle
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).

## Résultats

### Modèles entraînés

Moyennes en validation croisée à 5 plis, sur 307 511 clients dont 8,1 % en défaut :

| Modèle                | AUC-ROC           | Rappel    | Précision |
| --------------------- | ----------------- | --------- | --------- |
| Régression logistique | 0,647 ± 0,003     | 0,560     | 0,125     |
| XGBoost               | 0,777 ± 0,004     | 0,671     | 0,186     |
| LightGBM              | 0,778 ± 0,004     | 0,690     | 0,181     |
| **XGBoost optimisé**  | **0,781 ± 0,003** | **0,678** | **0,189** |

La méthode et le coût métier sont détaillés dans le projet 6.

### Dérive des données

La production est simulée par le jeu de test Kaggle. 10 000 clients y sont comparés à
10 000 clients d'entraînement, avec une alerte quand la moyenne s'écarte de plus de
10 % :

| Variable                    | Écart de la moyenne | Alerte  |
| --------------------------- | ------------------- | ------- |
| Prix du bien financé        | 14,4 %              | **oui** |
| Montant du crédit           | 14,1 %              | **oui** |
| Annuité                     | 8,3 %               | non     |
| Ancienneté dans l'emploi    | 7,1 %               | non     |
| Score externe 3             | 2,3 %               | non     |
| Revenu, âge, autres scores  | moins de 1 %        | non     |

![Distributions comparées des variables numériques](docs/images/drift_variables_numeriques.png)

- **Les nouveaux clients demandent des crédits plus petits**, pour des biens moins
  chers.
- **Les crédits renouvelables disparaissent presque** : ils passent de 9,4 % à 0,7 %
  des demandes.
- **Le profil des clients reste stable** : âge, genre, niveau d'études et possession
  d'un logement ou d'une voiture bougent peu.

À surveiller en priorité : les montants et le type de contrat, avec un réentraînement
si l'écart se confirme.

<details>
<summary>Répartition des variables catégorielles</summary>

![Répartition comparée des variables catégorielles](docs/images/drift_variables_categorielles.png)

</details>

### Temps de réponse enregistrés

La base `logs.db` contient 55 requêtes de test, faites en local de mars à avril 2026 :

| Indicateur                   | Valeur              |
| ---------------------------- | ------------------- |
| Requêtes réussies            | 39 sur 55           |
| Temps de traitement médian   | 0,8 ms              |
| Temps de traitement maximal  | 188 ms              |

Les 16 échecs sont conservés avec leur message d'erreur : ils ont servi à corriger
l'API pendant la mise au point. Ces temps sont mesurés dans l'API, sans le réseau.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|variables du client| A[API FastAPI]
    M[(Modèle MLflow)] -->|chargé au démarrage| A
    A -->|score et décision| C
    A -->|chaque prédiction| L[(SQLite<br/>logs.db)]
    L --> D[Dashboard Streamlit]
    L --> E[Détection de dérive]
    R[(Données<br/>de référence)] --> E
    G[GitHub Actions] -->|tests puis build| H[Images Docker Hub]
```

- **Le modèle est chargé une seule fois**, au démarrage de l'API, puis réutilisé pour
  toutes les requêtes.
- **Chaque prédiction est enregistrée** : entrées, score, durée, version du modèle et
  erreur éventuelle.
- **Deux conteneurs** partagent la base : l'API et le tableau de bord.

## API

| Méthode | Route                                    | Rôle                                             |
| ------- | ---------------------------------------- | ------------------------------------------------ |
| `POST`  | `/api/v1/predict`                        | renvoie le score de risque et la classe prédite  |
| `GET`   | `/api/v1/stats`                          | statistiques sur les prédictions enregistrées    |
| `GET`   | `/api/v1/model/features`                 | liste des variables attendues par le modèle      |
| `GET`   | `/api/v1/monitoring/drift/summary`       | écarts entre la référence et la production       |
| `POST`  | `/api/v1/monitoring/drift/report`        | génère un rapport Evidently au format HTML       |
| `POST`  | `/api/v1/monitoring/drift/set-reference` | change les données de référence                  |
| `GET`   | `/health`                                | état de l'API et du modèle                       |
| `GET`   | `/docs`                                  | documentation interactive (Swagger)              |

Exemple de requête :

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"AMT_INCOME_TOTAL": 202500, "AMT_CREDIT": 406597.5, "AMT_ANNUITY": 24700.5, "DAYS_BIRTH": -9461, "DAYS_EMPLOYED": -637}}'
```

La réponse contient notamment :

| Champ               | Signification                                          |
| ------------------- | ------------------------------------------------------ |
| `prediction_score`  | probabilité de défaut, de 0 à 1                        |
| `prediction_class`  | 1 si le score atteint le seuil de 0,5 (défaut), sinon 0 |
| `request_id`        | identifiant pour retrouver la requête dans les logs    |
| `inference_time_ms` | durée du calcul par le modèle                          |

## Suivi en production

### Lire le tableau de bord

| Indicateur               | Ce qu'il faut surveiller                                                  |
| ------------------------ | ------------------------------------------------------------------------- |
| Taux d'erreur            | une hausse signale un problème d'API ou un format d'entrée qui a changé   |
| Latence P95              | 95 % des requêtes sont plus rapides ; une hausse annonce une surcharge    |
| Distribution des scores  | un déplacement soudain peut révéler une dérive ou une erreur de données   |
| Répartition des classes  | une part de refus inhabituelle doit être expliquée                        |
| Score moyen dans le temps | une tendance durable invite à vérifier la dérive, puis à réentraîner     |

### Lire la détection de dérive

`/api/v1/monitoring/drift/summary` compare la moyenne de chaque variable à celle des
données de référence et signale les écarts de plus de 10 %. Une alerte n'est pas une
panne : elle indique que les clients changent et que les performances du modèle sont à
revérifier.

## Structure du projet

```
.
├── src/
│   ├── api/                # API FastAPI
│   │   ├── main.py         # application et chargement du modèle
│   │   ├── routers/        # routes de prédiction et de suivi
│   │   ├── models/         # chargement du modèle, schémas de données
│   │   ├── database/       # table des prédictions (SQLAlchemy)
│   │   └── monitoring/     # détection de dérive
│   └── dashboard/          # tableau de bord Streamlit
├── notebooks/
│   ├── main.ipynb                  # préparation des données et entraînement
│   ├── data_drift_analysis.ipynb   # analyse de la dérive
│   └── preprocessing_artifacts/    # encodeurs, imputation, noms des variables
├── scripts/                # lancement, analyse des logs, benchmark, profiling
├── tests/                  # tests unitaires et d'intégration
├── docker/                 # deux Dockerfile et docker-compose.yml
├── reports/                # rapports de dérive et de performance
├── docs/images/            # figures de ce README, issues du notebook de dérive
├── logs.db                 # prédictions enregistrées (SQLite)
└── .github/workflows/      # pipeline CI/CD
```

## Installation

### Prérequis

| Outil                                                    | Version | Utilité                        |
| -------------------------------------------------------- | ------- | ------------------------------ |
| [Python](https://www.python.org/downloads/)              | 3.11    | exécuter le projet             |
| [Docker](https://docs.docker.com/get-docker/)            | récent  | facultatif, lancer en conteneur |
| Compte [Kaggle](https://www.kaggle.com/)                 |         | télécharger les données        |

Les données et le modèle entraîné ne sont pas disponibles dans le dépôt : il faut les
recréer avant de demander une prédiction.

### 1. Cloner le dépôt

Les fichiers CSV suivis par Git LFS ne sont plus sur le serveur. Il faut donc demander
à Git de ne pas les télécharger, sinon le clonage échoue :

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Christophe-Ringot/OC_P8_Scoring_Credit_MLOps.git
cd OC_P8_Scoring_Credit_MLOps
```

Sous PowerShell, exécuter d'abord `$env:GIT_LFS_SKIP_SMUDGE=1`, puis `git clone`.

### 2. Installer les dépendances

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Recréer le modèle

1. Télécharger les données sur
   [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) et les placer dans
   `data/`, à la place des fichiers du même nom.
2. Exécuter `notebooks/main.ipynb` : les modèles sont enregistrés dans
   `notebooks/mlruns/`, où l'API prend le fichier `model.pkl` le plus récent.

## Utilisation

Depuis la racine du projet, lancer l'API :

```bash
python scripts/deployment/start_api.py
```

Puis, dans un autre terminal, le tableau de bord :

```bash
python scripts/deployment/start_dashboard.py
```

Ou les deux avec Docker :

```bash
docker compose -f docker/docker-compose.yml up --build
```

| Service         | Adresse                      |
| --------------- | ---------------------------- |
| API             | `http://localhost:8000/docs` |
| Tableau de bord | `http://localhost:8501`      |

Par défaut, le tableau de bord affiche les dernières 24 heures : choisir « Tout » pour
voir les prédictions déjà enregistrées.

## Tests et CI/CD

```bash
pytest -m "not integration" --cov=src
```

Les 70 tests unitaires couvrent l'API, le chargement du modèle et la détection de
dérive. Quatre tests d'intégration vérifient en plus une API déjà lancée.

Le pipeline GitHub Actions s'exécute à chaque push sur `main` ou `dev` :

1. **Tests** : installation, tests unitaires et couverture d'au moins 60 %.
2. **Build** : sur `main` uniquement et si les tests passent, construction des deux
   images et publication sur Docker Hub.

## Limites

- **Modèle servi** : les métadonnées fournies avec l'API décrivent une régression
  logistique, moins performante que XGBoost. L'API choisit le fichier le plus récent,
  et non une version précise.
- **Variables manquantes** : l'API remplace par 0 toute variable absente, alors que
  l'entraînement utilise la médiane. Un score calculé avec 5 variables sur 184 n'est
  donc pas fiable.
- **Validation partielle** : le type des valeurs est contrôlé, mais pas leur plage. Un
  âge ou un revenu impossible est accepté.
- **Dérive simulée** : elle compare deux jeux Kaggle, pas de vrais clients. Le seuil de
  10 % sur la moyenne est simple, mais ignore les changements de dispersion.
- **Gains d'optimisation à confirmer** : les fichiers `benchmark_*.json` et les
  graphiques associés de `reports/` ne sont pas repris ici, car ils ne peuvent pas être
  rattachés à une mesure reproductible.
- **Pas d'hébergement** : le pipeline publie des images, mais ne déploie pas le service.
- **API non sécurisée** : pas d'authentification, et les données des clients sont
  enregistrées en clair. Un usage réel demanderait un cadre RGPD.

## Pistes d'amélioration

- Servir XGBoost optimisé depuis le registre MLflow, avec une version choisie.
- Intégrer le prétraitement au modèle pour traiter les données manquantes comme à
  l'entraînement.
- Contrôler les plages de valeurs et protéger les routes de l'API.
- Mesurer les performances avant et après optimisation, puis tester ONNX Runtime.
- Utiliser des tests statistiques pour la dérive et envoyer une alerte automatique.
- Déployer les images sur un service cloud et remplacer SQLite par PostgreSQL.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
