# Predicting F1 Pit Stops — Kaggle Playground Series S6E5

[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E5-20BEFF.svg)](https://www.kaggle.com/competitions/playground-series-s6e5)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Pitch métier** : prédire si une voiture de F1 va rentrer au stand au prochain tour (`PitNextLap`, classification binaire, métrique **ROC AUC**), à partir de télémétrie synthétique haute fidélité imitant les comportements réels des écuries (compétition Kaggle *Tabular Playground Series — Season 6, Episode 5*).

## Approche

- Feature engineering métier : usure des pneumatiques, dégradation liée à l'essence, deltas de performance par tour, progression de course.
- Deux modèles de Gradient Boosting entraînés en parallèle sur GPU (quand 2 GPU disponibles) : **CatBoost** (GPU 0) et **XGBoost** (GPU 1).
- Recherche d'hyperparamètres par optimisation bayésienne (**Optuna**, tuning parallèle).
- Validation robuste : **Stratified K-Fold** (5 splits, seed fixe 42) avec prédictions out-of-fold.
- **Blend pondéré** des deux modèles, poids optimisés sur l'OOF.

## Résultats

Run Kaggle du 2026-05-23 (sorties conservées dans le notebook) :

| Modèle | OOF AUC |
|---|---|
| XGBoost (5/5 folds) | **0.9503** |
| CatBoost | échec des folds sur ce run (problème GPU) → blend replié sur XGBoost seul |

Pipeline complet en 5 174 s sur 1 GPU Kaggle (439 140 lignes train, 44 features). Pas de score leaderboard revendiqué ici : seul le score local vérifiable ci-dessus est documenté.

## Version corrigée du pipeline

Le dépôt contient la version corrigée et instrumentée du kernel (`train.py`, **strictement identique à la cellule de code du notebook** `Predicting f1/notebookF1.ipynb` — équivalence vérifiée par comparaison automatique, similarité 1.0000) :

- logging standard (fichier `training_log.txt` + console),
- gestion d'erreurs avec `try/except` et `traceback` à chaque étape,
- sauvegardes intermédiaires (prédictions OOF, artefacts `joblib`),
- monitoring VRAM via `nvidia-smi`.

La variante antérieure sans instrumentation (`kaggle_s6e5_pitstop_fixed.py`, mêmes modèles avec `print` simples) est **remplacée** par `train.py` — une seule version canonique est conservée.

## Données

Les données de la compétition ne sont pas versionnées (trop volumineuses) :

- `train.csv`, `test.csv`, `sample_submission.csv` → [compétition Kaggle Playground S6E5](https://www.kaggle.com/competitions/playground-series-s6e5/data)
- `f1_strategy_dataset_v4.csv` (dataset « original » optionnel) → dataset Kaggle *F1 Strategy Dataset — Pit Stop Prediction*

Attendus dans `data/raw/` en exécution locale (chemins Kaggle `/kaggle/input/...` gérés automatiquement).

## Utilisation

```bash
pip install pandas numpy scikit-learn xgboost catboost optuna joblib

# Données dans data/raw/, puis :
python train.py
```

Sorties dans `output/` : `submission.csv`, artefacts (`best_params.pkl`, `blend_weights.pkl`, `features.pkl`, `cat_cols.pkl`), `training_log.txt`.

Le notebook `Predicting f1/notebookF1.ipynb` contient la même pipeline avec les sorties d'exécution Kaggle conservées.

## Structure

```text
Predicting-F1-Pit-Stops/
  train.py                    # Pipeline corrigé (script autonome)
  Predicting f1/
    notebookF1.ipynb          # Même pipeline, notebook Kaggle avec sorties
  .github/workflows/ci.yml    # Validation notebooks JSON + compilation scripts
```
