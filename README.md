# Prédiction du vainqueur d'un Grand Prix de F1

Modèle de machine learning qui désigne le favori d'un Grand Prix **à partir des seules informations connues avant le départ** : grille, forme récente du pilote et de l'écurie, historique, météo.

**Démo en ligne** : `docs/index.html` (publiable avec GitHub Pages : Settings → Pages → branche `main`, dossier `/docs`).

## Résultats (test sur les 44 Grands Prix 2022-2023, jamais vus à l'entraînement)

| Méthode | Favori vainqueur (top-1) | Vainqueur dans le top 3 |
|---|---|---|
| **Random forest (ce projet)** | **63,6 %** | **88,6 %** |
| Toujours parier sur le poleman | 54,5 % | 84,1 % (top 3 de la grille) |

AUC : 0,962.

## Méthode

1. **Données** : base Ergast de la F1 (résultats, qualifications, pilotes, écuries) et météo des courses 2018-2023.
2. **Pas de fuite d'information** : toutes les variables sont calculées avec ce qui était connu avant la course (historique décalé d'une course). Temps au tour, arrêts au stand et points de la course elle-même sont exclus.
3. **Validation chronologique** : entraînement 2018-2021, test 2022-2023.
4. **Modèle** : `RandomForestClassifier` (400 arbres, classes équilibrées). Une régression logistique sert de version légère au simulateur de la démo.

Variables : position sur la grille et en qualifications, victoires et podiums (carrière et récents), classement et grille moyens sur les 5 dernières courses, points pilote et écurie dans la saison, meilleur résultat de l'écurie sur les 3 dernières courses, victoires sur le circuit, température, humidité, vent, pluie.

## Lancer le projet

```bash
pip install -r requirements.txt
python train.py   # reconstruit data/dataset_avant_course.csv et docs/results.json
```

## Limites et suite

- 44 courses de test, et des saisons très dominées par Red Bull : les chiffres restent indicatifs.
- À venir : saison 2024, explication des prédictions (SHAP), mise en production d'une API de prédiction (FastAPI + Docker).

## Crédits

Projet initié en binôme avec Quentin ([Quentin-Epitech/Data-prediction](https://github.com/Quentin-Epitech/Data-prediction)), première version avec interface Streamlit. Cette version reconstruit le jeu de données sans fuite d'information, ajoute la validation chronologique, la comparaison au poleman et la démo web.

Données : [Ergast F1 dataset](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020).
