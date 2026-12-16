# DataFlow ML — Application Web de Data Science & Régression Logistique

Application Web interactive construite avec **Python**, **Streamlit**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn** et **Scikit-learn**.

## Fonctionnalités (7 pages)

1. **Accueil** : présentation du projet et accès rapide à l'analyse.
2. **Dashboard** : cartes KPI (observations, variables numériques/catégorielles, valeurs manquantes, doublons) et distribution de la cible.
3. **Exploration** : aperçu CSV, statistiques descriptives, histogrammes, diagrammes en barres, nuages de points, matrice de corrélation (heatmap) et détection des valeurs aberrantes (IQR + boxplot).
4. **Prétraitement** : nettoyage automatique, choix de l'imputation, standardisation, et sélection dynamique des variables `X`.
5. **Modèle** : entraînement exclusif d'une **Régression Logistique** (`LogisticRegression`) dans un `Pipeline` Scikit-learn, affichage des prédictions et probabilités.
6. **Évaluation** : Accuracy, Precision, Recall, F1-score, matrice de confusion, courbe ROC et score AUC.
7. **Prédiction** : formulaire dynamique adapté au CSV importé pour prédire la classe et la probabilité associée.

## Structure du projet

```text
.
├── app.py                              # Application Web Streamlit (7 pages)
├── requirements.txt                    # Dépendances pour Streamlit Community Cloud
├── README.md
├── data/
│   └── abonnes_brut_graine7.csv        # Jeu de données par défaut
├── notebooks/
│   └── analyse.ipynb                   # Notebook Jupyter d'analyse
└── src/
    ├── __init__.py
    ├── web_pipeline.py                 # Pipeline générique CSV + Régression Logistique
    ├── exploration.py
    ├── preprocessing.py
    ├── model.py
    └── evaluation.py
```

## Déploiement sur Streamlit Community Cloud (URL publique)

1. **Créer un dépôt GitHub** et y pousser les fichiers du projet :
   ```bash
   git init
   git add app.py requirements.txt README.md data/ src/
   git commit -m "Application Web Data Science - Régression Logistique"
   git branch -M main
   git remote add origin https://github.com/<votre-utilisateur>/<votre-depot>.git
   git push -u origin main
   ```
2. Se connecter sur [share.streamlit.io](https://share.streamlit.io) avec votre compte GitHub.
3. Cliquer sur **Create app** → sélectionner votre dépôt GitHub, la branche `main`, et le fichier principal `app.py`.
4. Cliquer sur **Deploy!** : Streamlit Community Cloud installera automatiquement `requirements.txt` sur le serveur distant et vous fournira une **URL publique** accessible depuis n'importe quel navigateur.
