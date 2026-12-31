# Titanic Survival Prediction — Scikit-learn ML Pipeline

A beginner-friendly end-to-end machine learning project with an interactive Streamlit dashboard.

## Project objective

Predict whether a passenger survived the Titanic disaster using passenger information such as age, gender, ticket class, fare and family details.

## Features

- Titanic dataset loading (automatic download on first launch)
- Exploratory data analysis and visualizations
- Missing-value imputation
- One-hot encoding of categorical features
- Scaling of numerical features
- Scikit-learn Pipeline with Logistic Regression
- 5-fold cross-validation
- GridSearchCV hyperparameter tuning
- Held-out test evaluation: accuracy, precision, recall, F1-score and confusion matrix
- Interactive passenger prediction interface

## Project workflow

1. Load the Titanic dataset.
2. Explore passenger information and survival patterns.
3. Split the data into training and test sets.
4. Build preprocessing steps inside a Scikit-learn Pipeline.
5. Evaluate the pipeline with 5-fold cross-validation.
6. Tune Logistic Regression hyperparameters with GridSearchCV.
7. Evaluate the selected model on the untouched test set.
8. Use the dashboard to try a passenger profile.

## Run locally (Windows)

Open this repository in VS Code, then run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```
The dataset downloads from the public seaborn-data repository the first time the application runs. An internet connection is needed for the initial download.

## Dataset

The application uses the Titanic dataset distributed by the seaborn-data project:
https://github.com/mwaskom/seaborn-data

## Notes

- Preprocessing is inside the pipeline, so imputation, scaling and encoding are fitted within each training fold rather than before cross-validation.
- Cross-validation and hyperparameter tuning use training data only.
- Final metrics are calculated on a separate held-out test set.
- This project is for educational use. Predictions are estimates and should not be interpreted as certainty.


