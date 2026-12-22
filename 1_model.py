"""Train and compare four fraud models with 5-fold cross-validation.

Run:     python3 1_model.py
Input:   data/transactions.csv
Output:  output/model_scores.csv, output/feature_importance.csv
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn import metrics
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = "data/transactions.csv"
TARGET = "FRAUDE"
CATEGORICAL = ["AGE_PARTENAIRE", "TYPE_TRX", "INDICATEUR_3DS"]   # codes, not quantities
FEATURES = CATEGORICAL + ["MONTANT", "MCC", "ID_ACCEPTEUR", "RAISON_SOCIALE",
                          "ID_ACQUEREUR", "PAYS_ACQUEREUR", "DEVISE"]
FOLDS, SEED = 5, 42

# name: (model, scale the inputs?)
MODELS = {
    "Logistic regression": (LogisticRegression(max_iter=1000), True),
    "Gradient boosting": (GradientBoostingClassifier(random_state=0), False),
    "AdaBoost": (AdaBoostClassifier(DecisionTreeClassifier(random_state=0), random_state=0), False),
    "Neural network": (MLPClassifier(early_stopping=True, random_state=0), True),
}


def load():
    df = pd.read_csv(DATA)
    X = df[FEATURES].copy()
    for col in X.columns:
        if col in CATEGORICAL or not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return X, df[TARGET].astype(int), df["NUM_CARTE"]


def build(estimator, scale, X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    text = [c for c in X.columns if c not in numeric]
    num = [("impute", SimpleImputer(strategy="mean"))]
    cat = [("impute", SimpleImputer(strategy="constant", fill_value="missing")),
           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    if scale:
        num.append(("scale", StandardScaler()))
        cat.append(("scale", StandardScaler()))
    prep = ColumnTransformer([("num", Pipeline(num), numeric), ("cat", Pipeline(cat), text)])
    return Pipeline([("prep", prep), ("model", estimator)])


def score_fold(estimator, scale, X, y, train, test):
    model = build(clone(estimator), scale, X).fit(X.iloc[train], y.iloc[train])
    return model.predict_proba(X.iloc[test])[:, 1]


def cross_validate(estimator, scale, X, y, cards=None):
    """Every transaction is scored by a model that did not see it in training.

    With cards, all transactions of a card stay in the same fold, so the model
    is tested on cards it has never seen.
    """
    splitter = KFold(FOLDS, shuffle=True, random_state=SEED) if cards is None else GroupKFold(FOLDS)
    folds = list(splitter.split(X, y, cards))
    parts = Parallel(n_jobs=-1)(delayed(score_fold)(estimator, scale, X, y, *f) for f in folds)
    proba = np.zeros(len(y))
    for (_, test), part in zip(folds, parts):
        proba[test] = part
    flagged = proba > 0.5
    top = np.argsort(-proba)[:len(y) // 100]       # the 1% with the highest fraud score
    return {"auc": metrics.roc_auc_score(y, proba),
            "accuracy": metrics.accuracy_score(y, flagged),
            "matthews_corr": metrics.matthews_corrcoef(y, flagged),
            "recall": metrics.recall_score(y, flagged, zero_division=0),
            "precision": metrics.precision_score(y, flagged, zero_division=0),
            "frauds_in_top_1pct": y.iloc[top].sum() / y.sum()}


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    X, y, cards = load()
    print(f"{len(y):,} transactions, {y.sum():,} frauds ({y.mean():.2%})")
    print(f"Accuracy of always answering 'no fraud': {1 - y.mean():.1%}\n")

    scores = {}
    for name, (estimator, scale) in MODELS.items():
        scores[name] = cross_validate(estimator, scale, X, y)
        print(f"{name:20} AUC {scores[name]['auc']:.3f}")
    for model in ("Gradient boosting", "AdaBoost"):
        name = f"{model}, unseen cards"
        scores[name] = cross_validate(*MODELS[model], X, y, cards)
        print(f"{name:32} AUC {scores[name]['auc']:.3f}")
    pd.DataFrame(scores).T.rename_axis("model").round(3).to_csv("output/model_scores.csv")

    model = build(*MODELS["Gradient boosting"], X).fit(X, y)
    result = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
    importance = pd.DataFrame({"feature": X.columns, "decrease_in_auc": result.importances_mean})
    importance = importance.sort_values("decrease_in_auc", ascending=False).round(4)
    importance.to_csv("output/feature_importance.csv", index=False)
    print("\n" + importance.to_string(index=False))
