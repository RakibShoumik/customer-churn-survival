"""Churn classification: who is likely to leave?

Three models are compared with the same train/test split:
logistic regression (simple, explainable, runs in the browser),
random forest and gradient boosting (flexible, harder to explain).
"""
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import CATEGORICAL, LABELS, NUMERIC_CLASSIFIER, design

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
LOGISTIC = "Logistic regression"


def split(df: pd.DataFrame):
    return train_test_split(df.index, test_size=0.25, stratify=df["churned"], random_state=SEED)


def make_models() -> dict:
    scaler = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC_CLASSIFIER)],
        remainder="passthrough", verbose_feature_names_out=False,
    )
    return {
        LOGISTIC: Pipeline([("scale", scaler), ("clf", LogisticRegression(C=1.0, max_iter=5000))]),
        "Random forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=SEED),
    }


def _r(a, nd=4):
    return [round(float(v), nd) for v in np.asarray(a)]


def feature_groups(columns) -> dict[str, list[str]]:
    """Group dummy columns back to their original variable for permutation importance."""
    groups: dict[str, list[str]] = {"Tenure": ["tenure", "log_tenure"]}
    for var in CATEGORICAL:
        groups[var] = [c for c in columns if c.startswith(var + "=")]
    for c in columns:
        if c not in sum(groups.values(), []):
            groups[c] = [c]
    return groups


GROUP_LABELS = {"Tenure": "Tenure", "Contract": "Contract type",
                "InternetService": "Internet service", "PaymentMethod": "Payment method"}


def grouped_permutation_importance(model, X: pd.DataFrame, y, n_repeats=10) -> list[dict]:
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for g, cols in feature_groups(X.columns).items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].values[perm]
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": g, "label": GROUP_LABELS.get(g, LABELS.get(g, g)),
                     "auc_drop": round(float(np.mean(drops)), 4),
                     "sd": round(float(np.std(drops)), 4)})
    return sorted(rows, key=lambda d: -d["auc_drop"])


def gains_table(y, p, bins=10) -> list[dict]:
    order = np.argsort(-np.asarray(p))
    ys = np.asarray(y)[order]
    total, overall = ys.sum(), ys.mean()
    rows, captured = [], 0
    for i, chunk in enumerate(np.array_split(ys, bins), start=1):
        captured += chunk.sum()
        rows.append({"decile": i, "churn_rate": round(float(chunk.mean()), 4),
                     "cum_captured": round(float(captured / total), 4),
                     "lift": round(float(chunk.mean() / overall), 3)})
    return rows


def run(df: pd.DataFrame) -> dict:
    X = design(df, NUMERIC_CLASSIFIER)
    y = df["churned"].values
    tr, te = split(df)
    Xtr, Xte, ytr, yte = X.loc[tr], X.loc[te], df.loc[tr, "churned"].values, df.loc[te, "churned"].values

    grid = np.linspace(0, 1, 101)
    models, results, test_preds = make_models(), [], {}
    for name, model in models.items():
        cv = cross_val_score(model, Xtr, ytr, cv=CV, scoring="roc_auc")
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        test_preds[name] = p
        fpr, tpr, _ = roc_curve(yte, p)
        obs, pred = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        results.append({
            "name": name,
            "cv_auc_mean": round(float(cv.mean()), 4), "cv_auc_sd": round(float(cv.std()), 4),
            "test_auc": round(float(roc_auc_score(yte, p)), 4),
            "test_ap": round(float(average_precision_score(yte, p)), 4),
            "brier": round(float(brier_score_loss(yte, p)), 4),
            "log_loss": round(float(log_loss(yte, p)), 4),
            "roc": {"fpr": _r(grid), "tpr": _r(np.interp(grid, fpr, tpr))},
            "calibration": {"pred": _r(pred), "obs": _r(obs)},
        })

    best = max(results, key=lambda r: r["cv_auc_mean"])["name"]
    importance = grouped_permutation_importance(models[best], Xte, yte)

    # Export the logistic regression so the browser can score new customers.
    logit = models[LOGISTIC]
    scaler = logit.named_steps["scale"].named_transformers_["num"]
    clf = logit.named_steps["clf"]
    Xtr_scaled = Xtr.copy()
    Xtr_scaled[NUMERIC_CLASSIFIER] = (Xtr[NUMERIC_CLASSIFIER] - scaler.mean_) / scaler.scale_
    logistic_export = {
        "columns": list(X.columns), "numeric": NUMERIC_CLASSIFIER,
        "mean": _r(scaler.mean_, 6), "scale": _r(scaler.scale_, 6),
        "coef": _r(clf.coef_[0], 6), "intercept": round(float(clf.intercept_[0]), 6),
        "reference": _r(Xtr_scaled.mean().values, 6),
    }

    # Out-of-fold probabilities: every customer gets a score from a model that never saw them.
    oof = cross_val_predict(make_models()[LOGISTIC], X, y, cv=CV, method="predict_proba")[:, 1]

    return {
        "models": results, "best_by_cv": best, "dashboard_model": LOGISTIC,
        "test": {"y": [int(v) for v in yte], "p": {k: _r(v, 4) for k, v in test_preds.items()}},
        "gains": {name: gains_table(yte, p) for name, p in test_preds.items()},
        "importance": {"model": best, "rows": importance},
        "logistic": logistic_export,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "_oof": oof, "_fitted_logistic": logit, "_X": X,
    }
