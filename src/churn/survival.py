"""Survival analysis: how long do customers stay, and what speeds up leaving?

- Kaplan-Meier curves: the share of customers still active after t months.
- Log-rank test: are two or more Kaplan-Meier curves really different?
- Cox proportional hazards model: how much each factor multiplies the monthly
  risk of leaving (the "hazard ratio"), holding the other factors fixed.

The Contract variable breaks the proportional hazards assumption (its effect
changes over time), so the main Cox model is STRATIFIED by contract: each
contract type gets its own baseline curve, and the other factors share
hazard ratios across contracts.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

from .features import CATEGORICAL, LABELS, NUMERIC_SURVIVAL, design

MONTHS = np.arange(0, 73)          # observed tenure range in the data: 0..72 months
HORIZON = 96                       # baselines are extended to this month for projections
EXTRAPOLATE_WINDOW = 12            # extension uses the average hazard of the last 12 months
CONTRACT_COLS = [f"Contract={lvl}" for lvl in CATEGORICAL["Contract"][1:]]

GROUP_VARS = {
    "Contract": ("Contract type", CATEGORICAL["Contract"]),
    "InternetService": ("Internet service", CATEGORICAL["InternetService"]),
    "PaymentMethod": ("Payment method", CATEGORICAL["PaymentMethod"]),
    "TechSupport_label": ("Tech support add-on", ["Yes", "No", "No internet service"]),
    "OnlineSecurity_label": ("Online security add-on", ["Yes", "No", "No internet service"]),
    "charge_band": ("Monthly charge band", ["Under $35", "$35–70", "$70–90", "Over $90"]),
    "PaperlessBilling_label": ("Paperless billing", ["Yes", "No"]),
    "SeniorCitizen_label": ("Senior citizen", ["Yes", "No"]),
    "Partner_label": ("Has a partner", ["Yes", "No"]),
    "Dependents_label": ("Has dependents", ["Yes", "No"]),
    "gender": ("Gender", ["Female", "Male"]),
}


def step_at(frame: pd.DataFrame | pd.Series, times) -> pd.DataFrame | pd.Series:
    """Evaluate a right-continuous step function (indexed by time) at the given times."""
    times = pd.Index(times, dtype=float)
    idx = frame.index.astype(float).union(times)
    out = frame.copy()
    out.index = out.index.astype(float)
    return out.reindex(idx).ffill().loc[times]


def _r(a, nd=4):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, dtype=float)]


def km_curve(durations, events, label="all") -> dict:
    kmf = KaplanMeierFitter().fit(durations, events, label=label)
    s = step_at(kmf.survival_function_[label], MONTHS)
    ci = step_at(kmf.confidence_interval_survival_function_, MONTHS)
    median = kmf.median_survival_time_
    return {
        "n": int(len(durations)),
        "events": int(np.sum(events)),
        "churn_rate": round(float(np.mean(events)), 4),
        "survival": _r(s.values),
        "lo": _r(ci.iloc[:, 0].values),
        "hi": _r(ci.iloc[:, 1].values),
        "median": None if not np.isfinite(median) else float(median),
        "s12": round(float(s.loc[12.0]), 4),
        "s24": round(float(s.loc[24.0]), 4),
        "s72": round(float(s.loc[72.0]), 4),
    }


def km_by(df: pd.DataFrame, var: str, label: str, order: list[str]) -> dict:
    test = multivariate_logrank_test(df["tenure"], df[var], df["churned"])
    groups = []
    for lvl in order:
        g = df[df[var] == lvl]
        if len(g):
            groups.append({"level": lvl, **km_curve(g["tenure"], g["churned"], label=lvl)})
    return {
        "key": var, "label": label,
        "logrank_chi2": round(float(test.test_statistic), 2),
        "logrank_df": int(len(groups) - 1),
        "logrank_p": float(test.p_value),
        "groups": groups,
    }


def cox_frame(df: pd.DataFrame) -> pd.DataFrame:
    X = design(df, NUMERIC_SURVIVAL).drop(columns=CONTRACT_COLS)
    X["Contract"] = df["Contract"].values
    X["T"] = df["tenure"].values
    X["E"] = df["churned"].values
    return X


def fit_cox(df: pd.DataFrame, stratified: bool = True) -> tuple[CoxPHFitter, pd.DataFrame]:
    if stratified:
        X = cox_frame(df)
        cph = CoxPHFitter(penalizer=0.01).fit(X, "T", "E", strata=["Contract"])
    else:
        X = design(df, NUMERIC_SURVIVAL)
        X["T"] = df["tenure"].values
        X["E"] = df["churned"].values
        cph = CoxPHFitter(penalizer=0.01).fit(X, "T", "E")
    return cph, X


def hazard_ratios(cph: CoxPHFitter) -> list[dict]:
    s = cph.summary
    rows = []
    for feat, r in s.iterrows():
        rows.append({
            "feature": feat, "label": LABELS.get(feat, feat),
            "hr": round(float(r["exp(coef)"]), 4),
            "lo": round(float(r["exp(coef) lower 95%"]), 4),
            "hi": round(float(r["exp(coef) upper 95%"]), 4),
            "p": float(r["p"]),
        })
    return sorted(rows, key=lambda d: d["hr"])


def ph_test(cph: CoxPHFitter, X: pd.DataFrame) -> list[dict]:
    res = proportional_hazard_test(cph, X, time_transform="rank").summary
    return [
        {"feature": f, "label": LABELS.get(f, f), "p": float(r["p"])}
        for f, r in res.iterrows()
    ]


def baselines(cph: CoxPHFitter) -> dict:
    """Baseline cumulative hazard per contract stratum at months 0..HORIZON.

    Months after 72 are not observed; they are extended with the stratum's average
    monthly hazard over months 61-72 (a stated assumption, flagged in the output).
    """
    H = cph.baseline_cumulative_hazard_
    out = {}
    for stratum in CATEGORICAL["Contract"]:
        col = H[stratum] if stratum in H.columns else H[(stratum,)]
        h = step_at(col, MONTHS).fillna(0.0).values
        slope = (h[-1] - h[-1 - EXTRAPOLATE_WINDOW]) / EXTRAPOLATE_WINDOW
        ext = h[-1] + slope * np.arange(1, HORIZON - 72 + 1)
        out[stratum] = _r(np.concatenate([h, ext]), 5)
    return out


def survival_from_parts(H_row: np.ndarray, lp: float, t: int) -> float:
    """S(t | x) = exp(-H0_stratum(t) * exp(lp)). Mirrors the JavaScript in docs/model.js."""
    return float(np.exp(-H_row[t] * np.exp(lp)))


def risk_at(cph: CoxPHFitter, X: pd.DataFrame, t: int = 24) -> np.ndarray:
    """Predicted cumulative hazard at month t (higher = leaves sooner)."""
    sf = cph.predict_survival_function(X, times=[t])
    # Stratified predictions come back grouped by stratum, so re-align to the input order.
    s = sf.iloc[0].reindex(X.index).values
    return -np.log(np.clip(s, 1e-12, 1.0))


def test_concordance(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Harrell's concordance (C-index) on held-out customers, for both Cox versions."""
    out = {}
    for name, strat in [("stratified", True), ("unstratified", False)]:
        cph, _ = fit_cox(train, stratified=strat)
        Xt = cox_frame(test) if strat else design(test, NUMERIC_SURVIVAL)
        risk = risk_at(cph, Xt.drop(columns=["T", "E"], errors="ignore"))
        out[name] = round(float(concordance_index(test["tenure"], -risk, test["churned"])), 4)
    return out
