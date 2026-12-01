"""One shared feature specification.

The browser dashboard re-creates exactly these columns in JavaScript, so the
spec is exported to JSON and the same order is used everywhere.
The first level of each categorical variable is the reference level.
"""
import pandas as pd

CATEGORICAL = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "PaymentMethod": [
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check",
    ],
}
BINARY = [
    "SeniorCitizen", "Partner", "Dependents", "is_male", "PhoneService",
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
]
# Numeric inputs: the classifier sees tenure; the survival model cannot,
# because tenure IS the survival model's outcome (time until leaving).
NUMERIC_CLASSIFIER = ["tenure", "log_tenure", "MonthlyCharges"]
NUMERIC_SURVIVAL = ["monthly_per10"]

LABELS = {
    "Contract=One year": "One-year contract (vs month-to-month)",
    "Contract=Two year": "Two-year contract (vs month-to-month)",
    "InternetService=Fiber optic": "Fiber optic internet (vs DSL)",
    "InternetService=No": "No internet (vs DSL)",
    "PaymentMethod=Credit card (automatic)": "Credit card, automatic (vs bank transfer)",
    "PaymentMethod=Electronic check": "Electronic check (vs bank transfer)",
    "PaymentMethod=Mailed check": "Mailed check (vs bank transfer)",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has a partner",
    "Dependents": "Has dependents",
    "is_male": "Male (vs female)",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple phone lines",
    "OnlineSecurity": "Online security add-on",
    "OnlineBackup": "Online backup add-on",
    "DeviceProtection": "Device protection add-on",
    "TechSupport": "Tech support add-on",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "PaperlessBilling": "Paperless billing",
    "tenure": "Tenure (months)",
    "log_tenure": "Tenure, log scale",
    "MonthlyCharges": "Monthly charge ($)",
    "monthly_per10": "Monthly charge (per +$10)",
}


def design(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    """Numeric columns first (so a scaler on the first k columns keeps order), then dummies."""
    cols: dict[str, pd.Series] = {}
    for n in numeric:
        cols[n] = df[n].astype(float)
    for var, levels in CATEGORICAL.items():
        unknown = set(df[var].unique()) - set(levels)
        if unknown:
            raise ValueError(f"Unexpected {var} levels: {unknown}")
        for lvl in levels[1:]:
            cols[f"{var}={lvl}"] = (df[var] == lvl).astype(float)
    for b in BINARY:
        cols[b] = df[b].astype(float)
    return pd.DataFrame(cols, index=df.index)


def spec() -> dict:
    return {"categorical": CATEGORICAL, "binary": BINARY, "labels": LABELS}
