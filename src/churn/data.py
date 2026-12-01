"""Load and clean the IBM Telco Customer Churn data.

Each row is one customer. `tenure` is how many months the customer has stayed.
`Churn` says whether they left in the last month. For survival analysis this
gives us a duration (tenure) and an event flag (churned = 1, still active = 0,
which survival analysis calls "right-censored").
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn.csv"

# Add-on services that only exist for customers who have internet service.
ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "MultipleLines"] + ADDON_COLS
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy copy with numeric 0/1 flags plus readable label columns."""
    df = raw.copy()

    # TotalCharges is stored as text; 11 brand-new customers (tenure 0) have a blank.
    # They have not been billed yet, so their true total is 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    if not (df.loc[blank, "tenure"] == 0).all():
        raise ValueError("Blank TotalCharges found for a customer with tenure > 0")
    df.loc[blank, "TotalCharges"] = 0.0

    df["churned"] = (df["Churn"] == "Yes").astype(int)

    # Keep readable labels for grouping in charts (e.g. "No internet service").
    for col in YES_NO_COLS:
        df[f"{col}_label"] = df[col]
        df[col] = (df[col] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["SeniorCitizen_label"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    df["is_male"] = (df["gender"] == "Male").astype(int)
    df["log_tenure"] = np.log1p(df["tenure"])
    df["n_addons"] = df[ADDON_COLS].sum(axis=1)
    df["contract_months"] = df["Contract"].map(CONTRACT_MONTHS)
    df["monthly_per10"] = df["MonthlyCharges"] / 10.0
    df["charge_band"] = pd.cut(
        df["MonthlyCharges"], bins=[0, 35, 70, 90, 200],
        labels=["Under $35", "$35–70", "$70–90", "Over $90"],
    ).astype(str)
    return df


def load() -> pd.DataFrame:
    return clean(load_raw())
