"""Customer segmentation with k-means clustering.

Customers are grouped on four behaviour features: tenure, monthly charge,
number of add-on services and contract length. Features are standardised
first so that no single unit (months versus dollars) dominates the distance.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["tenure", "MonthlyCharges", "n_addons", "contract_months"]
K_RANGE = range(2, 8)
MIN_K = 3  # fewer than 3 groups is rarely actionable for a retention team


def _name(p: pd.Series) -> str:
    stage = "New" if p["tenure"] < 18 else ("Established" if p["tenure"] < 48 else "Long-standing")
    spend = "low spend" if p["monthly"] < 45 else ("mid spend" if p["monthly"] < 80 else "high spend")
    if p["mtm_share"] >= 0.6:
        contract = "month-to-month"
    elif p["mtm_share"] < 0.25:
        contract = "1–2 year contracts"
    else:
        contract = "mixed contracts"
    return f"{stage}, {spend}, {contract}"


def run(df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    Z = StandardScaler().fit_transform(df[FEATURES])
    sil = {}
    fits = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        fits[k] = km
        sil[k] = float(silhouette_score(Z, km.labels_, sample_size=3000, random_state=SEED))
    best_k = max((k for k in K_RANGE if k >= MIN_K), key=lambda k: sil[k])
    raw = fits[best_k].labels_

    # Renumber segments so segment 0 has the highest churn rate (stable colours, easy story).
    rates = pd.Series(df["churned"].values).groupby(raw).mean().sort_values(ascending=False)
    remap = {old: new for new, old in enumerate(rates.index)}
    labels = np.array([remap[v] for v in raw])

    profiles = []
    for s in range(best_k):
        g = df[labels == s]
        mix = g["Contract"].value_counts(normalize=True)
        p = pd.Series({
            "tenure": g["tenure"].mean(), "monthly": g["MonthlyCharges"].mean(),
            "mtm_share": mix.get("Month-to-month", 0.0),
        })
        profiles.append({
            "id": s, "name": _name(p), "n": int(len(g)),
            "share": round(len(g) / len(df), 4),
            "churn_rate": round(float(g["churned"].mean()), 4),
            "tenure": round(float(g["tenure"].mean()), 1),
            "monthly": round(float(g["MonthlyCharges"].mean()), 2),
            "addons": round(float(g["n_addons"].mean()), 2),
            "contract_mix": {k: round(float(v), 3) for k, v in mix.items()},
            "monthly_revenue": round(float(g["MonthlyCharges"].sum()), 0),
        })
    # De-duplicate names if two clusters share a description.
    seen: dict[str, int] = {}
    for p in profiles:
        seen[p["name"]] = seen.get(p["name"], 0) + 1
        if seen[p["name"]] > 1:
            p["name"] += f" ({seen[p['name']]})"

    result = {
        "features": FEATURES, "k": best_k,
        "silhouette": {str(k): round(v, 4) for k, v in sil.items()},
        "profiles": profiles,
        "points": {
            "tenure": [int(v) for v in df["tenure"]],
            "monthly": [round(float(v), 2) for v in df["MonthlyCharges"]],
            "seg": [int(v) for v in labels],
            "churned": [int(v) for v in df["churned"]],
        },
    }
    return result, labels
