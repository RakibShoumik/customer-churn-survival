"""Run the whole analysis and write the dashboard data, README figures and findings.

    python run_pipeline.py

Outputs
    docs/data/dashboard.json   data for the interactive dashboard (GitHub Pages)
    reports/figures/*.png      static charts used in the README
    reports/findings.md        key numbers in plain language
"""
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from churn import classify, segments, survival  # noqa: E402
from churn.data import load  # noqa: E402
from churn.features import CATEGORICAL, spec  # noqa: E402
from churn.figures import make_figures  # noqa: E402

OUT_JSON = ROOT / "docs" / "data" / "dashboard.json"


def cox_linear_predictor(cph, X) -> np.ndarray:
    cols = list(cph.params_.index)
    return ((X[cols] - cph._norm_mean[cols]) @ cph.params_[cols]).values


def main(return_internals: bool = False):
    df = load()
    print(f"Loaded {len(df):,} customers, churn rate {df.churned.mean():.1%}")

    # ---- Segments (first, so segment can also be a survival grouping) ----
    seg, labels = segments.run(df)
    df["segment"] = [seg["profiles"][s]["name"] for s in labels]
    df["segment_id"] = labels
    print(f"Segments: k = {seg['k']} (silhouette {seg['silhouette'][str(seg['k'])]})")

    # ---- Survival ----
    group_vars = dict(survival.GROUP_VARS)
    group_vars["segment"] = ("Customer segment (k-means)", [p["name"] for p in seg["profiles"]])
    km_vars = [survival.km_by(df, var, label, order) for var, (label, order) in group_vars.items()]

    cph, Xc = survival.fit_cox(df, stratified=True)
    cph_flat, Xf = survival.fit_cox(df, stratified=False)
    tr, te = classify.split(df)
    conc = survival.test_concordance(df.loc[tr], df.loc[te])
    ph_flat = survival.ph_test(cph_flat, Xf)
    flat_hr = {r["feature"]: r for r in survival.hazard_ratios(cph_flat)}
    print(f"Cox test concordance: {conc}")

    # ---- Classification ----
    clf = classify.run(df)
    print("Models:", [(m["name"], m["test_auc"]) for m in clf["models"]])

    # ---- Retention data: active customers only ----
    active = df["churned"] == 0
    lp = cox_linear_predictor(cph, Xc)
    contract_idx = df["Contract"].map({c: i for i, c in enumerate(CATEGORICAL["Contract"])})
    retention = {
        "n_active": int(active.sum()),
        "tenure": [int(v) for v in df.loc[active, "tenure"]],
        "monthly": [round(float(v), 2) for v in df.loc[active, "MonthlyCharges"]],
        "contract": [int(v) for v in contract_idx[active]],
        "lp": [round(float(v), 4) for v in lp[active.values]],
        "prob": [round(float(v), 4) for v in clf["_oof"][active.values]],
        "seg": [int(v) for v in labels[active.values]],
    }

    km_all = survival.km_curve(df["tenure"], df["churned"])
    churned = df[df.churned == 1]
    contract_km = next(v for v in km_vars if v["key"] == "Contract")
    mtm = contract_km["groups"][0]
    best = next(m for m in clf["models"] if m["name"] == clf["best_by_cv"])
    logit = next(m for m in clf["models"] if m["name"] == classify.LOGISTIC)
    gains_top = clf["gains"][classify.LOGISTIC][1]["cum_captured"]
    hrs = survival.hazard_ratios(cph)
    biggest_up = max(hrs, key=lambda r: r["hr"])
    biggest_down = min(hrs, key=lambda r: r["hr"])
    riskiest_seg = seg["profiles"][0]
    ph_fail = [r["label"] for r in ph_flat if r["p"] < 0.05]

    findings = [
        f"{km_all['churn_rate']:.1%} of {km_all['n']:,} customers left. Churners paid "
        f"${churned.MonthlyCharges.sum():,.0f} per month, {churned.MonthlyCharges.sum() / df.MonthlyCharges.sum():.1%} of monthly revenue.",
        f"Risk is front-loaded: {1 - km_all['s12']:.1%} of customers leave in their first 12 months "
        f"(about {(1 - km_all['s12']) / 12:.1%} per month), against about "
        f"{(km_all['s12'] - km_all['s72']) / 60:.1%} per month in months 13 to 72.",
        f"Month-to-month customers: {1 - mtm['s12']:.1%} leave within 12 months, versus "
        f"almost none ({1 - contract_km['groups'][2]['s12']:.1%}) on two-year contracts (log-rank test p < 0.001).",
        f"Holding other factors fixed (Cox model stratified by contract), the biggest risk factor is "
        f"“{biggest_up['label']}”: hazard ratio {biggest_up['hr']:.2f}, a {biggest_up['hr'] - 1:.0%} higher monthly risk of leaving. "
        f"The strongest protective factor is “{biggest_down['label']}”: hazard ratio {biggest_down['hr']:.2f}.",
        (f"Logistic regression beat random forest and gradient boosting (test area under the ROC curve "
         f"{logit['test_auc']:.3f}), so the simplest, most explainable model also powers the in-browser scorer."
         if best["name"] == classify.LOGISTIC else
         f"Best classifier by cross-validation: {best['name']} (test area under the ROC curve {best['test_auc']:.3f}); "
         f"logistic regression scores {logit['test_auc']:.3f} and powers the in-browser scorer."),
        f"The top 20% riskiest customers (by logistic regression) contain {gains_top:.0%} of all churners in the test set.",
        f"Highest-risk segment: \"{riskiest_seg['name']}\" — {riskiest_seg['n']:,} customers, churn rate {riskiest_seg['churn_rate']:.1%}.",
    ]

    data = {
        "meta": {
            "title": "Customer Churn: Survival, Prediction and Retention",
            "generated": date.today().isoformat(),
            "source": "IBM Telco Customer Churn sample data (7,043 customers)",
            "source_url": "https://github.com/IBM/telco-customer-churn-on-icp4d",
        },
        "overview": {
            "n": int(len(df)), "churned": int(df.churned.sum()),
            "churn_rate": km_all["churn_rate"],
            "monthly_revenue": round(float(df.MonthlyCharges.sum()), 0),
            "monthly_revenue_lost": round(float(churned.MonthlyCharges.sum()), 0),
            "median_tenure_churned": float(churned.tenure.median()),
            "km": km_all,
        },
        "findings": findings,
        "survival": {"months": list(range(0, 73)), "variables": km_vars},
        "cox": {
            "stratified_by": "Contract",
            "hazard_ratios": hrs,
            "contract_unstratified": [flat_hr[c] for c in survival.CONTRACT_COLS],
            "ph_test_unstratified": ph_flat,
            "ph_violations": ph_fail,
            "concordance_test": conc,
            "columns": list(cph.params_.index),
            "params": [round(float(v), 6) for v in cph.params_.values],
            "norm_mean": [round(float(v), 6) for v in cph._norm_mean[cph.params_.index].values],
            "baseline": {
                "months": list(range(0, survival.HORIZON + 1)),
                "observed_until": 72,
                "H": survival.baselines(cph),
            },
        },
        "classifier": {k: v for k, v in clf.items() if not k.startswith("_")},
        "segments": seg,
        "retention": retention,
        "features": spec(),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    print(f"Wrote {OUT_JSON.relative_to(ROOT)} ({OUT_JSON.stat().st_size / 1024:.0f} KB)")

    make_figures(data, ROOT / "reports" / "figures")
    write_findings(data, ROOT / "reports" / "findings.md")
    if return_internals:
        return data, {"df": df, "cph": cph, "Xc": Xc, "logistic": clf["_fitted_logistic"], "X": clf["_X"]}
    return data


def write_findings(data: dict, path: Path) -> None:
    c = data["classifier"]
    lines = ["# Key findings", "", f"_Generated by `run_pipeline.py` on {data['meta']['generated']}._", ""]
    lines += [f"{i}. {f}" for i, f in enumerate(data["findings"], 1)]
    lines += ["", "## Model comparison (test set, 25% of customers)", "",
              "| Model | Cross-validated ROC AUC | Test ROC AUC | Test average precision | Brier score |",
              "|---|---|---|---|---|"]
    for m in c["models"]:
        lines.append(f"| {m['name']} | {m['cv_auc_mean']:.3f} ± {m['cv_auc_sd']:.3f} | {m['test_auc']:.3f} "
                     f"| {m['test_ap']:.3f} | {m['brier']:.3f} |")
    cx = data["cox"]
    lines += ["", "## Survival model", "",
              f"- Cox proportional hazards model, stratified by contract type, penalizer 0.01.",
              f"- Concordance on held-out customers: stratified {cx['concordance_test']['stratified']:.3f}, "
              f"unstratified {cx['concordance_test']['unstratified']:.3f}.",
              f"- Proportional hazards test (unstratified model) flags: {', '.join(cx['ph_violations'])}.",
              "", "| Factor | Hazard ratio | 95% confidence interval | p-value |", "|---|---|---|---|"]
    for r in sorted(cx["hazard_ratios"], key=lambda r: -r["hr"]):
        lines.append(f"| {r['label']} | {r['hr']:.2f} | {r['lo']:.2f} – {r['hi']:.2f} | {r['p']:.3g} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
