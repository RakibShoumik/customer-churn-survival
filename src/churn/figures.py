"""Static PNG charts for the README (the dashboard draws its own interactive charts)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="semibold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED)


def make_figures(data: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    months = data["survival"]["months"]

    # 1. Kaplan-Meier by contract
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    contract = next(v for v in data["survival"]["variables"] if v["key"] == "Contract")
    for i, g in enumerate(contract["groups"]):
        ax.fill_between(months, g["lo"], g["hi"], color=SERIES[i], alpha=0.12, step="post", linewidth=0)
        ax.step(months, g["survival"], where="post", color=SERIES[i], linewidth=2, label=f"{g['level']} (n={g['n']:,})")
    _style(ax, "Share of customers still active, by contract type", "Months since joining", "Still active")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "km_by_contract.png"); plt.close(fig)

    # 2. Hazard ratios (stratified Cox)
    hrs = data["cox"]["hazard_ratios"]
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    y = np.arange(len(hrs))
    hr = np.array([r["hr"] for r in hrs])
    lo = np.array([r["lo"] for r in hrs]); hi = np.array([r["hi"] for r in hrs])
    colors = [SERIES[7] if l > 1 else (SERIES[0] if h < 1 else "#898781") for l, h in zip(lo, hi)]
    ax.hlines(y, lo, hi, color=colors, linewidth=2)
    ax.scatter(hr, y, color=colors, s=36, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(1, color="#898781", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y, [r["label"] for r in hrs], fontsize=8)
    ticks = [0.3, 0.5, 0.7, 1, 1.5, 2]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
    _style(ax, "Hazard ratios (Cox model, stratified by contract)", "Hazard ratio (log scale; >1 = leaves sooner)", "")
    fig.tight_layout(); fig.savefig(out / "hazard_ratios.png"); plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    for i, m in enumerate(data["classifier"]["models"]):
        ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], color=SERIES[i], linewidth=2,
                label=f"{m['name']} (AUC {m['test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1)
    _style(ax, "ROC curves on the test set", "False positive rate", "True positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "roc_curves.png"); plt.close(fig)

    # 4. Segments: churn rate by segment
    prof = data["segments"]["profiles"]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(prof) + 1.4), dpi=150)
    yy = np.arange(len(prof))[::-1]
    ax.barh(yy, [p["churn_rate"] for p in prof], height=0.5, color=SERIES[0])
    for yv, p in zip(yy, prof):
        ax.text(p["churn_rate"] + 0.01, yv, f"{p['churn_rate']:.0%}  ({p['n']:,} customers)", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(yy, [p["name"] for p in prof], fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, max(p["churn_rate"] for p in prof) * 1.45)
    _style(ax, "Churn rate by customer segment (k-means)", "Churn rate", "")
    fig.tight_layout(); fig.savefig(out / "segments.png"); plt.close(fig)
