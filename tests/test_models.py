import json

import numpy as np

from run_pipeline import OUT_JSON


def test_dashboard_json_written_and_valid(pipeline):
    data = json.loads(OUT_JSON.read_text())
    for key in ["overview", "survival", "cox", "classifier", "segments", "retention", "features", "findings"]:
        assert key in data


def test_kaplan_meier_curves_are_valid(pipeline):
    data, _ = pipeline
    for var in data["survival"]["variables"]:
        for g in var["groups"]:
            s = np.array(g["survival"])
            assert s[0] == 1.0
            assert np.all(np.diff(s) <= 1e-9), f"{var['key']}={g['level']} is not non-increasing"
            assert np.all((s >= 0) & (s <= 1))


def test_classifiers_beat_a_sensible_floor(pipeline):
    data, _ = pipeline
    for m in data["classifier"]["models"]:
        assert m["test_auc"] > 0.80, m["name"]


def test_cox_concordance(pipeline):
    data, _ = pipeline
    assert data["cox"]["concordance_test"]["stratified"] > 0.80


def test_contract_breaks_proportional_hazards(pipeline):
    """Documents why the main Cox model is stratified by contract."""
    data, _ = pipeline
    p = {r["feature"]: r["p"] for r in data["cox"]["ph_test_unstratified"]}
    assert p["Contract=One year"] < 0.05


def test_baselines_are_cumulative(pipeline):
    data, _ = pipeline
    for H in data["cox"]["baseline"]["H"].values():
        assert len(H) == 97
        assert np.all(np.diff(H) >= -1e-9)


def test_segments_cover_everyone(pipeline):
    data, _ = pipeline
    seg = data["segments"]
    assert sum(p["n"] for p in seg["profiles"]) == data["overview"]["n"]
    rates = [p["churn_rate"] for p in seg["profiles"]]
    assert rates == sorted(rates, reverse=True)
