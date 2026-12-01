"""The dashboard scores customers in JavaScript. Check it matches Python exactly."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from churn.features import BINARY, CATEGORICAL
from run_pipeline import OUT_JSON, ROOT

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

JS = """
const M = require(process.argv[2]);
const data = require(process.argv[3]);
const customers = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = customers.map(c => {
  const lp = M.coxLp(data.cox, c);
  const s = M.survivalCurve(data.cox, c.Contract, lp, 72);
  return { p: M.logistic(data.classifier.logistic, c).p, s12: s[12], s24: s[24] };
});
const prep = M.prepareEligible(data);
const base = { share: 0.2, accept: 0.3, discount: 0.1, offer: 'One year', cost: 20, horizon: 12 };
const sims = {
  zero: M.simulate(data, prep, { ...base, share: 0, targeting: 'model' }),
  model: M.simulate(data, prep, { ...base, targeting: 'model' }),
  random: M.simulate(data, prep, { ...base, targeting: 'random' }),
};
console.log(JSON.stringify({ out, sims }));
"""


@pytest.fixture(scope="module")
def js_results(pipeline, tmp_path_factory):
    _, internals = pipeline
    df = internals["df"].sample(200, random_state=0)
    cols = ["tenure", "MonthlyCharges", *CATEGORICAL, *BINARY]
    customers = df[cols].to_dict(orient="records")
    script = tmp_path_factory.mktemp("js") / "parity.js"
    script.write_text(JS)
    run = subprocess.run(
        [NODE, str(script), str(ROOT / "docs" / "model.js"), str(OUT_JSON)],
        input=json.dumps(customers, default=float), capture_output=True, text=True, check=True,
    )
    return df, json.loads(run.stdout)


def test_logistic_probability_matches_sklearn(pipeline, js_results):
    _, internals = pipeline
    df, res = js_results
    py = internals["logistic"].predict_proba(internals["X"].loc[df.index])[:, 1]
    js = np.array([r["p"] for r in res["out"]])
    assert np.max(np.abs(py - js)) < 1e-4


def test_cox_survival_matches_lifelines(pipeline, js_results):
    _, internals = pipeline
    df, res = js_results
    X = internals["Xc"].loc[df.index].drop(columns=["T", "E"])
    sf = internals["cph"].predict_survival_function(X, times=[12, 24])
    sf = sf[df.index]  # stratified output is grouped by stratum; re-align
    for t, key in [(12, "s12"), (24, "s24")]:
        js = np.array([r[key] for r in res["out"]])
        assert np.max(np.abs(sf.loc[t].values - js)) < 1e-3


def test_retention_simulator_behaves(js_results):
    _, res = js_results
    sims = res["sims"]
    assert sims["zero"]["targeted"] == 0 and sims["zero"]["net"] == 0
    # Targeting by model risk should save more customers than random targeting.
    assert sims["model"]["customersSaved"] > sims["random"]["customersSaved"]
