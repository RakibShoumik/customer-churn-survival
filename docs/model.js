/*
 * Pure model functions used by the dashboard. No DOM access, so Node can run them too:
 * tests/test_js_parity.py checks these results against Python (scikit-learn and lifelines).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ChurnModel = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Value of one design-matrix column for a customer object (raw labels, 0/1 flags, numbers). */
  function columnValue(col, c) {
    const eq = col.indexOf("=");
    if (eq > -1) return c[col.slice(0, eq)] === col.slice(eq + 1) ? 1 : 0;
    if (col === "log_tenure") return Math.log1p(Number(c.tenure));
    if (col === "monthly_per10") return Number(c.MonthlyCharges) / 10;
    return Number(c[col]);
  }

  /** Logistic regression probability plus each column's contribution versus the average training customer. */
  function logistic(model, c) {
    let z = model.intercept;
    const contributions = [];
    model.columns.forEach((col, j) => {
      let x = columnValue(col, c);
      const k = model.numeric.indexOf(col);
      if (k > -1) x = (x - model.mean[k]) / model.scale[k];
      z += model.coef[j] * x;
      contributions.push({ col, value: model.coef[j] * (x - model.reference[j]) });
    });
    return { p: 1 / (1 + Math.exp(-z)), logit: z, contributions };
  }

  /** Cox linear predictor: sum of beta * (x - training mean). Contract is a stratum, not a column. */
  function coxLp(cox, c) {
    let lp = 0;
    cox.columns.forEach((col, j) => {
      lp += cox.params[j] * (columnValue(col, c) - cox.norm_mean[j]);
    });
    return lp;
  }

  /** S(t) = exp(-H0_stratum(t) * exp(lp)) for t = 0..maxMonth. */
  function survivalCurve(cox, contract, lp, maxMonth) {
    const H = cox.baseline.H[contract];
    const out = [];
    for (let t = 0; t <= maxMonth; t++) out.push(Math.exp(-H[Math.min(t, H.length - 1)] * Math.exp(lp)));
    return out;
  }

  /** P(still a customer at tenure tau + k | still a customer at tau). */
  function conditionalSurvival(H, lp, tau, k) {
    const last = H.length - 1;
    const a = H[Math.min(tau, last)];
    const b = H[Math.min(tau + k, last)];
    return Math.exp(-(b - a) * Math.exp(lp));
  }

  /** Expected number of monthly payments over the next `horizon` months (this month is paid). */
  function expectedMonths(H, lp, tau, horizon) {
    let s = 0;
    for (let k = 0; k < horizon; k++) s += conditionalSurvival(H, lp, tau, k);
    return s;
  }

  /** Small deterministic pseudo-random generator so "random targeting" is repeatable. */
  function mulberry32(seed) {
    return function () {
      let t = (seed += 0x6d2b79f5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /**
   * Retention what-if. Offer month-to-month customers a longer contract at a discount.
   * opts: { share, targeting: "model"|"random", accept, discount, offer, cost, horizon }
   * Assumes accepting customers then follow the offered contract's baseline hazard
   * (an assumption, not a causal estimate).
   */
  function prepareEligible(data) {
    const r = data.retention;
    const eligible = [];
    for (let i = 0; i < r.tenure.length; i++) {
      if (r.contract[i] === 0) eligible.push({ tau: r.tenure[i], m: r.monthly[i], lp: r.lp[i], prob: r.prob[i] });
    }
    const byRisk = eligible.slice().sort((a, b) => b.prob - a.prob);
    const rand = mulberry32(2026);
    const shuffled = eligible.slice();
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return { model: byRisk, random: shuffled, n: eligible.length };
  }

  function simulate(data, prepared, opts) {
    const cox = data.cox;
    const contracts = Object.keys(cox.baseline.H);
    const Hbase = cox.baseline.H[contracts[0]];
    const Hnew = cox.baseline.H[opts.offer];
    const jMonthly = cox.columns.indexOf("monthly_per10");
    const betaMonthly = jMonthly > -1 ? cox.params[jMonthly] : 0;
    const list = prepared[opts.targeting];
    const nTarget = Math.round(opts.share * list.length);
    let revBase = 0, revNew = 0, leaveBase = 0, leaveNew = 0;
    for (let i = 0; i < nTarget; i++) {
      const c = list[i];
      const lpNew = c.lp + betaMonthly * (-(opts.discount * c.m) / 10);
      const mb = expectedMonths(Hbase, c.lp, c.tau, opts.horizon);
      const mn = expectedMonths(Hnew, lpNew, c.tau, opts.horizon);
      revBase += c.m * mb;
      revNew += c.m * (1 - opts.discount) * mn;
      leaveBase += 1 - conditionalSurvival(Hbase, c.lp, c.tau, opts.horizon);
      leaveNew += 1 - conditionalSurvival(Hnew, lpNew, c.tau, opts.horizon);
    }
    const revenueGain = opts.accept * (revNew - revBase);
    const campaignCost = opts.cost * nTarget;
    return {
      eligible: list.length,
      targeted: nTarget,
      expectedLeaversWithout: leaveBase,
      customersSaved: opts.accept * (leaveBase - leaveNew),
      revenueGain,
      campaignCost,
      net: revenueGain - campaignCost,
      roi: campaignCost > 0 ? (revenueGain - campaignCost) / campaignCost : null,
    };
  }

  /** Confusion matrix and rates at a probability threshold. */
  function confusion(y, p, threshold) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < y.length; i++) {
      const pred = p[i] >= threshold ? 1 : 0;
      if (pred && y[i]) tp++; else if (pred) fp++; else if (y[i]) fn++; else tn++;
    }
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    return { tp, fp, tn, fn, precision, recall, f1, accuracy: (tp + tn) / y.length };
  }

  return { columnValue, logistic, coxLp, survivalCurve, conditionalSurvival, expectedMonths,
           prepareEligible, simulate, confusion };
});
