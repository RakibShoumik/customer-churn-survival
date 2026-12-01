/* Customer Churn Lab — dashboard logic. Model math lives in model.js (tested against Python). */
(function () {
  "use strict";
  const M = window.ChurnModel;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  let D = null;        // dashboard.json
  let PREP = null;     // eligible customers for the simulator
  const drawn = {};    // tab -> rendered at least once

  // ---------- formatting ----------
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  const money = (v) => (v < 0 ? "−$" : "$") + Math.round(Math.abs(v)).toLocaleString("en-US");
  const int = (v) => Math.round(v).toLocaleString("en-US");
  const pval = (p) => (p < 0.001 ? "p < 0.001" : "p = " + p.toFixed(3));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ---------- theme-aware chart styling ----------
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const color = (i) => css("--series-" + (i + 1));
  function hexA(hex, a) {
    const h = hex.replace("#", "");
    const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
  function merge(a, b) {
    const out = Array.isArray(a) ? a.slice() : { ...a };
    for (const k in b) {
      out[k] = b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) && a[k] && typeof a[k] === "object"
        ? merge(a[k], b[k]) : b[k];
    }
    return out;
  }
  function layout(extra = {}) {
    const axis = {
      gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false, ticks: "",
      tickfont: { color: css("--text-3"), size: 11 }, title: { font: { color: css("--text-2"), size: 12 }, standoff: 8 },
      automargin: true,
    };
    return merge({
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
      font: { family: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif', color: css("--text-2"), size: 12 },
      margin: { l: 56, r: 16, t: 36, b: 48 },
      xaxis: axis, yaxis: axis,
      hoverlabel: { bgcolor: css("--surface-raised"), bordercolor: css("--axis"), font: { color: css("--text-1"), size: 12 } },
      legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { color: css("--text-2"), size: 12 } },
      hovermode: "closest",
    }, extra);
  }
  const CONFIG = { displayModeBar: false, responsive: true };
  const plot = (id, traces, lay) => Plotly.react(id, traces, layout(lay), CONFIG);

  function stepLine(x, y, name, c, extra = {}) {
    return { x, y, name, type: "scatter", mode: "lines", line: { color: c, width: 2, shape: "hv" }, ...extra };
  }
  function band(x, lo, hi, c, group) {
    return [
      { x, y: lo, type: "scatter", mode: "lines", line: { width: 0, shape: "hv" }, hoverinfo: "skip", showlegend: false, legendgroup: group },
      { x, y: hi, type: "scatter", mode: "lines", line: { width: 0, shape: "hv" }, fill: "tonexty", fillcolor: hexA(c, 0.12), hoverinfo: "skip", showlegend: false, legendgroup: group },
    ];
  }
  const pctAxis = { tickformat: ".0%", range: [0, 1.02] };

  // ---------- tabs ----------
  const TABS = ["overview", "survival", "drivers", "models", "score", "segments", "simulator", "method"];
  const RENDER = {};
  function show(tab) {
    if (!TABS.includes(tab)) tab = "overview";
    $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    $$(".panel").forEach((p) => (p.hidden = p.id !== "tab-" + tab));
    if (RENDER[tab]) RENDER[tab]();
    drawn[tab] = true;
    // Plotly sizes to visible containers; nudge after the panel becomes visible.
    requestAnimationFrame(() => $$("#tab-" + tab + " .js-plotly-plot").forEach((el) => Plotly.Plots.resize(el)));
  }
  function currentTab() { return (location.hash || "#overview").slice(1); }

  // ---------- 1. Overview ----------
  RENDER.overview = function () {
    const o = D.overview;
    $("#ov-rate").textContent = pct(o.churn_rate);
    $("#ov-rate-note").textContent = `${int(o.churned)} of ${int(o.n)} customers left in the most recent month of data.`;
    const tiles = [
      ["Customers", int(o.n), "in the data set"],
      ["Monthly revenue lost", money(o.monthly_revenue_lost), pct(o.monthly_revenue_lost / o.monthly_revenue) + " of all monthly charges"],
      ["Median tenure of leavers", o.median_tenure_churned + " months", "half of leavers go within this time"],
      ["Still active after 12 months", pct(o.km.s12), "Kaplan-Meier estimate"],
    ];
    $("#ov-tiles").innerHTML = tiles.map(([l, v, n]) =>
      `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div><div class="note">${n}</div></div>`).join("");
    $("#ov-findings").innerHTML = D.findings.map((f) => `<li>${esc(f)}</li>`).join("");
    const m = D.survival.months, k = o.km, c = color(0);
    plot("ov-km", [
      ...band(m, k.lo, k.hi, c, "all"),
      stepLine(m, k.survival, "All customers", c, { hovertemplate: "Month %{x}<br>%{y:.1%} still active<extra></extra>", showlegend: false }),
    ], { xaxis: { title: { text: "Months since joining" } }, yaxis: { ...pctAxis, title: { text: "Still active" } }, margin: { t: 12 }, hovermode: "x" });
  };

  // ---------- 2. Survival explorer ----------
  function svSetup() {
    const sel = $("#sv-var");
    sel.innerHTML = D.survival.variables.map((v, i) => `<option value="${i}">${esc(v.label)}</option>`).join("");
    sel.addEventListener("change", RENDER.survival);
    $("#sv-ci").addEventListener("change", RENDER.survival);
  }
  RENDER.survival = function () {
    const v = D.survival.variables[+$("#sv-var").value];
    const m = D.survival.months, showCI = $("#sv-ci").checked;
    const traces = [];
    v.groups.forEach((g, i) => {
      const c = color(i);
      if (showCI) traces.push(...band(m, g.lo, g.hi, c, g.level));
      traces.push(stepLine(m, g.survival, g.level, c, {
        legendgroup: g.level,
        hovertemplate: `<b>${esc(g.level)}</b><br>Month %{x}: %{y:.1%} still active<extra></extra>`,
      }));
    });
    plot("sv-chart", traces, { xaxis: { title: { text: "Months since joining" } }, yaxis: { ...pctAxis, title: { text: "Still active" } }, hovermode: "x unified" });
    const sig = v.logrank_p < 0.05;
    $("#sv-test").innerHTML = `<span class="status ${sig ? "warn" : "good"}">${sig ? "Curves differ" : "No clear difference"}</span> ` +
      `Log-rank test: chi-square ${v.logrank_chi2.toLocaleString("en-US")} with ${v.logrank_df} degree${v.logrank_df > 1 ? "s" : ""} of freedom, ${pval(v.logrank_p)}. ` +
      (sig ? "The gap between these groups is very unlikely to be chance." : "Any gap between these groups could easily be chance.");
    const med = (g) => (g.median === null ? "not reached by month 72" : g.median + " months");
    $("#sv-table").innerHTML = `<thead><tr><th>Group</th><th class="r">Customers</th><th class="r">Left</th><th class="r">Active at 12 months</th><th class="r">Active at 24 months</th><th class="r">Active at 72 months</th><th>Median time to leave</th></tr></thead><tbody>` +
      v.groups.map((g, i) => `<tr><td><span class="key" style="background:${color(i)}"></span>${esc(g.level)}</td><td class="r">${int(g.n)}</td><td class="r">${pct(g.churn_rate)}</td><td class="r">${pct(g.s12)}</td><td class="r">${pct(g.s24)}</td><td class="r">${pct(g.s72)}</td><td>${med(g)}</td></tr>`).join("") + "</tbody>";
  };

  // ---------- 3. Drivers ----------
  RENDER.drivers = function () {
    let rows = D.cox.hazard_ratios.slice();
    if ($("#dr-contract").checked) rows = rows.concat(D.cox.contract_unstratified.map((r) => ({ ...r, label: r.label + " *" })));
    rows.sort((a, b) => a.hr - b.hr);
    const col = (r) => (r.lo > 1 ? color(7) : r.hi < 1 ? color(0) : css("--text-3"));
    plot("dr-forest", [{
      type: "scatter", mode: "markers",
      x: rows.map((r) => r.hr), y: rows.map((r) => r.label),
      error_x: { type: "data", symmetric: false, array: rows.map((r) => r.hi - r.hr), arrayminus: rows.map((r) => r.hr - r.lo), color: css("--text-3"), thickness: 1.5, width: 0 },
      marker: { size: 10, color: rows.map(col), line: { color: css("--surface"), width: 2 } },
      customdata: rows.map((r) => [r.lo, r.hi, pval(r.p)]),
      hovertemplate: "<b>%{y}</b><br>Hazard ratio %{x:.2f} (95% CI %{customdata[0]:.2f}–%{customdata[1]:.2f})<br>%{customdata[2]}<extra></extra>",
      showlegend: false,
    }], {
      xaxis: { type: "log", title: { text: "Hazard ratio (log scale)" }, tickvals: [0.05, 0.1, 0.25, 0.5, 1, 2], ticktext: ["0.05", "0.1", "0.25", "0.5", "1", "2"] },
      yaxis: { automargin: true, tickfont: { size: 11, color: css("--text-2") }, gridcolor: "rgba(0,0,0,0)" },
      shapes: [{ type: "line", x0: 1, x1: 1, y0: 0, y1: 1, yref: "paper", line: { color: css("--text-3"), width: 1 } }],
      margin: { l: 8, t: 8 },
    });
    const fails = D.cox.ph_violations;
    const cp = D.cox.ph_test_unstratified.find((r) => r.feature === "Contract=One year");
    $("#dr-ph").innerHTML = `A Cox model assumes each factor's effect is constant over time. The Schoenfeld residual test rejects this for the one-year contract (${pval(cp.p)}): its protection is strong early and fades as the contract ends. So the main model gives each contract type its own baseline curve ("stratification"), and the chart shows the other factors. Tick the box above to see contract hazard ratios from the simpler unstratified model (marked *), read as averages over time. Test concordance: stratified ${D.cox.concordance_test.stratified.toFixed(3)}, unstratified ${D.cox.concordance_test.unstratified.toFixed(3)}.`;
    const imp = D.classifier.importance;
    $("#dr-imp-note").textContent = `Permutation importance for ${imp.model.toLowerCase()}: how much the test ROC AUC (area under the curve) drops when one input is shuffled. Bigger drop = more important.`;
    const top = imp.rows.slice(0, 12).reverse();
    plot("dr-imp", [{
      type: "bar", orientation: "h", x: top.map((r) => r.auc_drop), y: top.map((r) => r.label),
      marker: { color: color(0), cornerradius: 4 }, width: 0.6,
      error_x: { type: "data", array: top.map((r) => r.sd), color: css("--text-3"), thickness: 1, width: 3 },
      hovertemplate: "<b>%{y}</b><br>AUC drop %{x:.4f}<extra></extra>", showlegend: false,
    }], { xaxis: { title: { text: "Drop in ROC AUC when shuffled" }, tickformat: ".3f" }, yaxis: { gridcolor: "rgba(0,0,0,0)", tickfont: { size: 11, color: css("--text-2") } }, margin: { l: 8, t: 8 }, bargap: 0.35 });
  };

  // ---------- 4. Models ----------
  function mdSetup() {
    const sel = $("#th-model");
    sel.innerHTML = D.classifier.models.map((m) => `<option>${esc(m.name)}</option>`).join("");
    sel.value = D.classifier.dashboard_model;
    sel.addEventListener("change", RENDER.models);
    $("#th-slider").addEventListener("input", RENDER.models);
  }
  RENDER.models = function () {
    const C = D.classifier;
    const best = (k, lower) => C.models.reduce((a, b) => ((lower ? b[k] < a[k] : b[k] > a[k]) ? b : a))[k];
    const cell = (m, k, lower, d = 3) => `<td class="r">${m[k] === best(k, lower) ? "<b>" + m[k].toFixed(d) + "</b>" : m[k].toFixed(d)}</td>`;
    $("#md-table").innerHTML = `<thead><tr><th>Model</th><th class="r">Cross-validated ROC AUC</th><th class="r">Test ROC AUC</th><th class="r">Test average precision</th><th class="r">Brier score (lower is better)</th><th class="r">Log loss (lower is better)</th></tr></thead><tbody>` +
      C.models.map((m, i) => `<tr><td><span class="key" style="background:${color(i)}"></span>${esc(m.name)}</td><td class="r">${m.cv_auc_mean.toFixed(3)} ± ${m.cv_auc_sd.toFixed(3)}</td>${cell(m, "test_auc")}${cell(m, "test_ap")}${cell(m, "brier", true)}${cell(m, "log_loss", true)}</tr>`).join("") +
      `</tbody><caption class="small muted" style="caption-side:bottom;text-align:left;padding-top:8px">Best value in each column in bold. Training customers: ${int(C.n_train)}; test customers: ${int(C.n_test)}.</caption>`;
    const diag = { x: [0, 1], y: [0, 1], type: "scatter", mode: "lines", line: { color: css("--axis"), width: 1 }, hoverinfo: "skip", showlegend: false };
    plot("md-roc", [diag, ...C.models.map((m, i) => ({
      x: m.roc.fpr, y: m.roc.tpr, name: `${m.name} (${m.test_auc.toFixed(3)})`, type: "scatter", mode: "lines",
      line: { color: color(i), width: 2 }, hovertemplate: `${esc(m.name)}<br>False positive rate %{x:.2f}<br>True positive rate %{y:.2f}<extra></extra>`,
    }))], { xaxis: { title: { text: "False positive rate" }, range: [0, 1] }, yaxis: { title: { text: "True positive rate" }, range: [0, 1.02] } });
    plot("md-cal", [diag, ...C.models.map((m, i) => ({
      x: m.calibration.pred, y: m.calibration.obs, name: m.name, type: "scatter", mode: "lines+markers",
      line: { color: color(i), width: 2 }, marker: { size: 8, color: color(i), line: { color: css("--surface"), width: 2 } },
      hovertemplate: `${esc(m.name)}<br>Predicted %{x:.0%}<br>Actually left %{y:.0%}<extra></extra>`,
    }))], { xaxis: { title: { text: "Predicted chance of leaving" }, tickformat: ".0%", range: [0, 0.9] }, yaxis: { title: { text: "Share who actually left" }, tickformat: ".0%", range: [0, 0.9] } });

    // Threshold explorer
    const name = $("#th-model").value, t = +$("#th-slider").value;
    const y = C.test.y, p = C.test.p[name];
    const r = M.confusion(y, p, t);
    $("#th-val").textContent = pct(t, 0);
    $("#th-cm").innerHTML = `<div class="h"></div><div class="h">Flagged to leave</div><div class="h">Not flagged</div>
      <div class="h" style="text-align:right">Actually left</div><div><span class="v">${int(r.tp)}</span>caught</div><div><span class="v">${int(r.fn)}</span>missed</div>
      <div class="h" style="text-align:right">Actually stayed</div><div><span class="v">${int(r.fp)}</span>false alarms</div><div><span class="v">${int(r.tn)}</span>correctly ignored</div>`;
    $("#th-metrics").innerHTML = [["Precision", r.precision, "of flagged customers really left"], ["Recall", r.recall, "of leavers were flagged"], ["F1 score", r.f1, "balance of the two"], ["Accuracy", r.accuracy, "of all test customers correct"]]
      .map(([l, v, n]) => `<div class="tile"><div class="label">${l}</div><div class="value" style="font-size:1.3rem">${pct(v)}</div><div class="note">${n}</div></div>`).join("");
    const ts = [], pr = [], rc = [], f1 = [];
    for (let k = 0.05; k <= 0.951; k += 0.01) { const c = M.confusion(y, p, k); ts.push(k); pr.push(c.tp + c.fp ? c.precision : null); rc.push(c.recall); f1.push(c.f1); }
    const line = (yv, n, i) => ({ x: ts, y: yv, name: n, type: "scatter", mode: "lines", line: { color: color(i), width: 2 }, hovertemplate: `${n} %{y:.1%}<extra></extra>` });
    plot("th-chart", [line(pr, "Precision", 0), line(rc, "Recall", 1), line(f1, "F1 score", 2)], {
      xaxis: { title: { text: "Threshold" }, tickformat: ".0%" }, yaxis: { ...pctAxis }, hovermode: "x unified",
      shapes: [{ type: "line", x0: t, x1: t, y0: 0, y1: 1, yref: "paper", line: { color: css("--text-3"), width: 1 } }],
    });
  };

  // ---------- 5. Scorer ----------
  const BIN_LABELS = {
    SeniorCitizen: "Senior citizen", Partner: "Has a partner", Dependents: "Has dependents", is_male: "Male",
    PhoneService: "Phone service", MultipleLines: "Multiple phone lines", OnlineSecurity: "Online security",
    OnlineBackup: "Online backup", DeviceProtection: "Device protection", TechSupport: "Tech support",
    StreamingTV: "Streaming TV", StreamingMovies: "Streaming movies", PaperlessBilling: "Paperless billing",
  };
  const ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
  const PRESETS = {
    risky: { tenure: 2, MonthlyCharges: 85, Contract: "Month-to-month", InternetService: "Fiber optic", PaymentMethod: "Electronic check", PaperlessBilling: 1, PhoneService: 1, StreamingTV: 1 },
    loyal: { tenure: 60, MonthlyCharges: 65, Contract: "Two year", InternetService: "DSL", PaymentMethod: "Credit card (automatic)", Partner: 1, Dependents: 1, PhoneService: 1, MultipleLines: 1, OnlineSecurity: 1, OnlineBackup: 1, TechSupport: 1 },
    average: { tenure: 29, MonthlyCharges: 70, Contract: "Month-to-month", InternetService: "Fiber optic", PaymentMethod: "Bank transfer (automatic)", Partner: 1, PhoneService: 1, PaperlessBilling: 1, OnlineBackup: 1 },
  };
  function scSetup() {
    const f = $("#sc-form"), cat = D.features.categorical;
    for (const k of Object.keys(cat)) f.elements[k].innerHTML = cat[k].map((l) => `<option>${esc(l)}</option>`).join("");
    $("#sc-checks").innerHTML = D.features.binary.map((b) => `<label><input type="checkbox" name="${b}"> ${BIN_LABELS[b] || b}</label>`).join("");
    f.addEventListener("input", RENDER.score);
    $$("[data-preset]").forEach((b) => b.addEventListener("click", () => { applyPreset(PRESETS[b.dataset.preset]); RENDER.score(); }));
    applyPreset(PRESETS.risky);
  }
  function applyPreset(p) {
    const f = $("#sc-form");
    for (const b of D.features.binary) f.elements[b].checked = !!p[b];
    for (const k of ["tenure", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod"]) f.elements[k].value = p[k];
  }
  function readCustomer() {
    const f = $("#sc-form"), c = {};
    c.tenure = +f.elements.tenure.value; c.MonthlyCharges = +f.elements.MonthlyCharges.value;
    for (const k of Object.keys(D.features.categorical)) c[k] = f.elements[k].value;
    for (const b of D.features.binary) c[b] = f.elements[b].checked ? 1 : 0;
    // Add-ons need internet; multiple lines needs phone service. Keep the form consistent.
    const noNet = c.InternetService === "No";
    ADDONS.forEach((a) => { f.elements[a].disabled = noNet; if (noNet) c[a] = 0; });
    f.elements.MultipleLines.disabled = !c.PhoneService; if (!c.PhoneService) c.MultipleLines = 0;
    return c;
  }
  function reasonLabel(group, c) {
    const yn = (v) => (v ? "Yes" : "No");
    if (group === "tenure") return `Tenure: ${c.tenure} months`;
    if (group === "MonthlyCharges") return `Monthly charge: $${c.MonthlyCharges}`;
    if (D.features.categorical[group]) return `${group === "InternetService" ? "Internet" : group === "PaymentMethod" ? "Payment" : "Contract"}: ${c[group]}`;
    if (group === "is_male") return `Gender: ${c.is_male ? "Male" : "Female"}`;
    return `${BIN_LABELS[group] || group}: ${yn(c[group])}`;
  }
  RENDER.score = function () {
    const c = readCustomer();
    $("#sc-tenure-v").textContent = c.tenure + " months";
    $("#sc-monthly-v").textContent = "$" + c.MonthlyCharges;
    const L = M.logistic(D.classifier.logistic, c);
    $("#sc-prob").textContent = pct(L.p);
    const band = L.p >= 0.5 ? ["bad", "High risk"] : L.p >= 0.25 ? ["warn", "Medium risk"] : ["good", "Low risk"];
    $("#sc-band").innerHTML = `<span class="status ${band[0]}">${band[1]}</span>`;

    const lp = M.coxLp(D.cox, c);
    const H = D.cox.baseline.H[c.Contract];
    const s12 = M.conditionalSurvival(H, lp, c.tenure, 12);
    $("#sc-s12").textContent = pct(s12);
    $("#sc-s12-note").textContent = c.tenure + 12 > D.cox.baseline.observed_until ? "uses risk extended past month 72" : `from month ${c.tenure} to month ${c.tenure + 12}`;
    $("#sc-rev").textContent = money(c.MonthlyCharges * M.expectedMonths(H, lp, c.tenure, 12));

    const m = D.survival.months;
    const curve = M.survivalCurve(D.cox, c.Contract, lp, 72);
    plot("sc-curve", [
      stepLine(m, D.overview.km.survival, "All customers (Kaplan-Meier)", css("--text-3"), { hovertemplate: "All customers: %{y:.1%}<extra></extra>" }),
      stepLine(m, curve, "This customer (Cox model)", color(0), { hovertemplate: "This customer: %{y:.1%}<extra></extra>" }),
      { x: [c.tenure], y: [curve[c.tenure]], type: "scatter", mode: "markers", name: "Today", marker: { size: 10, color: color(0), line: { color: css("--surface"), width: 2 } }, hovertemplate: "Today, month %{x}<extra></extra>", showlegend: false },
    ], { xaxis: { title: { text: "Months since joining" } }, yaxis: { ...pctAxis }, hovermode: "x unified", margin: { b: 44 } });

    // Reasons: sum contributions back to the original variable.
    const groups = {};
    L.contributions.forEach(({ col, value }) => {
      const g = col === "log_tenure" ? "tenure" : col.includes("=") ? col.split("=")[0] : col;
      groups[g] = (groups[g] || 0) + value;
    });
    const top = Object.entries(groups).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 8).reverse();
    plot("sc-reasons", [{
      type: "bar", orientation: "h", x: top.map((t) => t[1]), y: top.map((t) => reasonLabel(t[0], c)),
      marker: { color: top.map((t) => (t[1] > 0 ? color(7) : color(0))), cornerradius: 4 }, width: 0.6,
      hovertemplate: "<b>%{y}</b><br>%{x:+.2f} log-odds<extra></extra>", showlegend: false,
    }], {
      xaxis: { title: { text: "← lowers risk      raises risk →" }, zeroline: true, zerolinecolor: css("--text-3"), zerolinewidth: 1 },
      yaxis: { gridcolor: "rgba(0,0,0,0)", tickfont: { size: 11, color: css("--text-2") } }, margin: { l: 8, t: 8 }, bargap: 0.35,
    });
  };

  // ---------- 6. Segments ----------
  RENDER.segments = function () {
    const S = D.segments;
    $("#sg-intro").textContent = `k-means clustering on tenure, monthly charge, number of add-on services and contract length (all standardised). Silhouette scores for 2 to 7 groups: ${Object.entries(S.silhouette).map(([k, v]) => `${k} groups ${v.toFixed(2)}`).join(", ")}. The best score with at least 3 groups was ${S.k} groups.`;
    const contracts = D.features.categorical.Contract;
    const ramp = ["#86b6ef", "#2a78d6", "#184f95"]; // ordinal blue ramp: longer contract = darker
    $("#sg-cards").innerHTML = S.profiles.map((p, i) => `
      <div class="card">
        <h3><span class="dot" style="background:${color(i)}"></span>${esc(p.name)}</h3>
        <p class="muted small">${int(p.n)} customers (${pct(p.share, 0)})</p>
        <div class="grid g2" style="gap:8px;margin-top:8px">
          <div class="tile"><div class="label">Churn rate</div><div class="value" style="font-size:1.3rem">${pct(p.churn_rate)}</div></div>
          <div class="tile"><div class="label">Average tenure</div><div class="value" style="font-size:1.3rem">${p.tenure} mo</div></div>
          <div class="tile"><div class="label">Average monthly charge</div><div class="value" style="font-size:1.3rem">$${p.monthly.toFixed(0)}</div></div>
          <div class="tile"><div class="label">Average add-ons</div><div class="value" style="font-size:1.3rem">${p.addons.toFixed(1)}</div></div>
        </div>
        <div class="small muted" style="margin-top:10px">Contract mix</div>
        <div class="bar-thin" role="img" aria-label="${contracts.map((c) => `${c} ${pct(p.contract_mix[c] || 0, 0)}`).join(", ")}">
          ${contracts.map((c, j) => `<span title="${c}: ${pct(p.contract_mix[c] || 0, 0)}" style="width:${(p.contract_mix[c] || 0) * 100}%;background:${ramp[j]}"></span>`).join("")}
        </div>
        <div class="legend-inline small">${contracts.map((c, j) => `<span><span class="dot" style="background:${ramp[j]}"></span>${c} ${pct(p.contract_mix[c] || 0, 0)}</span>`).join("")}</div>
      </div>`).join("");

    const P = S.points, only = $("#sg-churned").checked;
    const traces = S.profiles.map((p, s) => {
      const x = [], y = [];
      for (let i = 0; i < P.seg.length; i++) {
        if (P.seg[i] !== s || (only && !P.churned[i])) continue;
        x.push(P.tenure[i] + ((i * 0.6180339887) % 1 - 0.5) * 0.8); // deterministic jitter: tenure is whole months
        y.push(P.monthly[i]);
      }
      return { x, y, name: p.name, type: "scattergl", mode: "markers", marker: { size: 5, color: color(s), opacity: 0.55 },
        hovertemplate: `${esc(p.name)}<br>Tenure %{x:.0f} months<br>$%{y:.2f} per month<extra></extra>` };
    });
    plot("sg-scatter", traces, { xaxis: { title: { text: "Tenure (months)" } }, yaxis: { title: { text: "Monthly charge ($)" } }, legend: { y: 1.02 } });
    const v = D.survival.variables.find((x) => x.key === "segment"), m = D.survival.months;
    plot("sg-km", v.groups.map((g, i) => stepLine(m, g.survival, g.level, color(i), { hovertemplate: `${esc(g.level)}: %{y:.1%}<extra></extra>` })),
      { xaxis: { title: { text: "Months since joining" } }, yaxis: { ...pctAxis, title: { text: "Still active" } }, hovermode: "x unified" });
  };

  // ---------- 7. Retention simulator ----------
  let simTarget = "model", simQueued = false;
  function simSetup() {
    PREP = M.prepareEligible(D);
    $$("#sim-target button").forEach((b) => b.addEventListener("click", () => {
      simTarget = b.dataset.v;
      $$("#sim-target button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      queueSim();
    }));
    ["sim-share", "sim-discount", "sim-accept", "sim-cost", "sim-offer", "sim-horizon"].forEach((id) => $("#" + id).addEventListener("input", queueSim));
    $("#sim-caveat").innerHTML = `<b>Read this as a scenario, not a promise.</b> It assumes a customer who accepts then behaves like existing customers on the offered contract, with the same tenure and other details. Customers who choose long contracts may simply be more loyal people, so the true effect is probably smaller. Months past 72 use extended risk. Only month-to-month customers who are still active (${int(PREP.n)}) are eligible.`;
  }
  function queueSim() { if (!simQueued) { simQueued = true; requestAnimationFrame(() => { simQueued = false; RENDER.simulator(); }); } }
  function simOpts() {
    return {
      share: +$("#sim-share").value, targeting: simTarget, accept: +$("#sim-accept").value,
      discount: +$("#sim-discount").value, offer: $("#sim-offer").value, cost: +$("#sim-cost").value, horizon: +$("#sim-horizon").value,
    };
  }
  RENDER.simulator = function () {
    const o = simOpts();
    $("#sim-share-v").textContent = pct(o.share, 0);
    $("#sim-discount-v").textContent = pct(o.discount, 0);
    $("#sim-accept-v").textContent = pct(o.accept, 0);
    $("#sim-cost-v").textContent = "$" + o.cost;
    const r = M.simulate(D, PREP, o);
    const netCls = r.net > 0 ? "good" : r.net < 0 ? "bad" : "warn";
    const tiles = [
      ["Customers contacted", int(r.targeted), `of ${int(r.eligible)} eligible`],
      ["Expected leavers kept", r.customersSaved.toFixed(0), `of ${r.expectedLeaversWithout.toFixed(0)} expected to leave within ${o.horizon} months`],
      ["Extra revenue after discount", money(r.revenueGain), `over ${o.horizon} months`],
      ["Campaign cost", money(r.campaignCost), `$${o.cost} × ${int(r.targeted)} contacts`],
      ["Net value", money(r.net), `<span class="status ${netCls}">${r.net > 0 ? "Worth doing" : r.net < 0 ? "Loses money" : "Break-even"}</span>`],
      ["Return on investment", r.roi === null ? "—" : pct(r.roi, 0), "net value ÷ campaign cost"],
    ];
    $("#sim-tiles").innerHTML = tiles.map(([l, v, n]) => `<div class="card tile"><div class="label">${l}</div><div class="value">${v}</div><div class="note">${n}</div></div>`).join("");

    const shares = [], byModel = [], byRandom = [];
    for (let s = 0; s <= 1.0001; s += 0.05) {
      shares.push(s);
      byModel.push(M.simulate(D, PREP, { ...o, share: s, targeting: "model" }).net);
      byRandom.push(M.simulate(D, PREP, { ...o, share: s, targeting: "random" }).net);
    }
    const bestIdx = byModel.indexOf(Math.max(...byModel));
    plot("sim-curve", [
      { x: shares, y: byModel, name: "Highest risk first", type: "scatter", mode: "lines", line: { color: color(0), width: 2 }, hovertemplate: "Contact %{x:.0%}: net %{y:$,.0f}<extra>Highest risk first</extra>" },
      { x: shares, y: byRandom, name: "Random", type: "scatter", mode: "lines", line: { color: color(1), width: 2 }, hovertemplate: "Contact %{x:.0%}: net %{y:$,.0f}<extra>Random</extra>" },
      { x: [o.share], y: [r.net], type: "scatter", mode: "markers", marker: { size: 11, color: color(o.targeting === "model" ? 0 : 1), line: { color: css("--surface"), width: 2 } }, showlegend: false, hovertemplate: "Your setting<extra></extra>" },
    ], {
      xaxis: { title: { text: "Share of month-to-month customers contacted" }, tickformat: ".0%" },
      yaxis: { title: { text: "Net value" }, tickprefix: "$", tickformat: ",.0f", zeroline: true, zerolinecolor: css("--text-3"), zerolinewidth: 1 },
      annotations: byModel[bestIdx] > 0 ? [{ x: shares[bestIdx], y: byModel[bestIdx], text: `Best: contact ${pct(shares[bestIdx], 0)}`, showarrow: true, arrowhead: 0, arrowcolor: css("--text-3"), ax: 0, ay: -26, font: { size: 11, color: css("--text-2") } }] : [],
    });
  };

  // ---------- 8. Method ----------
  RENDER.method = function () {
    const C = D.classifier;
    $("#mt-steps").innerHTML = [
      `Load ${int(D.overview.n)} customers; fix 11 blank total charges for brand-new customers (tenure 0, so total charge = $0).`,
      `Kaplan-Meier curves and log-rank tests for ${D.survival.variables.length} customer groupings.`,
      `Cox proportional hazards model with a small ridge penalty (0.01), stratified by contract after the proportional hazards test failed for contract.`,
      `Three classifiers (logistic regression, random forest, gradient boosting) on a stratified 75/25 train-test split with 5-fold cross-validation; best by cross-validation: ${esc(C.best_by_cv)}.`,
      `k-means segmentation (k chosen by silhouette score) on four standardised behaviour features.`,
      `Export everything to one JSON file. The browser re-implements the logistic regression and Cox formulas in model.js; automated tests check they match Python to 4 decimal places.`,
    ].map((s) => `<li>${s}</li>`).join("");
  };

  // ---------- boot ----------
  function setupTheme() {
    const btn = $("#theme-btn");
    const effective = () => document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const label = () => (btn.textContent = effective() === "dark" ? "Light mode" : "Dark mode");
    try { const saved = localStorage.getItem("churn-theme"); if (saved) document.documentElement.dataset.theme = saved; } catch (e) { /* storage blocked */ }
    label();
    const redraw = () => { label(); for (const k in drawn) drawn[k] = false; show(currentTab()); };
    btn.addEventListener("click", () => {
      const next = effective() === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("churn-theme", next); } catch (e) { /* storage blocked */ }
      redraw();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  }

  async function boot() {
    try {
      const res = await fetch("data/dashboard.json");
      if (!res.ok) throw new Error("HTTP " + res.status);
      D = await res.json();
    } catch (e) {
      $("#loading").textContent = "Could not load data/dashboard.json. Open this page through a web server (see README), not by double-clicking the file.";
      return;
    }
    if (!window.Plotly) { $("#loading").textContent = "The chart library did not load. Check your internet connection and refresh."; return; }
    $("#loading").remove();
    $("#ft-date").textContent = D.meta.generated;
    svSetup(); mdSetup(); scSetup(); simSetup();
    $("#dr-contract").addEventListener("change", RENDER.drivers);
    $("#sg-churned").addEventListener("change", RENDER.segments);
    $$(".tab").forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.tab; }));
    window.addEventListener("hashchange", () => show(currentTab()));
    setupTheme();
    show(currentTab());
  }
  document.addEventListener("DOMContentLoaded", boot);
})();
