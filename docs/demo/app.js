/* targetbench demo: renders window.TARGETBENCH (from data.js). No network. */
(function () {
  "use strict";

  var CONDS = [
    { id: "llm_only", label: "LLM only", color: "var(--c-llm)" },
    { id: "rag", label: "RAG", color: "var(--c-rag)" },
    { id: "agent", label: "MCP agent", color: "var(--c-agent)" }
  ];
  var TEMPLATES = [
    ["all", "All question types"],
    ["datatype_score", "Datatype score"],
    ["top5_genetic", "Top-5 genetic targets"],
    ["compare_overall", "Compare overall score"],
    ["gwas_lead_l2g_gene", "GWAS lead L2G gene"],
    ["depmap_top_tissue", "DepMap top tissue"],
    ["perturb_top_neighbor", "Perturbation top neighbour"],
    ["perturb_effect_sign", "Perturbation effect sign"],
    ["multihop_gwas_essential", "Multi-hop GWAS + essential"]
  ];
  var TLABEL = {};
  TEMPLATES.forEach(function (t) { TLABEL[t[0]] = t[1]; });

  var $ = function (id) { return document.getElementById(id); };
  var statusEl = $("status");

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function clamp01(v) { return Math.min(1, Math.max(0, v)); }
  function pct(v, d) { return isNum(v) ? (v * 100).toFixed(d == null ? 0 : d) + "%" : "—"; }
  function fix(v, d) { return isNum(v) ? v.toFixed(d) : "—"; }
  function int(v) { return isNum(v) ? Math.round(v).toLocaleString("en-US") : "—"; }
  function na(s) { return s === "—" ? '<span class="na" title="Not available">—</span>' : s; }

  var data = window.TARGETBENCH;
  if (!data || data.schema !== 1 || !Array.isArray(data.rows) || !data.rows.length) {
    statusEl.textContent = "Results data (data.js) is missing or in an unexpected format, so nothing can be shown. The raw numbers are in docs/results/accuracy_by_template_test.csv.";
    statusEl.className = "status warn";
    return;
  }

  var index = {};
  var models = [];
  data.rows.forEach(function (r) {
    if (!r || typeof r.model !== "string") return;
    index[r.model + "|" + r.condition + "|" + r.template] = r;
    if (models.indexOf(r.model) < 0) models.push(r.model);
  });
  // Add any unexpected template names so nothing in the data is hidden.
  data.rows.forEach(function (r) {
    if (r && r.template && !(r.template in TLABEL)) {
      TLABEL[r.template] = r.template;
      TEMPLATES.push([r.template, r.template]);
    }
  });
  function get(m, c, t) { return index[m + "|" + c + "|" + t] || null; }

  if (!models.length) {
    statusEl.textContent = "Results data loaded, but no rows have a model name, so nothing can be shown.";
    statusEl.className = "status warn";
    return;
  }
  var state = { model: models[0], template: "all" };

  /* ---------- controls ---------- */
  var seg = $("model-seg");
  models.forEach(function (m) {
    var b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.model = m;
    b.textContent = m;
    b.addEventListener("click", function () { setModel(m); });
    seg.appendChild(b);
  });
  seg.addEventListener("keydown", function (e) {
    var i = models.indexOf(state.model), n = models.length;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") i = (i + 1) % n;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") i = (i - 1 + n) % n;
    else return;
    e.preventDefault();
    setModel(models[i]);
    seg.querySelector('[data-model="' + CSS.escape(models[i]) + '"]').focus();
  });

  var sel = $("template-select");
  TEMPLATES.forEach(function (t) {
    var o = document.createElement("option");
    o.value = t[0];
    o.textContent = t[1];
    sel.appendChild(o);
  });
  sel.addEventListener("change", function () { setTemplate(sel.value); });

  function setModel(m) { state.model = m; render(); }
  function setTemplate(t) { state.template = t; render(); }

  /* ---------- render ---------- */
  function renderCards() {
    var html = CONDS.map(function (c) {
      var r = get(state.model, c.id, state.template);
      var head = '<article class="card" style="--c:' + c.color + '"><h3>' + c.label + "</h3>";
      if (!r || !isNum(r.accuracy)) {
        return head + '<p class="big"><span class="na">—</span></p><p class="empty">No result recorded for this combination.</p></article>';
      }
      var lo = isNum(r.ci_low) ? r.ci_low : null, hi = isNum(r.ci_high) ? r.ci_high : null;
      var ci = lo != null && hi != null
        ? '<span class="ci" style="left:' + clamp01(lo) * 100 + "%;width:" + Math.max(0, clamp01(hi) - clamp01(lo)) * 100 + '%"></span>' : "";
      var ciText = lo != null && hi != null ? "95% CI " + pct(lo, 1) + " – " + pct(hi, 1) : "95% CI not available";
      var label = c.label + ": accuracy " + pct(r.accuracy, 1) + ", " + ciText + ", " + int(r.correct) + " of " + int(r.n) + " correct";
      return head +
        '<p class="big">' + (r.accuracy * 100).toFixed(0) + "<small>%</small></p>" +
        '<p class="sub">' + int(r.correct) + " / " + int(r.n) + " correct · " + ciText + "</p>" +
        '<div class="axis" role="img" aria-label="' + esc(label) + '"><span class="bar-fill" style="width:' + clamp01(r.accuracy) * 100 + '%"></span>' + ci + "</div>" +
        '<div class="ticks" aria-hidden="true"><span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div>' +
        deltaLine(c.id, r) + "</article>";
    }).join("");
    $("cards").innerHTML = html;
  }

  function deltaLine(cid, r) {
    if (cid === "llm_only") return '<p class="delta">Baseline: the model alone, no retrieval or tools.</p>';
    var base = get(state.model, cid === "rag" ? "llm_only" : "rag", state.template);
    if (!base || !isNum(base.accuracy)) return "";
    var d = (r.accuracy - base.accuracy) * 100;
    var overlap = isNum(r.ci_low) && isNum(base.ci_high) && isNum(r.ci_high) && isNum(base.ci_low) &&
      r.ci_low <= base.ci_high && base.ci_low <= r.ci_high;
    var vs = cid === "rag" ? "LLM only" : "RAG";
    return '<p class="delta">' + (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(0) + " points vs " + vs +
      (overlap ? " · intervals overlap" : " · intervals do not overlap") + "</p>";
  }

  function renderDetails() {
    var rows = CONDS.map(function (c) {
      var r = get(state.model, c.id, state.template) || {};
      var hits = isNum(r.evidence_hits) ? int(r.evidence_hits) + " / " + int(r.n) : "—";
      return "<tr><td><span class=\"cond\" style=\"--c:" + c.color + "\"><span class=\"dot\"></span>" + c.label + "</span></td>" +
        "<td>" + na(int(r.tokens)) + "</td><td>" + na(int(r.tokens_per_correct)) + "</td>" +
        "<td>" + na(fix(r.brier, 3)) + "</td><td>" + na(fix(r.ece, 3)) + "</td>" +
        "<td>" + na(hits) + "</td><td>" + na(pct(r.evidence_recall, 0)) + "</td></tr>";
    }).join("");
    $("details").innerHTML =
      "<caption class=\"skip\">Cost, calibration and evidence for " + esc(state.model) + ", " + esc(TLABEL[state.template]) + "</caption>" +
      "<thead><tr><th scope=\"col\">Condition</th><th scope=\"col\">Tokens (total)</th><th scope=\"col\">Tokens per correct</th>" +
      "<th scope=\"col\">Brier</th><th scope=\"col\">ECE</th><th scope=\"col\">Full evidence retrieved</th><th scope=\"col\">Mean evidence recall</th></tr></thead>" +
      "<tbody>" + rows + "</tbody>";
  }

  function renderGrid() {
    var head = "<thead><tr><th scope=\"col\">Question type</th><th scope=\"col\">n</th>" +
      CONDS.map(function (c) { return "<th scope=\"col\">" + c.label + "</th>"; }).join("") +
      "<th scope=\"col\">RAG evidence recall</th></tr></thead>";
    var body = TEMPLATES.map(function (t) {
      var id = t[0];
      var any = CONDS.map(function (c) { return get(state.model, c.id, id); });
      var n = (any.filter(Boolean)[0] || {}).n;
      var cells = CONDS.map(function (c, i) {
        var r = any[i];
        if (!r || !isNum(r.accuracy)) return '<td><span class="na">—</span></td>';
        return '<td><div class="cell" style="--c:' + c.color + '"><span>' + pct(r.accuracy) +
          '</span><span class="mini" aria-hidden="true"><span style="width:' + clamp01(r.accuracy) * 100 + '%"></span></span></div></td>';
      }).join("");
      var rag = any[1];
      var sel = id === state.template;
      return '<tr data-t="' + esc(id) + '" class="' + (id === "all" ? "all" : "") + (sel ? " sel" : "") + '"' + ">" +
        '<td><button type="button" class="rowbtn" aria-pressed="' + sel + '">' + esc(t[1]) + "</button></td>" +
        "<td>" + na(int(n)) + "</td>" + cells + "<td>" + na(rag ? pct(rag.evidence_recall) : "—") + "</td></tr>";
    }).join("");
    var g = $("grid");
    g.innerHTML = "<caption class=\"skip\">Accuracy by question type for " + esc(state.model) + "</caption>" + head + "<tbody>" + body + "</tbody>";
  }
  $("grid").addEventListener("click", function (e) {
    var tr = e.target.closest("tr[data-t]");
    if (tr) {
      setTemplate(tr.dataset.t);
      var btn = $("grid").querySelector('tr[data-t="' + CSS.escape(tr.dataset.t) + '"] .rowbtn');
      if (btn && e.target.closest(".rowbtn")) btn.focus({ preventScroll: true });
      $("acc-h").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    }
  });

  function renderInsights() {
    var m = state.model, out = [];
    var a = get(m, "agent", "all"), r = get(m, "rag", "all"), l = get(m, "llm_only", "all");
    if (a && r && l && isNum(a.accuracy) && isNum(r.accuracy) && isNum(l.accuracy)) {
      out.push("Across all question types, " + esc(m) + " scored " + pct(l.accuracy, 1) + " alone, " +
        pct(r.accuracy, 1) + " with RAG and " + pct(a.accuracy, 1) + " as an MCP agent (n = " + int(a.n) + " per condition).");
    }
    // Largest agent - RAG gap by template, computed from data.
    var best = null;
    TEMPLATES.forEach(function (t) {
      if (t[0] === "all") return;
      var ag = get(m, "agent", t[0]), rg = get(m, "rag", t[0]);
      if (!ag || !rg || !isNum(ag.accuracy) || !isNum(rg.accuracy)) return;
      var d = ag.accuracy - rg.accuracy;
      if (!best || d > best.d) best = { t: t[0], d: d, ag: ag, rg: rg };
    });
    if (best && best.d > 0) {
      var rec = isNum(best.rg.evidence_recall) ? " RAG retrieved on average " + pct(best.rg.evidence_recall) + " of the needed evidence there" +
        (isNum(best.rg.evidence_hits) ? ", and all of it for " + int(best.rg.evidence_hits) + " of " + int(best.rg.n) + " questions." : ".") : "";
      out.push("The largest agent-over-RAG gap is in " + esc(TLABEL[best.t]) + " (" +
        pct(best.rg.accuracy) + " → " + pct(best.ag.accuracy) + ")." + rec);
    }
    var tpcA = a && a.tokens_per_correct, tpcR = r && r.tokens_per_correct;
    if (isNum(tpcA) && isNum(tpcR)) {
      out.push("Token cost per correct answer, all types: " + int(tpcR) + " for RAG vs " + int(tpcA) + " for the agent.");
    }
    $("insights").innerHTML = out.map(function (s) { return "<li>" + s + "</li>"; }).join("") ||
      '<li class="empty">Not enough data for a summary for this model.</li>';
  }

  function render() {
    Array.prototype.forEach.call(seg.children, function (b) {
      var on = b.dataset.model === state.model;
      b.setAttribute("aria-checked", on);
      b.tabIndex = on ? 0 : -1;
    });
    sel.value = state.template;
    renderCards(); renderDetails(); renderGrid(); renderInsights();
    statusEl.className = "status";
    statusEl.textContent = "Showing " + state.model + " · " + TLABEL[state.template] + ".";
  }

  $("meta").textContent = data.rows.length + " result rows loaded from data.js (schema " + data.schema + "). Proportions shown as percentages; intervals are Wilson 95%.";
  render();
})();
