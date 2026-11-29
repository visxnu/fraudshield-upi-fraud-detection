// FraudShield dashboard: polls the API and renders. All server text goes through textContent / esc().
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rupees = (n) => "₹" + Number(n).toLocaleString("en-IN");
const pct = (x) => (x == null ? "–" : (x * 100).toFixed(1) + "%");

let apiKey = "";
try { apiKey = sessionStorage.getItem("fs-key") || ""; } catch { /* storage unavailable */ }

async function api(path, opts = {}) {
  const headers = { "Content-Type": "application/json", ...(apiKey ? { "X-API-Key": apiKey } : {}) };
  let res = await fetch(path, { ...opts, headers });
  if (res.status === 401) {                       // server requires a key for actions: ask once
    const k = window.prompt("This action needs the API key (X-API-Key):");
    if (!k) throw new Error("API key required");
    apiKey = k;
    try { sessionStorage.setItem("fs-key", k); } catch { /* ignore */ }
    res = await fetch(path, { ...opts, headers: { ...headers, "X-API-Key": k } });
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : res.statusText);
  }
  return res.json();
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 3500);
}

// ---------------------------------------------------------------- stats + chart
async function refreshStats() {
  const s = await api("/stats");
  const d = s.decisions, flagged = d.review + d.block;
  $("s-total").textContent = s.total.toLocaleString("en-IN");
  $("s-flagged").textContent = `${flagged} flagged · ${d.block} blocked`;
  const acc = s.replay_accuracy;
  $("s-recall").textContent = acc ? pct(acc.recall) : "–";
  $("s-caught").textContent = acc ? `${acc.fraud_caught} caught · ${acc.fraud_missed} missed` : "waiting for fraud…";
  $("s-precision").textContent = acc ? pct(acc.precision) : "–";
  $("s-false").textContent = acc ? `${acc.false_alarms} false alarms` : "";
  $("s-latency").textContent = s.latency_ms.p50.toFixed(2) + " ms";
  $("s-latency-sub").textContent = `p99 ${s.latency_ms.p99.toFixed(2)} ms`;
  const a = s.analysts;
  $("s-labels").textContent = a.resolved;
  $("s-labels-sub").textContent = a.resolved
    ? `${a.confirmed_fraud} fraud · ${a.marked_legit} legit` + (a.analyst_accuracy != null ? ` · ${pct(a.analyst_accuracy)} right` : "")
    : "none yet";

  const max = Math.max(1, ...s.timeline.map((m) => m.review + m.block));
  $("chart").innerHTML = s.timeline.map((m) => {
    const h = (v) => (v / max) * 140;
    return `<div class="bar" title="${m.review} review, ${m.block} block"><span class="r" style="height:${h(m.review)}px"></span><span class="b" style="height:${h(m.block)}px"></span></div>`;
  }).join("");
}

// ---------------------------------------------------------------- live feed
async function refreshFeed() {
  const only = $("only-flagged").checked;
  const rows = await api(`/decisions?limit=40&only_flagged=${only}`);
  $("feed").innerHTML = rows.map((r) => `
    <tr class="${esc(r.decision)}">
      <td>${esc(r.ts.slice(11, 19))}</td>
      <td class="parties">${esc(r.payer_id)} → ${esc(r.payee_vpa)}</td>
      <td class="num">${esc(rupees(r.amount))}</td>
      <td><span class="badge ${esc(r.decision)}">${esc(r.decision)}</span>${r.actual === "fraud" ? `<span class="truth" title="ground truth (replay)">was fraud</span>` : ""}</td>
      <td class="num">${Number(r.score).toFixed(3)}</td>
    </tr>`).join("") || `<tr><td colspan="5" class="empty">No payments yet. Start the stream ▶</td></tr>`;
}

// ---------------------------------------------------------------- review queue
let queueKey = null;
async function refreshQueue() {
  const items = await api("/queue?limit=15&include=flagged");
  $("queue-count").textContent = items.length ? `${items.length} waiting` : "";
  const key = items.map((r) => r.txn_id).join(",");
  if (key === queueKey) return;            // unchanged: don't redraw under the analyst's cursor
  queueKey = key;
  const box = $("queue");
  if (!items.length) { box.innerHTML = `<div class="empty">Nothing to review right now.</div>`; return; }
  box.innerHTML = items.map((r) => `
    <article class="item ${esc(r.decision)}" data-id="${esc(r.txn_id)}">
      <div class="item-top">
        <span class="amount">${esc(rupees(r.amount))} <span class="badge ${esc(r.decision)}">${esc(r.decision)}</span></span>
        <span class="muted small">${esc(r.ts.replace("T", " ").slice(0, 16))}</span>
      </div>
      <div class="parties small">${esc(r.payer_id)} → ${esc(r.payee_vpa)} · ${esc(r.category)} · ${esc(r.city)}</div>
      <div class="scorebar"><span style="width:${Math.round(r.score * 100)}%"></span></div>
      <ul class="reasons">${(r.reasons || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
      <div class="actions">
        <button class="fraud" type="button" data-label="fraud">Confirm fraud</button>
        <button class="legit" type="button" data-label="legit">Legitimate</button>
        <span class="muted small">score ${Number(r.score).toFixed(3)}</span>
      </div>
    </article>`).join("");
}

$("queue").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-label]");
  if (!btn) return;
  const card = btn.closest(".item");
  card.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try {
    const r = await api(`/queue/${encodeURIComponent(card.dataset.id)}`, {
      method: "POST", body: JSON.stringify({ label: btn.dataset.label }),
    });
    const truth = r.was_actually ? ` Ground truth: ${r.was_actually}${r.was_actually === r.label ? " ✓" : " ✗"}` : "";
    toast(`Saved as "${r.label}". It becomes a training label.${truth}`);
    card.remove();
    refreshStats();
  } catch (err) {
    toast(err.message);
    card.querySelectorAll("button").forEach((b) => (b.disabled = false));
  }
});

// ---------------------------------------------------------------- stream controls + model
async function refreshStream() {
  const s = await api("/demo/stream");
  $("stream-toggle").textContent = s.running ? "⏸ Pause traffic" : s.remaining ? "▶ Start traffic" : "Replay finished";
  $("stream-toggle").disabled = !s.remaining;
  $("stream-toggle").dataset.running = s.running ? "1" : "";
  $("speed").value = String(s.per_second);
}
$("stream-toggle").addEventListener("click", async () => {
  try {
    await api("/demo/stream", { method: "POST", body: JSON.stringify({ running: !$("stream-toggle").dataset.running, per_second: Number($("speed").value) }) });
    refreshStream();
  } catch (err) { toast(err.message); }
});
$("speed").addEventListener("change", async () => {
  try {
    await api("/demo/stream", { method: "POST", body: JSON.stringify({ running: !!$("stream-toggle").dataset.running, per_second: Number($("speed").value) }) });
  } catch (err) { toast(err.message); }
});
$("only-flagged").addEventListener("change", refreshFeed);

async function refreshModel() {
  const [m, reg] = await Promise.all([api("/model"), api("/registry")]);
  $("model-version").textContent = `model ${m.version}`;
  const t = m.test_metrics;
  const rows = [
    ["Version", m.version],
    ["Review if score ≥", m.thresholds.review.toFixed(3)],
    ["Block if score ≥", m.thresholds.block.toFixed(3)],
    ["Test PR-AUC", t.pr_auc.toFixed(3)],
    ["Test recall @ 0.1% false alarms", pct(t["recall_at_fpr_0.1%"])],
    ["Test fraud ₹ stopped", pct(t.money_caught)],
  ];
  $("model").innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  $("events").innerHTML = (reg.events || []).slice().reverse().map((e) =>
    `<li><b>${esc(e.event)}</b> ${esc(e.version)} <span class="muted">· ${esc(e.at)} · ${esc(e.reason)}</span></li>`).join("")
    || `<li class="muted">No registry history.</li>`;
}

// ---------------------------------------------------------------- loop
async function tick() {
  try { await Promise.all([refreshStats(), refreshFeed(), refreshQueue(), refreshStream()]); }
  catch (err) { console.error(err); }
}
refreshModel().catch(console.error);
tick();
setInterval(tick, 2000);
setInterval(() => refreshModel().catch(console.error), 30000);
