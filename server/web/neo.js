// Project Neo's web page: the key, the Monitor tab, its pop-ups and the timeline. settings.js has Hardware and Advanced.
// Everything the server says reaches the page through esc() or textContent.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (v, d = 0) => v == null || !isFinite(v) ? "–" : Number(v).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const gb = (b, d = 1) => b == null ? "–" : fmt(b / 2 ** 30, d);
const pct = (a, b) => (a != null && b) ? Math.max(0, Math.min(100, 100 * a / b)) : 0;
const ktok = (n) => n == null ? "–" : n >= 1024 ? `${fmt(n / 1024, n >= 10240 ? 0 : 1)}K` : fmt(n);
const secs = (s) => s == null ? "–" : s < 1 ? `${fmt(s * 1000)} ms` : s < 90 ? `${fmt(s, s < 10 ? 1 : 0)} s` : s < 5400 ? `${fmt(s / 60)} min` : `${fmt(s / 3600, 1)} h`;
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
const mbs = (v) => v == null ? "–" : v >= 1000 ? `${fmt(v / 1024, 2)} GB/s` : `${fmt(v, v < 10 ? 1 : 0)} MB/s`;

// ---------------------------------------------------------------- the key
const KEY = "neo.key";
let key = sessionStorage.getItem(KEY) || localStorage.getItem(KEY) || "";
let gated = false;

async function api(path, body, method) {
  const opt = {method: method || (body === undefined ? "GET" : "POST"), headers: {}};
  if (key) opt.headers.Authorization = `Bearer ${key}`;
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  if (r.status === 401) { showGate(); throw new Error("key"); }
  let data = {};
  try { data = await r.json(); } catch (e) { /* empty */ }
  if (!r.ok) { const err = new Error((data.error && (data.error.message || data.error)) || `${r.status}`); err.status = r.status; err.data = data; throw err; }
  return data;
}

function showGate(msg) {
  gated = true;
  $("app").hidden = true;
  $("gate").hidden = false;
  if (msg) $("gate-msg").textContent = msg;
  $("gate-key").focus();
}

$("gate-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  key = $("gate-key").value.trim();
  try {
    await api("/neo/stats?requests=1&graph=30");
  } catch (err) {
    if (err.message === "key") { showGate(key ? "That key is not the right one." : "Enter the key first."); return; }
  }
  sessionStorage.setItem(KEY, key);
  if ($("gate-remember").checked) localStorage.setItem(KEY, key); else localStorage.removeItem(KEY);
  gated = false;
  $("gate").hidden = true;
  $("app").hidden = false;
  if (tab !== "monitor" && window.openTab) window.openTab(tab);  // what failed for want of the key
  tick();
});

// ---------------------------------------------------------------- tabs
let tab = "monitor";
function showTab(name) {
  tab = name;
  for (const b of document.querySelectorAll(".tab")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const v of ["monitor", "hardware", "advanced"]) $(`view-${v}`).hidden = v !== name;
  if (name !== "monitor" && window.openTab) window.openTab(name);
  history.replaceState(null, "", name === "monitor" ? location.pathname : `#${name}`);
}
for (const b of document.querySelectorAll(".tab")) b.addEventListener("click", () => showTab(b.dataset.tab));

// the (i) marks: tap to open on a phone; a tap elsewhere closes them. The tip is placed inside the window.
function placeTip(i) {
  const tip = i.querySelector(".tip");
  if (!tip) return;
  const r = i.getBoundingClientRect(), w = Math.min(280, window.innerWidth - 16);
  tip.style.width = `${w}px`;
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2))}px`;
  tip.style.top = `${r.bottom + 6}px`;
  requestAnimationFrame(() => {
    const h = tip.getBoundingClientRect().height;
    if (r.bottom + 6 + h > window.innerHeight - 8) tip.style.top = `${Math.max(8, r.top - h - 6)}px`;
  });
}
document.addEventListener("mouseover", (e) => { const i = e.target.closest && e.target.closest(".info"); if (i) placeTip(i); });
document.addEventListener("focusin", (e) => { const i = e.target.closest && e.target.closest(".info"); if (i) placeTip(i); });
document.addEventListener("click", (e) => {
  const i = e.target.closest && e.target.closest(".info");
  for (const o of document.querySelectorAll(".info.open")) if (o !== i) o.classList.remove("open");
  if (i && !e.target.closest(".tip")) { i.classList.toggle("open"); placeTip(i); e.stopPropagation(); }
}, true);
window.addEventListener("scroll", () => { for (const o of document.querySelectorAll(".info.open")) o.classList.remove("open"); }, true);

// ---------------------------------------------------------------- graphs
function spark(svg, lines, max) {
  // lines: [{values, colour}]; one shared scale
  const all = lines.flatMap((l) => l.values.filter((v) => v != null));
  const top = Math.max(max || 0, ...all, 1e-9);
  let out = "";
  for (const l of lines) {
    const n = l.values.length;
    if (n < 2) continue;
    const pts = l.values.map((v, i) => `${(100 * i / (n - 1)).toFixed(2)},${(32 - 30 * (v || 0) / top).toFixed(2)}`).join(" ");
    out += `<polyline fill="none" stroke="${l.colour}" stroke-width="1.6" vector-effect="non-scaling-stroke" points="${pts}"/>`;
  }
  svg.innerHTML = out;
}
const svgSpark = (cls = "spark") => `<svg class="${cls}" viewBox="0 0 100 34" preserveAspectRatio="none"></svg>`;

// ---------------------------------------------------------------- polling
let last = null, nreq = 8, graphS = 120, busy = false, popKind = null, popArg = null;
async function tick() {
  if (gated || busy || document.hidden) return;
  busy = true;
  try {
    const w = $("tl-window").value;
    last = await api(`/neo/stats?window=${w}&requests=${nreq}&graph=${graphS}`);
    render(last);
    if (popKind) renderPop();
    $("app").hidden = false;
  } catch (e) {
    if (e.message !== "key") $("status-line").innerHTML = `<span class="dot off"></span>The server does not answer (${esc(e.message)})`;
  } finally {
    busy = false;
  }
}
setInterval(tick, 1000);
document.addEventListener("visibilitychange", tick);

// ---------------------------------------------------------------- the Monitor tab
const hiddenNow = new Set();
document.addEventListener("click", (e) => {
  const h = e.target.closest && e.target.closest("[data-hide],[data-never]");
  if (!h) return;
  if (h.dataset.never) {
    const gone = JSON.parse(localStorage.getItem("neo.hidden") || "[]");
    localStorage.setItem("neo.hidden", JSON.stringify([...new Set([...gone, h.dataset.never])]));
  } else hiddenNow.add(h.dataset.hide);
  h.closest("div").remove();
});
function render(d) {
  const s = d.server;
  const slots = d.cards.flatMap((c) => c.slots);  // conversations, not cards: a card may serve several
  const writing = slots.filter((x) => x.phase === "writing").length, reading = slots.filter((x) => x.phase === "reading").length;
  const state = d.empty ? `<span class="dot off"></span>no model loaded${d.idle_off ? ` (taken off after ${+(+d.idle_off.minutes).toFixed(2)} min without requests)` : ""}: ${/^(off|paused|undefined)$/.test(String(d.load_on_request)) ? "load one below" + (d.load_on_request === "paused" ? " (unloaded by hand, so requests do not load it: After unloading by hand on the Advanced tab changes that)" : "") : `the next request loads it on ${d.load_on_request === "first" ? "the first free card" : `card ${esc(d.load_on_request)}`}`}` :
    !d.ready ? `<span class="dot off"></span>loading the model` :
    d.restarting ? `<span class="dot read"></span>restarting` :
    writing || reading ? `<span class="dot on"></span>${writing} writing${reading ? ` · ${reading} reading` : ""}${d.queue.length ? ` · ${d.queue.length} queued` : ""}` :
    `<span class="dot"></span>idle`;
  $("status-line").innerHTML = `${esc(s.version)} · ${(d.library || []).filter((m) => m.state === "ready" || m.state === "loading").map((m) => `${esc(m.quant)} ${ktok(m.context)}${m.state === "ready" ? "" : " (loading)"}`).join(" + ") || "no model"} · up ${secs(d.up)} · ${state}`;
  if (window.onStats) window.onStats(d);

  const gone = JSON.parse(localStorage.getItem("neo.hidden") || "[]");
  $("warnings").innerHTML = d.warnings.filter((w) => !gone.includes(w.id) && !hiddenNow.has(w.id)).map((w) =>
    `<div><span>${esc(w.text)}</span><span class="warn-x"><button class="linkish" data-never="${esc(w.id)}">Don't show again</button>
      <button class="x" data-hide="${esc(w.id)}" aria-label="Hide">×</button></span></div>`).join("");
  const t = d.totals;
  // now, or the last total there was (dimmed), as the tiles of the conversations have it
  const k = t.last || {}, readNow = d.cards.reduce((a, c) => a + (c.read_rate || 0), 0), ago = (x) => `last total, ${secs(Math.max(1, d.now - x.time))} ago`;
  const total = (id, now, was) => { $(id).classList.toggle("was", !now && !!was); $(id).innerHTML = `${now || was ? fmt(now || was.rate) : "–"} <span class="unit">tok/s</span>`; };
  total("t-writing", t.writing, k.write);
  $("t-writing-sub").textContent = t.writing ? `${writing} conversation${writing === 1 ? "" : "s"}${slots.length > 1 ? ` on ${d.cards.filter((c) => c.rate).length} of ${d.cards.length} card${d.cards.length > 1 ? "s" : ""}` : ""}`
    : k.write ? ago(k.write) : !d.cards.length ? "no model is loaded" : "nothing written yet";
  total("t-reading", readNow, k.read);
  $("t-reading-sub").textContent = readNow ? `${reading} conversation${reading === 1 ? "" : "s"}` : k.read ? ago(k.read) : !d.cards.length ? "no model is loaded" : "no prompt read yet";
  for (const [id, r, c] of [["t-writing-top", (d.records || {}).write, "w"], ["t-reading-top", (d.records || {}).read, "r"]]) {
    $(id).hidden = !r;
    if (r) {
      $(id).innerHTML = `<span>highest</span><b class="${c}">${fmt(r.rate)}</b>`;
      $(id).title = `Highest recorded: ${fmt(r.rate, 1)} tokens a second together, ${new Date(r.time * 1000).toLocaleString([], {dateStyle: "medium", timeStyle: "short"})}`;
    }
  }
  $("t-draft").innerHTML = t.draft == null ? "–" : `${fmt(100 * t.draft)}<span class="unit">%</span>`;
  $("t-draft-sub").textContent = t.drafted ? `${fmt(t.drafted)} drafted tokens, ${$("tl-window").selectedOptions[0].text}` : "nothing drafted yet";
  const p = t.parked_ram, st = t.stored;
  $("t-parked").innerHTML = `${fmt(p.ram + (st ? st.stored : 0))}`;
  $("t-parked-sub").textContent = `${fmt(p.ram)} in memory (${gb(p.ram_bytes)} of ${gb(p.ram_budget)} GB)` + (st ? ` · ${fmt(st.stored)} on the drive` : " · drive storage off");

  // processor, memory, drives
  const y = d.system;
  $("s-cpu").innerHTML = `${fmt(y.cpu)}<span class="unit">%</span> <span class="unit">· ${fmt(y.static.cores)} cores · ${fmt(y.cpu_detail && y.cpu_detail.mhz_mean / 1000, 1)} GHz · ${fmt(y.cpu_temp)} °C</span>`;
  $("s-cpu-bar").style.width = `${pct(y.cpu, 100)}%`;
  $("s-cpu-sub").textContent = y.cpu_power != null ? `${fmt(y.cpu_power)} W · ${esc(y.static.cpu_name || "")}` : (y.static.cpu_name || "");
  $("s-ram").innerHTML = `${gb(y.ram_used)} / ${gb(y.ram_total, 0)} GB <span class="unit">· ${fmt(pct(y.ram_used, y.ram_total))}%</span>`;
  $("s-ram-bar").style.width = `${pct(y.ram_used, y.ram_total)}%`;
  $("s-ram-sub").textContent = `parked conversations ${gb(p.ram_bytes)} GB` + (y.swap_used > 1e8 ? ` · swap ${gb(y.swap_used)} GB` : "");
  const conv = y.drives.find((x) => x.label === "Stored conversations");
  if (conv && conv.stored_limit) {
    $("s-drv").innerHTML = `${fmt(pct(conv.stored_bytes, conv.stored_limit))}<span class="unit">%</span> <span class="unit">of ${gb(conv.stored_limit, 0)} GB · ${fmt(conv.stored)} stored</span>`;
    $("s-drv-bar").style.width = `${pct(conv.stored_bytes, conv.stored_limit)}%`;
  } else {
    $("s-drv").innerHTML = `<span class="unit">Storing conversations is off</span>`;
    $("s-drv-bar").style.width = "0%";
  }
  $("s-drv-sub").innerHTML = `<span class="r">read ${mbs(y.disk_read_mb)}</span> · <span class="w">write ${mbs(y.disk_write_mb)}</span>`;
  const sumDisk = (pt, k) => Object.values(pt.disks || {}).reduce((a, v) => a + (v[k] || 0), 0);
  spark($("s-drv-spark"), [{values: d.series.map((pt) => sumDisk(pt, 0)), colour: "var(--peri)"},
                           {values: d.series.map((pt) => sumDisk(pt, 1)), colour: "var(--orchid)"}]);

  renderPower(d);
  renderCards(d);
  tabStatus(d, writing, reading);
  const parkedHere = d.cards.reduce((a, c) => a + c.parked_here, 0);
  $("queue").innerHTML = (d.queue.length ? d.queue.map((q) => `queued: conversation ${esc(q.conv)} (${secs(q.waiting_s)}${q.images ? `, ${q.images} image${q.images > 1 ? "s" : ""}` : ""})`).join(" · ")
                          : "nothing queued") + ` · parked in memory ${fmt(parkedHere)}` + (st ? ` · on the drive ${fmt(st.stored)} (${gb(st.bytes)} of ${gb(st.bytes_limit, 0)} GB)` : "");
  renderRequests($("requests"), d.requests.slice(0, 8));
  renderTimeline(d);
}

function renderPower(d) {
  const p = (d.series.length && d.series[d.series.length - 1].power) || null, e = d.energy;
  if (!p) { $("s-pow").innerHTML = "–"; return; }
  const total = p.cards + (p.cpu || 0);
  const limit = d.cards.concat(d.other_cards || []).reduce((a, c) => a + ((c.hw && c.hw.power_limit) || 0) + ((c.hw2 && c.hw2.power_limit) || 0), 0);
  $("s-pow").innerHTML = `${fmt(total)} <span class="unit">W</span> <span class="unit">· cards ${fmt(p.cards)} W${p.cpu != null ? ` · processor ${fmt(p.cpu)} W` : ""}</span>`;
  $("s-pow-bar").style.width = `${pct(p.cards, limit)}%`;
  $("s-pow-sub").textContent = e && e.tok_per_wh ? `${fmt(e.tok_per_wh)} tokens per Wh over the last minute` : "tokens per Wh: nothing written in the last minute";
  spark($("s-pow-spark"), [{values: d.series.map((q) => q.power ? q.power.cards + (q.power.cpu || 0) : 0), colour: "var(--amber)"}]);
}

// the browser tab: speed in the title, state in the icon
let lastIcon = "";
function tabStatus(d, writing, reading) {
  document.title = d.empty ? "no model · Project Neo" : !d.ready ? "loading · Project Neo" : writing ? `${fmt(d.totals.writing)} tok/s · Project Neo` : reading ? "reading · Project Neo" : "idle · Project Neo";
  const colour = !d.ready || d.restarting ? "rgb(228,88,104)" : writing ? "rgb(196,118,208)" : reading ? "rgb(122,116,200)" : "rgb(160,154,176)";
  if (colour === lastIcon) return;
  lastIcon = colour;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="rgb(12,10,17)"/><circle cx="16" cy="16" r="9" fill="${colour}"/></svg>`;
  $("favicon").href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

const BALANCE_NAME = {writing: "writing first", balanced: "balanced", reading: "reading first"};
const ORDER_NAME = {shortest: "shortest prompt first", turns: "prompts in turns", order: "prompts in order"};

// one conversation slot of a card: both speeds at all times, the one it does not do now dimmed and as it was last
function renderSlot(el, x, c, d) {
  const w = x.phase === "writing", r = x.phase === "reading", colour = w ? "var(--orchid)" : r ? "var(--peri)" : "var(--parked)";
  el.classList.toggle("idle", !w && !r);
  el.querySelector(".slot-dot").style.background = colour;
  el.querySelector(".slot-c").textContent = x.conv || "free";
  el.title = w ? `Context ${ktok(x.context)} of ${ktok(c.n_ctx)} tokens, ${fmt(x.written)} written in this answer` : "";
  const num = (box, live, now, before, name) => {
    const v = live && now != null ? now : before;
    box.firstChild.textContent = v == null ? "–" : fmt(v);
    box.firstChild.classList.toggle("was", !(live && now != null));
    box.lastChild.innerHTML = live || v == null ? name : `${name}<span class="wide"> · last</span>`;
  };
  const [bw, br] = el.querySelectorAll(".slot-n > div");
  num(bw, w, x.rate, x.last_write, "writing");
  num(br, r, x.read_rate, x.last_read, "reading");
  const k = `${c.gpu}.${x.slot}`, at = (i) => d.series.map((p) => ((p.slots || {})[k] || [0, 0])[i]);
  const own = (i, col) => { const v = at(i), top = Math.max(...v, i ? 1100 : 130); return {values: v.map((y) => y / top), colour: col}; };
  spark(el.querySelector(".slot-g"), [own(1, "var(--peri)"), own(0, "var(--orchid)")], 1);  // each on its own scale
  const p = r && x.read_progress, ctx = x.context || x.last_context || 0, bar = el.querySelector(".bar > i"), [a, b] = el.querySelectorAll(".slot-t > span");
  bar.style.background = colour;
  bar.style.width = `${p ? pct(p[0], p[1]) : pct(ctx, c.n_ctx)}%`;
  a.textContent = p ? `read ${fmt(pct(p[0], p[1]))}% of ${ktok(p[1])}` : w ? `${ktok(ctx)} / ${ktok(c.n_ctx)}` : x.last_conv ? `last: ${x.last_conv}, ${ktok(ctx)}` : "not used yet";
  b.textContent = p ? (x.read_rate ? `${secs((p[1] - p[0]) / x.read_rate)} left` : "") : w ? `${fmt(x.written)} new` : x.last_end ? `${secs(d.now - x.last_end)} ago` : "";
}

function renderRequests(table, rows) {
  table.innerHTML = `<tr><th>time</th><th>conv.</th><th>card</th><th class="num">prompt</th><th class="num">read</th><th class="num">reading</th>
    <th class="num">written</th><th class="num">writing</th><th class="num">images</th><th>result</th></tr>` +
    (rows.length ? rows.map((r) => `<tr class="req" data-req="${r.id}" tabindex="0"><td>${clock(r.time)}</td><td>${esc(r.conv)}</td><td>${r.card == null ? "–" : last ? placeOf(last, r.card, r.model) : r.card}${r.model && last && modelOf(last, r.model) ? ` · ${esc(modelOf(last, r.model).quant)}` : ""}</td><td class="num">${fmt(r.prompt)}</td>
      <td class="num">${r.phase === "queued" ? "–" : fmt(r.read)}</td><td class="num r">${r.read_rate ? `${fmt(r.read_rate)} tok/s` : r.read_s != null ? secs(r.read_s) : "–"}</td>
      <td class="num">${fmt(r.written)}</td><td class="num w">${r.write_rate ? `${fmt(r.write_rate)} tok/s` : "–"}</td>
      <td class="num">${r.images ? `${r.images}${r.images_encoded ? ` · ${secs(r.encode_ms / 1000)}` : " · reused"}` : "–"}</td>
      <td>${r.error ? `<span class="bad">${esc(r.error)}</span>` : r.phase !== "done" ? `<span class="muted">${esc(r.phase)}…</span>` : esc(r.finish || "")}</td></tr>`).join("")
      : `<tr><td colspan="10" class="muted">No requests yet.</td></tr>`);
}


// ---------------------------------------------------------------- the timeline
const TL_COL = {encode: "var(--encode)", read: "var(--peri)", write: "var(--orchid)"};
const TL_NAME = {encode: "image encode", read: "prompt reading", write: "writing"};
function renderTimeline(d) {
  // drawn at its real width, so text and bars keep their size on a phone
  const svg = $("timeline"), rows = d.timeline, W = Math.max(300, Math.round(svg.getBoundingClientRect().width) || 1000);
  const L = W < 600 ? 62 : 90, RH = 26, n = Math.max(rows.length, 1);
  const H = n * RH + 22, t0 = d.now - d.window, span = d.window;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.style.height = `${H}px`;
  const x = (t) => L + (W - L - 6) * (t - t0) / span;
  let out = "";
  const place = (g) => { const m = (d.library || []).find((x) => x.cards && x.cards.split(/[+,]/).includes(String(g))); return m ? placeOf(d, g, m.key) : g; };
  rows.forEach((row, i) => {
    const y = i * RH + 4;
    out += `<rect x="${L}" y="${y}" width="${W - L - 6}" height="18" rx="3" fill="var(--stripe-b)"/>`;
    out += `<text x="0" y="${y + 13}" fill="var(--grey)" font-size="13">card ${place(row.gpu)}</text>`;
    for (const [kind, a, b, conv] of row.segments) {
      const x0 = x(a), w = Math.max(3, x(b) - x0);
      out += `<rect x="${x0.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="18" rx="3" fill="${TL_COL[kind]}" data-tip="${esc(`card ${row.gpu}: ${TL_NAME[kind]} for ${secs(b - a)}, conversation ${conv}, ${clock(a)}–${clock(b)}`)}"/>`;
    }
  });
  const label = {60: "1 min ago", 300: "5 min ago", 600: "10 min ago", 1800: "30 min ago", 3600: "1 hour ago"}[span] || "";
  out += `<text x="${L}" y="${H - 4}" fill="var(--grey)" font-size="12">${label}</text><text x="${W - 6}" y="${H - 4}" fill="var(--grey)" font-size="12" text-anchor="end">now</text>`;
  svg.innerHTML = out;
}
for (const ev of ["mouseover", "click"]) {
  $("timeline").addEventListener(ev, (e) => {
    const r = e.target.closest && e.target.closest("rect[data-tip]");
    $("tl-detail").textContent = r ? r.dataset.tip : "";
  });
}
$("tl-window").addEventListener("change", tick);

// ---------------------------------------------------------------- pop-ups
const POP_TITLE = {cpu: "Processor", ram: "Memory", drives: "Drives", gpu: "Cards", power: "Power", convs: "Conversations", requests: "The last 100 requests", request: "Request"};
document.addEventListener("click", (e) => {
  const tr = e.target.closest && e.target.closest("tr[data-req]");
  if (tr) openPop("request", isNaN(tr.dataset.req) ? tr.dataset.req : +tr.dataset.req);
});
function openPop(kind, arg) {
  popKind = kind; popArg = arg;
  if (kind === "requests" || kind === "request") nreq = 100;
  graphS = 600;
  $("pop-title").textContent = POP_TITLE[kind];
  $("pop-panel").className = "panel";
  $("pop").hidden = false;
  $("pop-body").innerHTML = `<p class="muted">Reading…</p>`;
  if (kind === "convs") { picked.clear(); convNote = ""; loadConvs(); }
  tick();
}
function closePop() {
  if (window.closeDialog && popKind === "dialog") window.closeDialog();
  popKind = null; nreq = 8; graphS = 120;
  $("pop").hidden = true;
}
window.openPop = openPop; window.closePop = closePop;
document.addEventListener("click", (e) => {
  const t = e.target.closest && e.target.closest("[data-pop]");
  if (t && !e.target.closest(".info") && !e.target.closest("button") && !e.target.closest(".card-ask")) openPop(t.dataset.pop, t.dataset.gpu != null ? +t.dataset.gpu : null);
  if (e.target.closest && e.target.closest("[data-close]")) closePop();
  if (e.target === $("pop") && popKind !== "dialog") closePop();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && asking != null) return closeAsk();
  if (e.key === "Escape" && !$("pop").hidden) closePop();
  if ((e.key === "Enter" || e.key === " ") && e.target.matches && e.target.matches("[data-pop]")) { e.preventDefault(); openPop(e.target.dataset.pop, e.target.dataset.gpu != null ? +e.target.dataset.gpu : null); }
});
$("more-requests").addEventListener("click", () => openPop("requests"));
$("more-convs").addEventListener("click", () => openPop("convs"));

// ---------------------------------------------------------------- the conversations: a list to choose from and delete. Asked for when it is opened
// and after a deletion, not every second: the rows hold still while one chooses
let convs = [], convNote = "", convAsk = null, convOld = {unused: "0", unused_s: 0};
const picked = new Set();
const WHERE = {card: "on the card", memory: "in memory", drive: "on the drive"};
const convId = (c) => `${c.model} ${c.ids.join(" ")}`;
async function loadConvs() {
  convAsk = null;
  try { const r = await api("/neo/conversations", {}); convs = r.conversations; convOld = r; }
  catch (e) { if (popKind === "convs" && e.message !== "key") $("pop-body").innerHTML = `<p class="bad">${esc(e.message)}</p>`; return; }
  const there = new Set(convs.map(convId));
  for (const k of [...picked]) if (!there.has(k)) picked.delete(k);
  if (popKind === "convs") drawConvs();
}
function drawConvs() {
  const body = $("pop-body"), gbs = (x) => `${gb(x, x < 1e8 ? 2 : 1)} GB`, old = body.querySelector(".tablewrap"), scroll = old ? old.scrollTop : 0;
  const several = new Set(convs.map((c) => c.model)).size > 1, chosen = convs.filter((c) => picked.has(convId(c)));
  const old_ = convs.filter((c) => c.age >= convOld.unused_s), limit = convOld.unused_s > 0;
  const sum = (l) => [["bytes", "in memory"], ["drive_bytes", "on the drive"]].map(([k, t]) => [l.reduce((a, c) => a + c[k], 0), t]).filter(([n]) => n).map(([n, t]) => `${gbs(n)} ${t}`).join(", ");
  const running = last ? last.cards.reduce((a, c) => a + c.slots.filter((x) => x.phase !== "idle").length, 0) : 0;
  body.innerHTML = `<p class="muted">${convs.length ? `${convs.length} conversation${convs.length > 1 ? "s" : ""} that no request is using: ${sum(convs) || "nothing"}.` : "There are no conversations set aside."}${running ? ` ${running} in use now ${running > 1 ? "are" : "is"} not in the list.` : ""}</p>
    ${convs.length ? `<div class="tablewrap sticky"><table id="conv-table"><tr><th><input type="checkbox" id="conv-all" aria-label="Choose all"></th><th>conv.</th>${several ? "<th>model</th>" : ""}<th>where</th><th class="num">tokens</th><th class="num">memory</th><th class="num">drive</th><th class="num">last used</th></tr>
      ${convs.map((c, i) => `<tr class="pickable"><td><input type="checkbox" data-conv="${i}"${picked.has(convId(c)) ? " checked" : ""} aria-label="Conversation ${esc(c.name || i + 1)}"></td><td class="mono">${esc(c.name || "–")}</td>
        ${several ? `<td>${((m) => m ? `${esc(m.short)} ${esc(m.quant)}` : esc(c.model || "older version"))(last && modelOf(last, c.model))}</td>` : ""}<td>${c.where.map((w) => w === "card" && c.gpu != null ? `on card ${c.gpu}` : WHERE[w] || esc(w)).join(", ")}</td>
        <td class="num">${c.tokens ? fmt(c.tokens) : "–"}</td><td class="num">${c.bytes ? gbs(c.bytes) : "–"}</td><td class="num">${c.drive_bytes ? gbs(c.drive_bytes) : "–"}</td><td class="num">${secs(c.age)} ago</td></tr>`).join("")}</table></div>` : ""}
    ${convNote ? `<p class="muted" role="status">${esc(convNote)}</p>` : ""}
    ${convAsk ? `<p>Delete ${convAsk === "all" ? (limit ? `the ${old_.length} unused for ${esc(convOld.unused)} or longer` : `all ${convs.length}`) : `the ${chosen.length} chosen`}? Your apps keep their own chats; one that goes on is read again from its start. This cannot be undone.</p>
      <div class="conv-act"><button class="btn danger" id="conv-yes">Delete</button><button class="btn" id="conv-no">Cancel</button></div>`
    : convs.length ? `<div class="conv-act"><button class="btn danger" id="conv-del"${chosen.length ? "" : " disabled"}>Delete chosen${chosen.length ? ` (${chosen.length})` : ""}</button><button class="btn danger" id="conv-clear"${old_.length ? "" : " disabled"} title="Advanced, Conversations, says how long is unused">${limit ? `Delete unused for ${esc(convOld.unused)}` : "Delete all unused"} (${old_.length})</button>
      <button class="btn" id="conv-again">Refresh</button></div>` : ""}
    <p class="muted small">The names are those of the cards' tiles and of the recent requests. The text of a conversation is not shown here.</p>`;
  const wrap = body.querySelector(".tablewrap"), on = (id, f) => { const b = $(id); if (b) b.addEventListener("click", f); };
  if (wrap) wrap.scrollTop = scroll;
  const all = $("conv-all");
  if (all) {
    all.checked = chosen.length === convs.length; all.indeterminate = chosen.length > 0 && chosen.length < convs.length;
    all.addEventListener("change", () => { picked.clear(); if (all.checked) convs.forEach((c) => picked.add(convId(c))); convAsk = null; drawConvs(); });
    $("conv-table").addEventListener("click", (e) => {  // anywhere in a row
      const tr = e.target.closest("tr.pickable"); if (!tr) return;
      const i = +tr.querySelector("input").dataset.conv, k = convId(convs[i]);
      if (!picked.delete(k)) picked.add(k);
      convAsk = null; drawConvs();
      const b = body.querySelector(`input[data-conv="${i}"]`); if (b) b.focus();
    });
  }
  const ask = (what) => () => { convAsk = what; convNote = ""; drawConvs(); $("conv-no").focus(); };
  on("conv-del", ask("chosen")); on("conv-clear", ask("all")); on("conv-again", () => { convNote = ""; loadConvs(); });
  on("conv-no", () => { convAsk = null; drawConvs(); });
  on("conv-yes", async () => {
    $("conv-yes").disabled = $("conv-no").disabled = true;
    const by = {};
    for (const c of chosen) (by[c.model] = by[c.model] || []).push(...c.ids);
    try {
      const r = convAsk === "all" ? await api("/neo/forget", {dry: false, unused: true}) : await api("/neo/forget", {pick: Object.entries(by).map(([model, ids]) => ({model, ids}))});
      const gone = [r.memory ? `${r.memory} in memory (${gbs(r.memory_bytes)})` : "", r.stored ? `${r.stored} on the drive (${gbs(r.stored_bytes)})` : ""].filter(Boolean).join(", ");
      convNote = gone ? `Deleted: ${gone}.` : "Nothing was deleted: they have been used again since the list was made.";
      picked.clear();
    } catch (e) { if (e.message === "key") return; convNote = `Not deleted: ${e.message}`; }
    loadConvs(); tick();
  });
}

function graphBlock(title, lines, unit, max) {
  const id = `g${Math.random().toString(36).slice(2)}`;
  setTimeout(() => { const s = $(id); if (s) spark(s, lines, max); }, 0);
  const latest = lines.map((l) => `<span style="color:${l.colour}">${esc(l.name)} ${fmt(l.values[l.values.length - 1], unit === "%" ? 0 : 1)}${unit}</span>`).join(" · ");
  return `<div class="box" style="margin:10px 0"><div style="display:flex;justify-content:space-between" class="muted small"><span>${esc(title)}, last 10 minutes</span><span>${latest}</span></div>
    <svg class="spark" id="${id}" style="height:70px" viewBox="0 0 100 34" preserveAspectRatio="none"></svg></div>`;
}

// the pop-up holds still while the pointer is on one of its buttons, so a click is not lost to the refresh
let popHold = 0;
for (const ev of ["pointerover", "pointerdown", "focusin"]) {
  $("pop-body").addEventListener(ev, (e) => { if (e.target.closest && e.target.closest("button, select, input")) popHold = Date.now(); });
}

function renderPop() {
  const d = last, body = $("pop-body");
  if (!d || popKind === "dialog") return;
  if (Date.now() - popHold < 1500 && body.querySelector("button:hover, button:focus, select:focus")) return;
  const y = d.system;
  if (popKind === "cpu") {
    const c = y.cpu_detail || {};
    body.innerHTML = `<dl class="kv"><dt>Processor</dt><dd>${esc(y.static.cpu_name || "–")}</dd><dt>Cores, threads</dt><dd>${fmt(y.static.cores)}, ${fmt(y.static.threads)}</dd>
      <dt>Load</dt><dd>${fmt(y.cpu)}%</dd><dt>Clock, average and highest</dt><dd>${fmt(c.mhz_mean)} / ${fmt(c.mhz_max)} MHz</dd>
      <dt>Package temperature</dt><dd>${fmt(c.package_temp)} °C${c.temp_high ? ` (high ${fmt(c.temp_high)}, critical ${fmt(c.temp_crit)})` : ""}</dd>
      <dt>Package power</dt><dd>${c.power != null ? `${fmt(c.power)} W` : `<span class="muted">${esc(c.power_note || "not available")}</span>`}</dd></dl>
      ${graphBlock("Load", [{name: "load", values: d.series.map((p) => p.cpu), colour: "var(--peri)"}], "%", 100)}
      <h3>Each thread</h3><div class="threads">${(c.threads || []).map((t) => `<div><b>${t.cpu}</b> <span class="muted">core ${t.core ?? "–"}</span><br>${fmt(t.usage)}% · ${fmt(t.mhz)} MHz${t.temp != null ? `<br>${fmt(t.temp)} °C` : ""}</div>`).join("")}</div>
      ${(c.board || []).length || (c.fans || []).length ? `<h3 style="margin-top:12px">Board</h3><dl class="kv">${(c.board || []).map((b) => `<dt>${esc(b.name)}</dt><dd>${fmt(b.temp)} °C</dd>`).join("")}
        ${(c.fans || []).filter((f) => f.rpm).map((f) => `<dt>${esc(f.name)}</dt><dd>${fmt(f.rpm)} rpm${f.power != null ? ` · ${f.power}%` : ""}</dd>`).join("")}</dl>` : ""}`;
  } else if (popKind === "ram") {
    const p = d.totals.parked_ram;
    body.innerHTML = `<dl class="kv"><dt>In use</dt><dd>${gb(y.ram_used)} of ${gb(y.ram_total)} GB (${fmt(pct(y.ram_used, y.ram_total))}%)</dd>
      <dt>Free for programs</dt><dd>${gb(y.ram_total - y.ram_used)} GB</dd>
      <dt>Parked conversations</dt><dd>${fmt(p.ram)}, ${gb(p.ram_bytes)} GB of a ${gb(p.ram_budget)} GB budget</dd>
      <dt>Swap</dt><dd>${y.swap_total ? `${gb(y.swap_used)} of ${gb(y.swap_total)} GB` : "none"}</dd></dl>
      ${graphBlock("Memory in use", [{name: "in use", values: d.series.map((q) => q.ram / 1e9), colour: "var(--peri)"}], " GB", y.ram_total / 1e9)}
      <p class="muted small">The n-gram table takes 41 GB when it is kept in memory (setting "ngram"); the rest of the model is on the cards.</p>`;
  } else if (popKind === "drives") {
    body.innerHTML = (y.drives.length ? y.drives.map((v) => {
      const dev = v.disk;
      const lines = [{name: "read", values: d.series.map((q) => (q.disks[dev] || [0, 0])[0]), colour: "var(--peri)"},
                     {name: "write", values: d.series.map((q) => (q.disks[dev] || [0, 0])[1]), colour: "var(--orchid)"}];
      return `<div class="box" style="margin-bottom:10px"><h3>${esc(v.label)}</h3>
        <dl class="kv"><dt>Folder</dt><dd>${esc(v.path)}</dd><dt>Drive</dt><dd>${esc(dev || "–")}${v.shared ? " (the same drive as above)" : ""}</dd>
        <dt>Drive space</dt><dd>${gb(v.used, 0)} of ${gb(v.total, 0)} GB used (${fmt(pct(v.used, v.total))}%), ${gb(v.free, 0)} GB free</dd>
        ${v.stored_limit ? `<dt>Stored conversations</dt><dd>${fmt(v.stored)}, ${gb(v.stored_bytes)} of ${gb(v.stored_limit, 0)} GB (${fmt(pct(v.stored_bytes, v.stored_limit))}%)</dd>` : ""}
        <dt>Now</dt><dd><span class="r">read ${mbs(v.read_mb)}</span> · <span class="w">write ${mbs(v.write_mb)}</span></dd></dl>
        ${graphBlock("Activity", lines, " MB/s")}</div>`;
    }).join("") : `<p class="muted">No drive is set up for models or conversations.</p>`) +
    (d.totals.stored ? (() => { const s = d.totals.stored; return `<dl class="kv"><dt>Stored since the start</dt><dd>${fmt(s.writes)} written (${gb(s.bytes_written)} GB), ${fmt(s.reads)} read back (${gb(s.bytes_read)} GB)</dd>
      <dt>Dropped for space, refused, damaged</dt><dd>${fmt(s.evictions)}, ${fmt(s.refused)}, ${fmt(s.damaged)}</dd><dt>Last write, last read</dt><dd>${fmt(s.last_write_ms)} ms, ${fmt(s.last_read_ms)} ms</dd></dl>`; })()
      : `<p class="muted small">Storing conversations on the drive is off (Advanced: "Parked on the drive").</p>`);
  } else if (popKind === "gpu") {
    // each card by itself; of two that serve a model together the figures of the model stand with both
    const each = d.cards.flatMap((c) => c.second != null ? [c, {...c, gpu: c.second, hw: c.hw2, first: c.gpu}] : [c]).concat((d.other_cards || []).map((c) => ({...c, none: true, slots: []})));
    const cards = popArg == null ? each : each.filter((c) => c.gpu === popArg).concat(each.filter((c) => c.gpu !== popArg));
    body.innerHTML = cards.map((c) => {
      const g = c.hw || {};
      return `<div class="box" style="margin-bottom:10px"><h3>Card ${c.gpu} · ${esc(g.name || "")}${c.model && modelOf(d, c.model) ? ` · ${esc(modelOf(d, c.model).short)} ${quant(modelOf(d, c.model))}${c.second != null ? ` <span class="muted small">together with card ${c.first ?? c.second}</span>` : ""}` : ""}</h3>
        <dl class="kv"><dt>Now</dt><dd>${c.rate ? `<span class="w">writing ${fmt(c.rate)} tok/s</span>` : ""}${c.rate && c.read_rate ? ", " : ""}${c.read_rate ? `<span class="r">reading ${fmt(c.read_rate)} tok/s</span>` : ""}${c.none ? "no model of Neo" : c.rate || c.read_rate ? "" : esc(c.phase)}${c.slots.length < 2 && c.conv ? `, conversation ${esc(c.conv)}` : ""}</dd>
        ${(c.slots || []).length > 1 ? c.slots.map((x, i) => `<dt>Slot ${i + 1}</dt><dd>${x.phase === "idle" ? "idle" : `conversation ${esc(x.conv)}, ${x.phase === "writing" ? `<span class="w">writing ${fmt(x.rate)} tok/s</span>` : `<span class="r">reading${x.read_progress ? ` ${fmt(pct(x.read_progress[0], x.read_progress[1]))}%` : ""}</span>`}, ${ktok(x.context)} of ${ktok(c.n_ctx)}`}</dd>`).join("")
          : c.none ? "" : `<dt>Context</dt><dd>${c.context ? ktok(c.context) : "–"} of ${ktok(c.n_ctx)}</dd>`}
        ${c.experts ? `<dt>Experts</dt><dd>${c.experts} of each layer's 256 on this 12 GB card, the others sent from system memory as they are needed</dd>` : ""}
        ${c.model && modelOf(d, c.model) && modelOf(d, c.model).index_bits ? `<dt>Context index</dt><dd>${modelOf(d, c.model).index_bits}-bit</dd>` : ""}
        ${c.none ? "" : `<dt>Requests served</dt><dd>${fmt(c.served)}; parked here ${fmt(c.parked_here)}</dd>`}
        <dt>Load, memory load</dt><dd>${fmt(g.util)}%, ${fmt(g.mem_util)}%</dd>
        <dt>VRAM</dt><dd>${gb(g.mem_used, 2)} of ${gb(g.mem_total, 2)} GB</dd>
        <dt>Temperature</dt><dd>${fmt(g.temp)} °C (slows down at ${fmt(g.temp_slowdown)}, stops at ${fmt(g.temp_shutdown)})</dd>
        <dt>Power</dt><dd>${fmt(g.power)} W of ${fmt(g.power_limit)} W</dd>
        <dt>Clocks</dt><dd>${fmt(g.sm_clock)} of ${fmt(g.sm_clock_max)} MHz · memory ${fmt(g.mem_clock)} MHz · P${g.pstate ?? "–"}</dd>
        <dt>PCIe link</dt><dd>gen ${g.pcie_gen ?? "–"} x${g.pcie_width ?? "–"} (up to gen ${g.pcie_gen_max ?? "–"} x${g.pcie_width_max ?? "–"}) · in ${mbs(g.pcie_rx_mb)}, out ${mbs(g.pcie_tx_mb)}</dd>
        <dt>Held back by</dt><dd>${g.reasons && g.reasons.length ? esc(g.reasons.join(", ")) : "nothing"}</dd></dl>
        ${graphBlock("Writing speed", [{name: "tok/s", values: d.series.map((q) => q.cards[c.first ?? c.gpu] || 0), colour: "var(--orchid)"}], "")}
</div>`;
    }).join("");
  } else if (popKind === "power") {
    const p = (d.series.length && d.series[d.series.length - 1].power) || {each: {}}, e = d.energy;
    const all = d.cards.map((c) => ({...c, neo: true})).concat((d.other_cards || []).map((c) => ({...c, neo: false})));
    body.innerHTML = `<dl class="kv"><dt>Now</dt><dd>${fmt(p.cards + (p.cpu || 0))} W: cards ${fmt(p.cards)} W${p.cpu != null ? `, processor ${fmt(p.cpu)} W` : ""}</dd>
      <dt>Neo's cards and the processor, last minute</dt><dd>${e ? `${fmt(e.watts)} W on average` : "–"}</dd>
      <dt>Tokens per watt-hour, last minute</dt><dd>${e && e.tok_per_wh ? fmt(e.tok_per_wh) : "nothing written"}</dd></dl>
      ${graphBlock("Power", [{name: "total", values: d.series.map((q) => q.power ? q.power.cards + (q.power.cpu || 0) : 0), colour: "var(--amber)"},
                              {name: "Neo's cards", values: d.series.map((q) => q.power ? q.power.neo : 0), colour: "var(--orchid)"}], " W")}
      <h3>Each card</h3><div class="powlist">${all.map((c) => { const g = c.hw || {};
        return `<div><span>card ${c.gpu}${c.neo ? "" : ` <span class="muted small">(not Neo's)</span>`}</span><div class="bar"><i style="width:${pct(g.power, g.power_limit)}%;background:${c.neo ? "var(--orchid)" : "var(--grey)"}"></i></div>
          <span class="num">${fmt(g.power)} / ${fmt(g.power_limit)} W</span></div>`; }).join("")}</div>
      <p class="muted small">Measured by the cards and the processor themselves. The wall draws more: power supply, board, memory, drives and fans are not counted.${p.cpu == null ? " The processor's power needs read access to its energy counter (sudo ./neo hardware enable gives it)." : ""}</p>`;
  } else if (popKind === "request") {
    const r = d.requests.find((x) => x.id === popArg);
    body.innerHTML = !r ? `<p class="muted">That request is no longer among the last 100.</p>` : `<dl class="kv">
      <dt>Arrived</dt><dd>${clock(r.time)}, waited ${secs(r.waited)}</dd><dt>Conversation, card</dt><dd>${esc(r.conv)}, card ${r.card ?? "–"}</dd>
      <dt>Prompt</dt><dd>${fmt(r.prompt)} tokens; ${fmt(r.read)} read, ${fmt(Math.max(0, r.prompt - r.read))} already held</dd>
      <dt>Reading</dt><dd>${r.read_s != null ? `${secs(r.read_s - r.encode_ms / 1000)}${r.read_rate ? `, ${fmt(r.read_rate)} tok/s` : ""}` : "–"}</dd>
      <dt>Images</dt><dd>${r.images ? `${r.images}: ${r.images_encoded} encoded${r.images_encoded ? ` in ${secs(r.encode_ms / 1000)}` : ""}, ${r.images - r.images_encoded} reused` : "none"}</dd>
      <dt>Writing</dt><dd>${fmt(r.written)} tokens${r.write_rate ? `, ${fmt(r.write_rate)} tok/s` : ""}</dd>
      <dt>Drafting</dt><dd>${r.drafted ? `${fmt(r.accepted)} of ${fmt(r.drafted)} drafted tokens kept (${fmt(100 * r.accepted / r.drafted)}%)` : "none"}</dd>
      <dt>Total</dt><dd>${secs(r.total_s)}</dd><dt>Result</dt><dd>${r.error ? `<span class="bad">${esc(r.error)}</span>` : esc(r.finish || r.phase)}</dd></dl>
      <p class="muted small">The prompt and the answer are not kept by the page.</p>`;
  } else if (popKind === "requests") {
    $("pop-panel").className = "panel";
    const scroll = body.querySelector(".tablewrap") ? body.querySelector(".tablewrap").scrollTop : 0;
    body.innerHTML = `<div class="tablewrap sticky"><table id="pop-req"></table></div><p class="muted small">The server keeps the last ${fmt(d.requests_kept)} finished requests. Click one for its details.</p>`;
    renderRequests($("pop-req"), d.requests);
    body.querySelector(".tablewrap").scrollTop = scroll;
  }
}

// ---------------------------------------------------------------- start
const fromHash = () => { const h = location.hash.slice(1); showTab(["hardware", "advanced"].includes(h) ? h : "monitor"); };
window.addEventListener("hashchange", fromHash);
// after every deferred script has run (settings.js draws the Advanced and Hardware tabs), not on a timer that can come first
if (location.hash.length > 1) document.addEventListener("DOMContentLoaded", fromHash);
tick();
