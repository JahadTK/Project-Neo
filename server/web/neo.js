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
  const state = d.empty ? `<span class="dot off"></span>no model loaded: Load it on a card below` :
    !d.ready ? `<span class="dot off"></span>loading the model` :
    d.restarting ? `<span class="dot read"></span>restarting` :
    writing || reading ? `<span class="dot on"></span>${writing} writing${reading ? ` · ${reading} reading` : ""}${d.queue.length ? ` · ${d.queue.length} queued` : ""}` :
    `<span class="dot"></span>idle`;
  $("status-line").innerHTML = `${esc(s.version)} · ${s.variant === "swift" ? "Swift" : "ISTA"} · ${ktok(s.context)} · up ${secs(d.up)} · ${state}`;
  if (window.onStats) window.onStats(d);

  const gone = JSON.parse(localStorage.getItem("neo.hidden") || "[]");
  $("warnings").innerHTML = d.warnings.filter((w) => !gone.includes(w.id) && !hiddenNow.has(w.id)).map((w) =>
    `<div><span>${esc(w.text)}</span><span class="warn-x"><button class="linkish" data-never="${esc(w.id)}">Don't show again</button>
      <button class="x" data-hide="${esc(w.id)}" aria-label="Hide">×</button></span></div>`).join("");
  const t = d.totals;
  $("t-writing").innerHTML = `${fmt(t.writing)} <span class="unit">tok/s</span>`;
  $("t-writing-sub").textContent = !d.cards.length ? "no card has the model yet" : slots.length > d.cards.length ? `${writing} conversation${writing === 1 ? "" : "s"} on ${d.cards.filter((c) => c.rate).length} of ${d.cards.length} card${d.cards.length > 1 ? "s" : ""}`
    : `${writing} of ${d.cards.length} card${d.cards.length > 1 ? "s" : ""} writing`;
  $("t-reading").innerHTML = t.reading == null ? `– <span class="unit">tok/s</span>` : `${fmt(t.reading)} <span class="unit">tok/s</span>`;
  $("t-reading-sub").textContent = t.reading == null ? "no prompt read in the last minute" : "over the last minute";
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
  const limit = d.cards.concat(d.other_cards || []).reduce((a, c) => a + ((c.hw && c.hw.power_limit) || 0), 0);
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

function renderCards(d) {
  // every card in nvidia-smi's order: Neo's cards solid, the others dashed (the user's choice: number order)
  const host = $("cards");
  const others = d.other_cards || [];
  const all = d.cards.map((c) => ({...c, neo: true})).concat(others.map((c) => ({...c, neo: false}))).sort((a, b) => a.gpu - b.gpu);
  const unloadable = d.cards.length > 1 || !!d.can_empty;  // (the last card only when the server may run with none, as the popup's button)
  const shape = all.map((c) => `${c.gpu}${c.neo ? `n${c.slots.length}` : c.loadable ? "+" : ""}`).join(",") + (unloadable ? "u" : "");
  if (host.dataset.shape !== shape) {
    host.dataset.shape = shape;
    host.classList.toggle("compact", all.length > 4);
    host.innerHTML = all.map((c) => c.neo ? `<div class="box click gpu" tabindex="0" data-pop="gpu" data-gpu="${c.gpu}">
      <h3 class="card-h"></h3><div class="big card-rate"></div><div class="muted card-what"></div>
      <div class="slots n${c.slots.length}">${c.slots.map((x, i) => `<div class="slot" data-slot="${i}">
        <div class="slot-h"><span class="slot-dot"></span><span>${c.slots.length > 1 ? i + 1 : "conversation"}</span><span class="slot-c"></span></div>
        <div class="slot-n"><div><b class="w"></b><small></small></div><div><b class="r"></b><small></small></div></div>
        ${svgSpark("slot-g")}<div class="bar"><i></i></div><div class="slot-t"><span></span><span class="wide"></span></div></div>`).join("")}</div>
      <div class="muted card-hw"></div>${unloadable ? `<div class="card-act"><button class="btn card-btn" data-unload="${c.gpu}" data-ask="1">Unload the model</button></div>` : ""}</div>`
      : `<div class="box other gpu" data-gpu="${c.gpu}"><h3 class="card-h">Card ${c.gpu}${c.hw.pcie_width ? ` · x${c.hw.pcie_width}` : ""}</h3>
        <div class="mid muted">${c.loadable ? "free" : c.p100 ? "in use by another program" : "not used by Neo"}</div>
        <div class="muted small">${esc(c.hw.name || "")}${c.p100 ? "" : " · Neo runs on Tesla P100s"}</div>
        <div class="slots n1"><div class="slot idle"><div class="slot-h"><span class="slot-dot" style="background:var(--parked)"></span><span>the card itself</span><span class="slot-c card-temp"></span></div>
          <div class="slot-n"><div><b class="o-load"></b><small>load</small></div><div><b class="o-power"></b><small>power</small></div></div>
          ${svgSpark("slot-g")}<div class="bar"><i style="background:var(--parked)"></i></div><div class="slot-t"><span></span><span></span></div></div></div>
        ${c.loadable ? `<button class="btn primary" data-load="${c.gpu}">Load the model here</button>` : `<div class="muted small o-note">${c.p100 ? "Neo can use it once the other program has left it" : ""}</div>`}</div>`).join("");
    // up to four in a row, then rows of three or four; a first row with fewer is stretched to the full width (12 grid columns)
    const n = all.length, per = n <= 4 ? n : n <= 6 || n === 9 ? 3 : 4, rest = n % per || per;
    [...host.children].forEach((el, i) => el.style.setProperty("--span", 12 / (i < rest ? rest : per)));
    if (asking != null) { const g = asking; asking = null; if (unloadable && d.cards.some((c) => c.gpu === g)) openAsk(g); }  // (the tiles were drawn again)
  }
  for (const c of all) {
    const el = host.querySelector(`[data-gpu="${c.gpu}"]`), g = c.hw || {};
    if (!el) continue;
    const change = (d.card_changes || []).find((x) => x.gpu === c.gpu);
    if (change) {
      const st = el.querySelector(".mid");
      if (st) st.innerHTML = change.state === "loading" ? `<span class="r">loading the model… ${fmt(100 * (change.progress || 0))}%</span>`
        : change.state === "removing" ? `<span class="r">taking the model off…</span>` : `<span class="bad">failed: ${esc(change.error || "")}</span>`;
      const btn = el.querySelector("[data-load]");
      if (btn) btn.hidden = change.state !== "failed";
      const note = el.querySelector(".o-note");
      if (note) note.textContent = "";
    }
    if (!c.neo) {
      el.querySelector(".card-temp").textContent = g.temp == null ? "" : `${fmt(g.temp)} °C`;
      el.querySelector(".o-load").textContent = g.util == null ? "–" : `${fmt(g.util)}%`;
      el.querySelector(".o-power").textContent = g.power == null ? "–" : `${fmt(g.power)} W`;
      spark(el.querySelector(".slot-g"), [{values: d.series.map((p) => (p.gpus || {})[c.gpu] || 0), colour: "var(--grey)"}], 100);
      el.querySelector(".bar > i").style.width = `${pct(g.mem_used, g.mem_total)}%`;
      const [m, k] = el.querySelectorAll(".slot-t > span");
      m.textContent = `VRAM ${gb(g.mem_used)} / ${gb(g.mem_total)} GB`;
      k.textContent = g.sm_clock ? `${fmt(g.sm_clock)} MHz` : "";
      continue;
    }
    el.querySelector(".card-h").textContent = `Card ${c.gpu}` + (g.pcie_width ? ` · x${g.pcie_width}` : "");
    const run = c.slots.filter((x) => x.phase !== "idle"), many = c.slots.length > 1;
    const nw = run.filter((x) => x.phase === "writing").length, nr = run.length - nw, free = c.slots.length - run.length;
    el.querySelector(".card-rate").innerHTML = !run.length ? "idle" :
      (nw ? `<span class="w">${fmt(c.rate)}</span> <span class="unit">tok/s writing</span> ` : "") +
      (nr ? `<span class="r">${c.read_rate ? fmt(c.read_rate) : "–"}</span> <span class="unit">${nw ? "" : "tok/s "}reading</span>` : "");
    el.querySelector(".card-what").textContent = many ? [nw ? `${nw} writing` : "", nr ? `${nr} reading` : "", free ? `${free} free` : "",
      BALANCE_NAME[d.server.balance], ORDER_NAME[d.server.prompt_order]].filter(Boolean).join(" · ")
      : run.length ? `${c.phase} conversation ${c.conv}` : c.last_conv ? `last: conversation ${c.last_conv}, ${secs(d.now - c.last_end)} ago` : "nothing yet";
    c.slots.forEach((x, i) => renderSlot(el.querySelector(`[data-slot="${i}"]`), x, c, d));
    el.querySelector(".card-hw").textContent = `VRAM ${gb(g.mem_used)} / ${gb(g.mem_total)} GB · ${fmt(g.temp)} °C · ${fmt(g.power)} W · parked here ${c.parked_here}`;
    const ub = el.querySelector(".card-act");
    if (ub) ub.hidden = !!(change && change.state === "removing");
    if (asking === c.gpu && change && change.state === "removing") closeAsk();
    if (change && change.state === "removing") el.querySelector(".card-what").innerHTML = `<span class="r">taking the model off: its conversations move to the other cards…</span>`;
  }
}

// "Unload the model" asks on the card itself: the question over the card, Unload and Cancel side by side where its button is
let asking = null;
function openAsk(gpu) {
  closeAsk();
  const el = $("cards").querySelector(`.gpu[data-gpu="${gpu}"]:not(.other)`);
  if (!el || !last) return;
  asking = gpu;
  const rest = last.cards.length > 1;
  el.classList.add("asking");
  el.insertAdjacentHTML("beforeend", `<div class="card-ask" role="alertdialog" aria-labelledby="ask-q-${gpu}" aria-describedby="ask-d-${gpu}">
    <div class="card-ask-q"><h3 id="ask-q-${gpu}">Unload the model from card ${gpu}?</h3>
      <p class="muted" id="ask-d-${gpu}">An answer being written there is finished first. ${rest ? "Its conversations move to the other cards."
        : `With no card left, requests get an error until you load the model again. ${last.totals.stored
          ? "Conversations of 2,048 tokens or more are stored on the drive and continue then." : "Its conversations are not kept: they are read again when they come back."}`}</p></div>
    <div class="card-ask-btns"><button class="btn danger" data-unload="${gpu}">Unload</button><button class="btn" data-ask-cancel>Cancel</button></div></div>`);
  el.querySelector("[data-ask-cancel]").focus();
}
function closeAsk() {
  asking = null;
  for (const el of document.querySelectorAll(".card-ask")) {
    el.parentElement.classList.remove("asking");
    el.remove();
  }
}

function renderRequests(table, rows) {
  table.innerHTML = `<tr><th>time</th><th>conv.</th><th>card</th><th class="num">prompt</th><th class="num">read</th><th class="num">reading</th>
    <th class="num">written</th><th class="num">writing</th><th class="num">images</th><th>result</th></tr>` +
    (rows.length ? rows.map((r) => `<tr class="req" data-req="${r.id}" tabindex="0"><td>${clock(r.time)}</td><td>${esc(r.conv)}</td><td>${r.card ?? "–"}</td><td class="num">${fmt(r.prompt)}</td>
      <td class="num">${r.phase === "queued" ? "–" : fmt(r.read)}</td><td class="num r">${r.read_rate ? `${fmt(r.read_rate)} tok/s` : r.read_s != null ? secs(r.read_s) : "–"}</td>
      <td class="num">${fmt(r.written)}</td><td class="num w">${r.write_rate ? `${fmt(r.write_rate)} tok/s` : "–"}</td>
      <td class="num">${r.images ? `${r.images}${r.images_encoded ? ` · ${secs(r.encode_ms / 1000)}` : " · reused"}` : "–"}</td>
      <td>${r.error ? `<span class="bad">${esc(r.error)}</span>` : r.phase !== "done" ? `<span class="muted">${esc(r.phase)}…</span>` : esc(r.finish || "")}</td></tr>`).join("")
      : `<tr><td colspan="10" class="muted">No requests yet.</td></tr>`);
}

document.addEventListener("click", (e) => {
  if (e.target.closest && e.target.closest("[data-ask-cancel]")) return closeAsk();
  const b = e.target.closest && e.target.closest("[data-load],[data-unload]");
  if (!b || !last) return;
  if (b.dataset.ask) return openAsk(+b.dataset.unload);
  if (b.closest(".card-ask")) closeAsk();
  if (last.live_cards) {  // the server changes its cards while it runs: no restart
    const load = b.dataset.load != null, gpu = +(load ? b.dataset.load : b.dataset.unload);
    b.disabled = true;
    api("/neo/cards", {action: load ? "load" : "unload", gpu}).then(() => { if (!load) closePop(); tick(); })
      .catch((err) => { b.disabled = false; if (err.message !== "key") alert(err.message); });
    return;
  }
  if (!window.applyChanges) return;
  const now = last.cards.map((c) => c.gpu);
  const next = b.dataset.load != null ? [...now, +b.dataset.load] : now.filter((g) => g !== +b.dataset.unload);
  window.applyChanges({gpus: next.sort((x, y) => x - y).join(",")}, b.dataset.load != null
    ? `Loading the model on card ${b.dataset.load}` : `Taking the model off card ${b.dataset.unload}`);
});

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
  rows.forEach((row, i) => {
    const y = i * RH + 4;
    out += `<rect x="${L}" y="${y}" width="${W - L - 6}" height="18" rx="3" fill="var(--stripe-b)"/>`;
    out += `<text x="0" y="${y + 13}" fill="var(--grey)" font-size="13">card ${row.gpu}</text>`;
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
const POP_TITLE = {cpu: "Processor", ram: "Memory", drives: "Drives", gpu: "Cards", power: "Power", requests: "The last 100 requests", request: "Request"};
document.addEventListener("click", (e) => {
  const tr = e.target.closest && e.target.closest("tr[data-req]");
  if (tr) openPop("request", +tr.dataset.req);
});
function openPop(kind, arg) {
  popKind = kind; popArg = arg;
  if (kind === "requests" || kind === "request") nreq = 100;
  graphS = 600;
  $("pop-title").textContent = POP_TITLE[kind];
  $("pop-panel").className = "panel";
  $("pop").hidden = false;
  $("pop-body").innerHTML = `<p class="muted">Reading…</p>`;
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
    const cards = popArg == null ? d.cards : d.cards.filter((c) => c.gpu === popArg).concat(d.cards.filter((c) => c.gpu !== popArg));
    body.innerHTML = cards.map((c) => {
      const g = c.hw || {};
      return `<div class="box" style="margin-bottom:10px"><h3>Card ${c.gpu} · ${esc(g.name || "")}</h3>
        <dl class="kv"><dt>Now</dt><dd>${c.rate ? `<span class="w">writing ${fmt(c.rate)} tok/s</span>` : ""}${c.rate && c.read_rate ? ", " : ""}${c.read_rate ? `<span class="r">reading ${fmt(c.read_rate)} tok/s</span>` : ""}${c.rate || c.read_rate ? "" : esc(c.phase)}${c.slots.length < 2 && c.conv ? `, conversation ${esc(c.conv)}` : ""}</dd>
        ${(c.slots || []).length > 1 ? c.slots.map((x, i) => `<dt>Slot ${i + 1}</dt><dd>${x.phase === "idle" ? "idle" : `conversation ${esc(x.conv)}, ${x.phase === "writing" ? `<span class="w">writing ${fmt(x.rate)} tok/s</span>` : `<span class="r">reading${x.read_progress ? ` ${fmt(pct(x.read_progress[0], x.read_progress[1]))}%` : ""}</span>`}, ${ktok(x.context)} of ${ktok(c.n_ctx)}`}</dd>`).join("")
          : `<dt>Context</dt><dd>${c.context ? ktok(c.context) : "–"} of ${ktok(c.n_ctx)}</dd>`}
        <dt>Requests served</dt><dd>${fmt(c.served)}; parked here ${fmt(c.parked_here)}</dd>
        <dt>Load, memory load</dt><dd>${fmt(g.util)}%, ${fmt(g.mem_util)}%</dd>
        <dt>VRAM</dt><dd>${gb(g.mem_used, 2)} of ${gb(g.mem_total, 2)} GB</dd>
        <dt>Temperature</dt><dd>${fmt(g.temp)} °C (slows down at ${fmt(g.temp_slowdown)}, stops at ${fmt(g.temp_shutdown)})</dd>
        <dt>Power</dt><dd>${fmt(g.power)} W of ${fmt(g.power_limit)} W</dd>
        <dt>Clocks</dt><dd>${fmt(g.sm_clock)} of ${fmt(g.sm_clock_max)} MHz · memory ${fmt(g.mem_clock)} MHz · P${g.pstate ?? "–"}</dd>
        <dt>PCIe link</dt><dd>gen ${g.pcie_gen ?? "–"} x${g.pcie_width ?? "–"} (up to gen ${g.pcie_gen_max ?? "–"} x${g.pcie_width_max ?? "–"}) · in ${mbs(g.pcie_rx_mb)}, out ${mbs(g.pcie_tx_mb)}</dd>
        <dt>Held back by</dt><dd>${g.reasons && g.reasons.length ? esc(g.reasons.join(", ")) : "nothing"}</dd></dl>
        ${graphBlock("Writing speed", [{name: "tok/s", values: d.series.map((q) => q.cards[c.gpu] || 0), colour: "var(--orchid)"}], "")}
        ${d.cards.length > 1 || d.can_empty ? `<button class="btn" data-unload="${c.gpu}">Take the model off this card</button>` : ""}</div>`;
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
