// Project Neo's web page: the models on the cards. Each loaded model is a tile with the cards it runs on; two cards that serve it together are
// drawn as linked. "Load a model" chooses a model and its cards. Uses neo.js's helpers: $, esc, fmt, gb, ktok, secs, api, spark, svgSpark, pct.
"use strict";

const COLOUR = {ista: "var(--m-ista)", swift: "var(--m-swift)", iq2s: "var(--m-iq2s)", q4: "var(--m-q4)"};
const colourOf = (key) => COLOUR[key] || "var(--head)";
const quant = (m) => `<span class="quant" style="--m:${colourOf(m.key)}">${esc(m.quant)}</span>`;
const modelOf = (d, key) => (d.library || []).find((m) => m.key === key);
const cardsText = (s) => `${/[+,]/.test(s) ? "cards" : "card"} ${s.replace(/\+/g, " + ").replace(/,/g, ", ")}`;
// where a request ran, as people see it: both cards of two that work as one
const placeOf = (d, g, key) => { const m = key && modelOf(d, key), u = m && m.cards.split(",").find((x) => x.split("+").includes(String(g))); return u ? u.replace("+", " + ") : `${g}`; };
const LINK = `<svg class="chain" viewBox="0 0 24 24" aria-hidden="true"><path d="M10 14a4 4 0 0 0 5.7 0l3.1-3.1a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3.1 3.1a4 4 0 0 0 5.7 5.7l1-1"/></svg>`;

// ======================================================================= the tiles
// what serves together: [{model, gpus: [0, 1], c: its figures}], and the cards nobody of Neo uses
function units(d) {
  const out = [];
  for (const m of d.library || []) {
    if (!m.cards || !["loading", "ready", "unloading"].includes(m.state)) continue;
    for (const u of m.cards.split(",")) {
      const gpus = u.split("+").map(Number);
      out.push({model: m, gpus, c: d.cards.find((c) => c.model === m.key && gpus.includes(c.gpu))});
    }
  }
  const used = new Set(out.flatMap((u) => u.gpus));
  for (const g of d.gpus || []) if (!used.has(g.gpu)) out.push({free: g, gpus: [g.gpu]});
  return out.sort((a, b) => a.gpus[0] - b.gpus[0]);
}
const hwOf = (d) => { const h = {}; for (const c of d.other_cards || []) h[c.gpu] = c.hw; for (const c of d.cards) { if (c.hw) h[c.gpu] = c.hw; if (c.hw2) h[c.second] = c.hw2; } return h; };

const chip = (g) => `<div class="chip click" tabindex="0" data-pop="gpu" data-gpu="${g}"><div class="chip-h"><b>Card ${g}</b><span class="chip-x"></span><span class="chip-t"></span></div>
  <div class="bar"><i></i></div><div class="chip-s"></div></div>`;

function tile(u, d) {
  if (u.free) {
    const g = u.free;
    return `<div class="box gpu other"><div class="linked">${chip(g.gpu)}</div>
      <div class="free-body"><div class="mid muted">${!g.p100 ? "not used by Neo" : g.foreign ? "in use by another program" : "free"}</div>
        <div class="muted small">${!g.p100 ? "Neo runs on Tesla P100s" : g.foreign ? "Neo can use it once the other program has left it" : g.small ? "12 GB: a model's experts are partly sent from system memory" : ""}</div></div>
      ${g.p100 && !g.foreign ? `<button class="btn primary card-btn" data-loader="" data-on="${g.gpu}">Load a model here</button>` : ""}</div>`;
  }
  const m = u.model, n = u.c ? u.c.slots.length : 0;
  return `<div class="box gpu model${u.gpus.length > 1 ? " pair" : ""}" style="--m:${colourOf(m.key)}">
    <div class="mhead"><h3>${esc(m.short)} ${quant(m)}</h3><span class="muted small mctx"></span></div>
    <div class="linked">${u.gpus.map(chip).join(`<div class="joint" title="These two cards serve the model together, each with half of it">${LINK}</div>`)}</div>
    <div class="mline"><span class="big card-rate"></span><span class="muted card-what"></span></div>
    ${n ? `<div class="slots n${n}">${u.c.slots.map((x, i) => `<div class="slot" data-slot="${i}">
        <div class="slot-h"><span class="slot-dot"></span><span>${n > 1 ? i + 1 : "conversation"}</span><span class="slot-c"></span></div>
        <div class="slot-n"><div><b class="w"></b><small></small></div><div><b class="r"></b><small></small></div></div>
        ${svgSpark("slot-g")}<div class="bar"><i></i></div><div class="slot-t"><span></span><span class="wide"></span></div></div>`).join("")}</div>`
      : `<div class="wait"><div class="bar"><i></i></div></div>`}
    <div class="muted small card-hw"></div>
    <div class="card-act"><button class="btn" data-unload="${m.key}" data-on="${u.gpus.join("+")}">Unload</button><button class="btn" data-loader="${m.key}" data-on="${m.cards}">Change</button></div></div>`;
}

function renderCards(d) {
  const host = $("cards"), us = units(d), hw = hwOf(d);
  const shape = us.map((u) => u.free ? `f${u.gpus}${u.free.foreign ? "x" : ""}` : `${u.model.key}:${u.gpus}:${u.model.cards}:${u.c ? u.c.slots.length : 0}`).join(" ");
  if (host.dataset.shape !== shape) {
    host.dataset.shape = shape;
    host.innerHTML = us.map((u) => tile(u, d)).join("");
    const n = us.reduce((a, u) => a + u.gpus.length, 0), per = n <= 4 ? n : 4;  // cards in a row; a pair takes the room of its two
    [...host.children].forEach((el, i) => el.style.setProperty("--span", Math.min(12, (12 / per) * us[i].gpus.length)));
    host.classList.toggle("compact", n > 4);
    asking = null;
  }
  us.forEach((u, i) => {
    const el = host.children[i];
    for (const g of u.gpus) {
      const c = el.querySelector(`[data-gpu="${g}"]`), h = hw[g] || {};
      c.querySelector(".chip-x").textContent = h.pcie_width ? `x${h.pcie_width}` : "";
      c.querySelector(".chip-t").textContent = h.temp == null ? "" : `${fmt(h.temp)} °C`;
      c.querySelector(".bar > i").style.width = `${pct(h.mem_used, h.mem_total)}%`;
      c.querySelector(".chip-s").textContent = h.mem_total ? `${gb(h.mem_used)} / ${gb(h.mem_total)} GB · ${fmt(h.power)} W · ${fmt(h.util)}%` : "";
    }
    if (u.free) return;
    const m = u.model, c = u.c, rate = el.querySelector(".card-rate"), what = el.querySelector(".card-what");
    el.querySelector(".mctx").textContent = `${ktok(m.context)} context · ${m.slots} at once`;
    const off = (m.leaving || []).includes(u.gpus.join("+")), busy = m.state !== "ready" || off;
    el.classList.toggle("busy", busy);
    for (const b of el.querySelectorAll(".card-act .btn")) b.disabled = busy;
    if (busy || !c) {
      rate.innerHTML = `<span class="r">${m.state === "unloading" || off ? "unloading…" : `loading… ${fmt(100 * (m.progress || 0))}%`}</span>`;
      what.textContent = m.state === "unloading" || off ? "an answer in progress is finished first" : "";
      const bar = el.querySelector(".wait .bar > i");
      if (bar) { bar.style.width = `${100 * (m.progress || 0)}%`; bar.style.background = "var(--m)"; }
      if (!c) return;
    } else {
      const run = c.slots.filter((x) => x.phase !== "idle"), nw = run.filter((x) => x.phase === "writing").length, nr = run.length - nw, free = c.slots.length - run.length;
      rate.innerHTML = !run.length ? "idle" : (nw ? `<span class="w">${fmt(c.rate)}</span> <span class="unit">tok/s writing</span> ` : "") +
        (nr ? `<span class="r">${c.read_rate ? fmt(c.read_rate) : "–"}</span> <span class="unit">${nw ? "" : "tok/s "}reading</span>` : "");
      what.textContent = c.slots.length > 1 ? [nw ? `${nw} writing` : "", nr ? `${nr} reading` : "", free ? `${free} free` : ""].filter(Boolean).join(" · ")
        : run.length ? `${c.phase} conversation ${c.conv}` : c.last_conv ? `last: conversation ${c.last_conv}, ${secs(d.now - c.last_end)} ago` : "nothing yet";
    }
    c.slots.forEach((x, k) => renderSlot(el.querySelector(`[data-slot="${k}"]`), x, c, d));
    el.querySelector(".card-hw").textContent = `Apps call it ${m.name}` + (c.parked_here ? ` · ${c.parked_here} conversation${c.parked_here > 1 ? "s" : ""} set aside` : "") + (c.experts ? ` · ${c.experts} of 256 experts a layer on the card` : "");
  });
  // what is not on a card: a download, a model that could not be loaded
  $("model-notes").innerHTML = (d.library || []).map((m) => m.state === "getting" ? `<div class="note">${quant(m)} <span>Downloading ${esc(m.short)}: ${fmt(100 * (m.progress || 0))}% of ${fmt(m.size / 1e9)} GB</span></div>`
    : m.error && m.state !== "loading" ? `<div class="note bad-note">${quant(m)} <span>${esc(m.short)}: ${esc(m.error)}</span>${m.state === "failed" ? `<button class="linkish" data-dismiss="${m.key}">Dismiss</button>` : ""}</div>` : "").join("");
  if (loader) loaderLive(d);
}

// "Unload" asks on the tile itself
let asking = null;
function askUnload(b) {
  closeAsk();
  const el = b.closest(".gpu"), m = modelOf(last, b.dataset.unload);
  if (!m) return;
  asking = m.key;
  el.classList.add("asking");
  const keep = +(((last.totals || {}).stored || {}).bytes_limit || 0) > 0, on = b.dataset.on, all = m.cards.split(","), rest = all.filter((x) => x !== on), many = rest.length > 0;
  const free = (t) => `${cardsText(t)[0].toUpperCase() + cardsText(t).slice(1)} ${/[+,]/.test(t) ? "become" : "becomes"} free.`;
  el.insertAdjacentHTML("beforeend", `<div class="card-ask" role="alertdialog" aria-labelledby="ask-q" aria-describedby="ask-d"><div class="card-ask-q"><h3 id="ask-q">Unload ${esc(m.short)} ${esc(m.quant)}${many ? ` from ${cardsText(on)}` : ""}?</h3>
      <p class="muted" id="ask-d">${free(on)} An answer being written there is finished first. ${many ? `The ${rest.length > 1 ? "copies" : "copy"} on ${cardsText(rest.join(","))} ${rest.length > 1 ? "go" : "goes"} on, and ${rest.length > 1 ? "take" : "takes"} over its conversations.`
        : (keep ? "Conversations of 2,048 tokens or more are kept on the drive." : "Its conversations are read again when they come back.") + " The other models go on."}</p></div>
    <div class="card-ask-btns"><button class="btn danger" data-unload-now="${m.key}" data-on="${on}">Unload</button>${many ? `<button class="btn" data-unload-now="${m.key}">Unload all ${all.length}</button>` : ""}<button class="btn" data-ask-cancel>Cancel</button></div></div>`);
  el.querySelector("[data-ask-cancel]").focus();
}
function closeAsk() {
  asking = null;
  for (const el of document.querySelectorAll("#cards .card-ask")) { el.parentElement.classList.remove("asking"); el.remove(); }
}

document.addEventListener("click", (e) => {
  const at = (s) => e.target.closest && e.target.closest(s);
  let b;
  if (at("#cards [data-ask-cancel]")) return closeAsk();
  if ((b = at("[data-unload-now]"))) { closeAsk(); return send("/neo/unload", {model: b.dataset.unloadNow, ...(b.dataset.on ? {cards: b.dataset.on} : {})}); }
  if ((b = at("[data-dismiss]"))) return send("/neo/unload", {model: b.dataset.dismiss});
  if ((b = at("[data-unload]"))) return askUnload(b);
  if ((b = at("[data-loader]"))) return openLoader(b.dataset.loader || null, b.dataset.on || "");
});
const send = (path, body) => api(path, body).then(tick).catch((err) => { if (err.message !== "key") alert(err.message); });

// ======================================================================= load a model
// the context sizes offered; setup/neolib/conf.py has the same list
const CONTEXTS = [["65536", "64K"], ["131072", "128K"], ["262144", "256K"], ["524288", "512K"], ["786432", "768K"], ["1048576", "1M"]];
const INDEX = [["auto", "automatic"], ["32", "32-bit (exact)"], ["16", "16-bit"], ["8", "8-bit (longest contexts)"]];
let loader = null;  // {info, model, cards: [0, 1], one: work as one, context, slots, index, touched}

async function openLoader(model, on) {
  window.openPop("dialog");
  $("pop-title").textContent = "Load a model";
  $("pop-panel").className = "panel loader";
  $("pop-body").innerHTML = `<p class="muted">Looking at the cards…</p>`;
  let info;
  try { info = await api("/neo/models"); } catch (e) { closePop(); if (e.message !== "key") alert(e.message); return; }
  const first = info.models.find((m) => m.there && m.state === "off") || info.models.find((m) => m.there) || info.models[0];
  loader = {info, model: model || first.key, cards: on ? on.split(/[+,]/).map(Number) : [], one: !on.includes(","), touched: !!on};
  $("pop-body").innerHTML = `
    <div class="step"><h3>Model</h3><div class="models" id="ld-models"></div></div>
    <div class="step"><h3>Cards</h3><div class="pick" id="ld-cards"></div><svg id="ld-link" class="bracket" aria-hidden="true"></svg>
      <div id="ld-how" class="seg" role="radiogroup" aria-label="How the cards work"></div></div>
    <div class="step opts"><label>Context <select id="ld-context"></select></label><label>Conversations at once <select id="ld-slots">${[1, 2, 3, 4].map((n) => `<option value="${n}">${n}</option>`).join("")}</select></label>
      <label>Context index <select id="ld-index">${INDEX.map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select></label></div>
    <div class="say" id="ld-say" aria-live="polite"></div>
    <div class="ld-end"><button class="btn" data-close>Cancel</button><button class="btn primary" id="ld-go">Load</button></div>`;
  window.closeDialog = () => { loader = null; window.closeDialog = null; };
  $("ld-models").addEventListener("click", (e) => { const b = e.target.closest("[data-m]"); if (b) chooseModel(b.dataset.m); });
  $("ld-cards").addEventListener("click", (e) => { const b = e.target.closest("[data-g]"); if (b && !b.disabled) toggleCard(+b.dataset.g); });
  $("ld-how").addEventListener("click", (e) => { const b = e.target.closest("[data-one]"); if (b) { loader.one = b.dataset.one === "1"; if (loader.one) evenCards(); drawLoader(); } });
  for (const [id, k] of [["ld-context", "context"], ["ld-slots", "slots"], ["ld-index", "index"]]) $(id).addEventListener("change", (e) => { loader[k] = e.target.value; drawLoader(); });
  $("ld-go").addEventListener("click", goLoad);
  if (!loader.cards.length && modelIn().cards) { loader.cards = modelIn().cards.split(/[+,]/).map(Number); loader.one = !modelIn().cards.includes(","); }
  chooseModel(loader.model);
}
const modelIn = () => loader.info.models.find((m) => m.key === loader.model);
const cardIn = (g) => loader.info.cards.find((c) => c.gpu === g);
const usable = (c, m) => c.p100 && !c.foreign && !(m.large && c.small);

function chooseModel(key) {
  loader.model = key;
  const m = modelIn();
  loader.context = String(m.context); loader.slots = String(m.slots); loader.index = m.index;
  loader.cards = loader.cards.filter((g) => cardIn(g) && usable(cardIn(g), m));
  if (!loader.touched || !loader.cards.length) {  // cards for it: where it is, where it was if that is free, else free ones; the large one on two
    const can = loader.info.cards.filter((c) => usable(c, m)), free = can.filter((c) => !c.model).map((c) => c.gpu), was = (m.cards || m.last || "").split(/[+,]/).filter(Boolean).map(Number);
    const there = was.length && was.every((g) => can.some((c) => c.gpu === g)) && (m.cards || was.every((g) => free.includes(g)));
    loader.cards = there ? was : (free.length ? free : can.map((c) => c.gpu)).slice(0, m.large ? 2 : 1);
    loader.one = there ? !(m.cards || m.last).includes(",") : true;
  } else if (m.large && loader.cards.length === 1) {  // one card was clicked for a model made for two: a free one joins it
    const more = loader.info.cards.find((c) => usable(c, m) && !c.model && !loader.cards.includes(c.gpu));
    if (more) loader.cards.push(more.gpu);
  }
  if (loader.one) evenCards();
  drawLoader();
}
function toggleCard(g) {
  loader.touched = true;
  loader.cards = loader.cards.includes(g) ? loader.cards.filter((x) => x !== g) : [...loader.cards, g];
  if (loader.cards.length === 3 && loader.one && loader.info.cards.length < 4) loader.cards.shift();  // two work as one: a third takes the place of the first
  drawLoader();
}
// cards work as one in twos: from three, the last one is let go, so that what is marked is what is linked
function evenCards() {
  loader.cards.sort((a, b) => a - b);
  if (loader.cards.length > 1 && loader.cards.length % 2) loader.cards.pop();
}
// the choice as ./neo load writes it: 0, 0+1, 0,1; "" while it is none
function chosen() {
  const c = [...loader.cards].sort((a, b) => a - b);
  if (c.length < 2 || !loader.one) return c.join(",");
  return c.length % 2 ? "" : c.map((x, i) => x + (i % 2 ? "," : "+")).join("").slice(0, -1);
}
// the longest context with this choice
function most(slots, index) {
  const l = loader.info.limits[loader.model], small = loader.cards.some((g) => (cardIn(g) || {}).small);
  const t = loader.cards.length > 1 && loader.one ? l.two : small && l.small ? l.small : l.one;
  return index === "auto" ? Math.max(t["16"][slots], t["8"][slots]) : t[index][slots];
}

function drawLoader() {
  const L = loader, m = modelIn(), live = (last && last.library) || L.info.models;
  $("ld-models").innerHTML = L.info.models.map((x) => { const y = live.find((z) => z.key === x.key) || x;
    return `<button type="button" class="mcard" data-m="${x.key}" aria-pressed="${x.key === L.model}" style="--m:${colourOf(x.key)}"><span class="mcard-h"><b>${esc(x.short)}</b>${quant(x)}</span>
      <span class="muted small">${esc(x.note)}</span><span class="small mstate">${y.state === "ready" ? `loaded on ${cardsText(y.cards)}` : y.state === "loading" ? "loading…" : y.state === "getting" ? `downloading, ${fmt(100 * (y.progress || 0))}%`
        : x.there ? "on this computer" : `${(x.size / 1e9).toFixed(1)} GB to download`}</span></button>`; }).join("");
  const pair = L.one && L.cards.length > 1;
  $("ld-cards").innerHTML = L.info.cards.map((c) => { const who = c.model && L.info.models.find((x) => x.key === c.model), no = !usable(c, m);
    return `<button type="button" class="pcard" data-g="${c.gpu}" aria-pressed="${L.cards.includes(c.gpu)}"${no ? " disabled" : ""} style="--m:${colourOf(L.model)}"><b>Card ${c.gpu}</b><span class="muted small">${Math.round(c.mem_mib / 1024)} GB</span>
      <span class="small">${!c.p100 ? "not a P100" : c.foreign ? "used by another program" : m.large && c.small ? "too small for it" : who ? `${esc(who.short)} ${quant(who)}` : "free"}</span></button>`; }).join("");
  $("ld-how").innerHTML = L.cards.length > 1 ? `<button type="button" role="radio" data-one="1" aria-checked="${L.one}">${LINK} Work together as one</button><button type="button" role="radio" data-one="0" aria-checked="${!L.one}">A copy on each</button>
    <span class="muted small">${L.one ? "Each card holds half of the model, and both work on every answer." : "Each card holds the whole model, so more conversations run at once."}</span>` : "";
  drawLink(pair);
  const list = [...CONTEXTS], now = L.context;
  if (!list.some(([v]) => v === now)) list.push([now, ktok(+now)]);
  const top = most(L.slots, L.index);
  if (!list.some(([v]) => +v === top)) list.push([String(top), `${ktok(top)} (the most that fits)`]);
  $("ld-context").innerHTML = list.sort((a, b) => a[0] - b[0]).map(([v, t]) => { const fits = +v <= top, few = [3, 2, 1].find((s) => s < +L.slots && +v <= most(s, L.index));
    return `<option value="${v}"${v === now ? " selected" : ""}${fits ? "" : " disabled"}>${t}${fits ? "" : few ? ` · fits with ${few} at once` : +v <= most(L.slots, "8") ? " · fits with the 8-bit index" : ""}</option>`; }).join("");
  $("ld-slots").value = L.slots; $("ld-index").value = L.index;
  plan();
}
// two cards that work as one: a line from one to the other below them, whatever is between
function drawLink(pair) {
  const svg = $("ld-link"), c = [...loader.cards].sort((a, b) => a - b), box = $("ld-cards").getBoundingClientRect();
  svg.toggleAttribute("hidden", !pair);
  if (!pair) return;
  svg.setAttribute("viewBox", `0 0 ${box.width} 22`); svg.style.width = `${box.width}px`;
  let p = "";
  for (let i = 0; i + 1 < c.length; i += 2) {
    const [x, y] = [c[i], c[i + 1]].map((g) => { const r = $("ld-cards").querySelector(`[data-g="${g}"]`).getBoundingClientRect(); return {x: r.left - box.left + r.width / 2, b: r.bottom - box.top}; });
    p += y.b - x.b > 4 ? "" : `<path d="M${x.x} 0 V8 Q${x.x} 14 ${x.x + 6} 14 H${y.x - 6} Q${y.x} 14 ${y.x} 8 V0"/><circle cx="${x.x}" cy="1" r="3"/><circle cx="${y.x}" cy="1" r="3"/>`;
  }
  svg.style.setProperty("--m", colourOf(loader.model));
  svg.innerHTML = p;
}

let planNo = 0;
async function plan() {
  const L = loader, m = modelIn(), say = $("ld-say"), go = $("ld-go"), cards = chosen(), no = ++planNo, y = modelOf(last || {}, m.key) || m;
  const text = (html, ok, label) => { say.innerHTML = html; go.disabled = !ok; go.textContent = label || "Load"; };
  L.switch = false; L.get = false;
  if (!m.there) {
    if (y.state === "getting") return text(`Downloading ${esc(m.short)} ${quant(m)}: ${fmt(100 * (y.progress || 0))}%. It goes on if you close this.`, false, "Downloading…");
    L.get = true;
    return text(`${esc(m.short)} ${quant(m)} is not on this computer yet. It is looked for on its drives first; if it is nowhere, ${(m.size / 1e9).toFixed(1)} GB are downloaded from Hugging Face.` + (m.error ? `<div class="bad">${esc(m.error)}</div>` : ""), true, "Get it");
  }
  if (!cards) return text(L.cards.length ? "Choose two cards to work as one, or a copy on each." : "Choose one card, or two.", false);
  if (+L.context > most(L.slots, L.index)) return text(`<span class="warn">${ktok(+L.context)} for each of ${L.slots} does not fit there: the most is ${ktok(most(L.slots, L.index))}.</span>`, false);
  const how = `${esc(m.short)} ${quant(m)} on <b>${cardsText(cards)}</b>${cards.includes("+") ? ", working as one" : cards.includes(",") ? ", a copy on each" : ""}.`;
  let r;
  try { r = await api("/neo/plan", {model: m.key, cards, context: L.context, slots: L.slots, index_bits: L.index}); }
  catch (e) { if (no === planNo && loader && e.message !== "key") text(`<span class="warn">${esc(e.message)}</span>`, false); return; }
  if (no !== planNo || !loader) return;
  const off = Object.entries(r.off).map(([k, g]) => { const x = L.info.models.find((z) => z.key === k); return `${esc(x.short)} ${quant(x)} is unloaded from ${cardsText(g)} first.`; });
  L.switch = off.length > 0 || r.again;
  if (r.already) return text(`${how} It is loaded there already.`, false);
  const slow = m.large && !cards.includes("+") ? " On one card it streams a part of itself from system memory: less than half as fast as on two." : "";
  text([how + slow, ...off, r.again ? "It is loaded already, so it stops and starts anew this way." : ""].filter(Boolean).join("<br>"), true, off.length ? "Swap" : r.again ? "Reload" : "Load");
}

async function goLoad() {
  const L = loader, go = $("ld-go");
  go.disabled = true;
  try {
    if (L.get) { await api("/neo/get", {model: L.model}); await tick(); return drawLoader(); }
    await api("/neo/load", {model: L.model, cards: chosen(), context: L.context, slots: L.slots, index_bits: L.index, switch: L.switch});
    closePop();
    tick();
  } catch (e) { if (e.message !== "key" && loader) $("ld-say").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
}
// while the window is open: a download that ends, a card that becomes free
let liveAt = "";
async function loaderLive(d) {
  const now = JSON.stringify([d.library.map((m) => [m.state, m.there, m.cards, m.error, m.state === "getting" ? Math.round(100 * m.progress) : 0]), d.gpus.map((g) => [g.model, g.foreign])]);
  if (now === liveAt || !$("ld-models")) return;
  liveAt = now;
  try { const info = await api("/neo/models"); if (loader) { loader.info = info; drawLoader(); } } catch (e) { /* the next tick tries again */ }
}
window.addEventListener("resize", () => { if (loader && $("ld-link")) drawLink(loader.one && loader.cards.length > 1); });
