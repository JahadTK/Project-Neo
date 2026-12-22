// Project Neo's web page: the Advanced tab (neo.conf through the server), the Hardware tab (the root helper) and the
// restart question. Uses neo.js's helpers: $, esc, fmt, gb, api, openPop, closePop.
"use strict";

const info = (text) => `<span class="info" tabindex="0">i<span class="tip">${esc(text)}</span></span>`;
const sw = (id, on, label) => `<button class="switch" type="button" role="switch" id="${id}" aria-checked="${on ? "true" : "false"}" aria-label="${esc(label)}"></button>`;
const isOn = (id) => $(id).getAttribute("aria-checked") === "true";
document.addEventListener("click", (e) => {
  const s = e.target.closest && e.target.closest(".switch");
  if (s && !s.disabled) { s.setAttribute("aria-checked", String(!isOn(s.id))); s.dispatchEvent(new Event("change", {bubbles: true})); }
});

let settings = null, original = {}, edits = {}, restartWatch = null;

window.openTab = (name) => { if (name === "advanced") loadAdvanced(); if (name === "hardware") loadHardware(); };
window.onStats = (d) => {
  // back: a new process that serves, or one started with no model (load_at_start = off), which never becomes ready by itself
  if (restartWatch && (d.ready || d.empty) && !d.restarting && d.up < (Date.now() / 1000 - restartWatch)) {
    restartWatch = null;
    $("banner").innerHTML = `<div class="banner">The server is back: ${esc(d.server.variant === "swift" ? "Swift" : "ISTA")}, ${ktok(d.server.context)} context, ` +
      (d.empty ? "no model loaded (Load it on the Monitor).</div>" : `cards ${esc(d.server.gpus.join(", "))}.</div>`);
    setTimeout(() => { $("banner").innerHTML = ""; }, 8000);
    if (tab === "advanced") loadAdvanced();
  } else if (d.restarting) {
    $("banner").innerHTML = `<div class="banner">Restarting${d.restarting.when === "after" ? " once the answers in progress are finished" : ""}… The page reconnects by itself.</div>`;
  }
};

// ======================================================================= Advanced
const OPTS = {
  variant: [["ista", "ISTA (the original)"], ["swift", "Swift (UkisAI's fine-tune)"]],
  context: [["65536", "64K"], ["131072", "128K"], ["262144", "256K"], ["524288", "512K"], ["786432", "768K"], ["1048576", "1M"]],
  ngram: [["auto", "automatic"], ["ram", "in memory"], ["drive", "from the drive"]],
  reasoning: [["off", "off"], ["low", "low"], ["high", "high"], ["xhigh", "extra high"]],
  loop_guard: [["off", "off"], ["report", "report only"], ["nudge", "nudge"], ["end_reasoning", "end the reasoning"], ["stop", "stop the answer"]],
  image_encoder: [["card", "the card"], ["processor", "the processor"]],
  slots: [["1", "1: the others wait"], ["2", "2"], ["3", "3"], ["4", "4"]],
  balance: [["writing", "writing first"], ["balanced", "balanced"], ["reading", "reading first"]],
  prompt_order: [["shortest", "shortest first"], ["turns", "take turns"], ["order", "in order"]],
  batch: [["auto", "automatic"], ["2048", "2,048 tokens"], ["1024", "1,024 tokens"], ["512", "512 tokens"]],
};
// the most context each slot count fits (conf.SLOT_CONTEXT), offered between the sizes above, and a size of one's own
const SLOT_MAX = [["191488", "187K (the most with 4 slots)"], ["289792", "283K (the most with 3 slots)"], ["478208", "467K (the most with 2 slots)"]];
OPTS.context = [...OPTS.context, ...SLOT_MAX].sort((a, b) => +a[0] - +b[0]).concat([["custom", "custom…"]]);
const SWITCHES = new Set(["images", "service", "load_at_start", "draft_mtp", "draft_lookup", "ngram_warm", "image_fetch"]);
const NUMBERS = new Set(["port", "loop_escalate", "stop_grace", "image_max_mb", "image_cache_mb", "image_max_tokens", "responses_mb"]);
const WIDE = new Set(["conversations_folder", "alias", "model", "ngram_file", "projector_file", "extra_args"]);
const LABEL = {variant: "Model file", gpus: "Cards", load_at_start: "Load the model at start", context: "Context", ngram: "N-gram table", images: "Images", reasoning: "Default reasoning",
               slots: "At once on each card", balance: "When one reads and others write", prompt_order: "When several prompts wait",
               conversations_ram: "Parked in memory", conversations_disk: "Parked on the drive", conversations_folder: "Folder on the drive",
               responses_mb: "Kept for apps to continue",
               host: "Open to the network", port: "Port", api_key: "API key", service: "Start with the computer",
               draft_mtp: "MTP drafting", draft_lookup: "N-gram drafting", loop_guard: "Loop guard", loop_escalate: "End a loop after",
               batch: "Prompt tokens per step", alias: "Model name for apps", stop_grace: "Time to finish at a stop", ngram_warm: "Load the n-gram table at start",
               image_fetch: "Fetch images from addresses", image_max_mb: "Largest image file", image_cache_mb: "Memory for recent images",
               image_max_tokens: "Most tokens per image", image_threads: "Threads for images", image_encoder: "Pictures are encoded on",
               model: "Where the model is", ngram_file: "Where the n-gram table is", projector_file: "Where the image projector is", extra_args: "Extra server options"};
const UNIT = {loop_escalate: "tokens", stop_grace: "s", image_max_mb: "MB", image_cache_mb: "MB", image_max_tokens: "tokens", responses_mb: "MB", conversations_ram: "GB", conversations_disk: "GB"};
const TIP = {
  variant: "Which model file the engine runs: ISTA, the original, or Swift, UkisAI's fine-tune that reasons for fewer tokens. Swift is downloaded (15.5 GB) the first time.",
  gpus: "Which cards serve requests. Each card holds the whole model, so the cards add up. A card is added or taken off while the others keep serving.",
  load_at_start: "On: the model loads on the cards when the server starts. Off: the server starts with no model, answers requests with an error, and leaves the cards free until you press Load on a card here or run ./neo load (./neo unload takes it off again). Takes effect at the next start.",
  context: "The longest conversation, in tokens. A longer context uses more memory, not more time. Custom takes any size in K up to 1024K; with several slots, each slot has the whole context, so the list shows the most that fits with 2, 3 and 4.",
  ngram: "Where the 41 GB n-gram table is read from. In memory is fastest; from the drive saves the memory. Answers are the same.",
  images: "Lets requests include PNG, JPEG and WebP pictures. The first time, the 0.9 GB image projector is downloaded.",
  reasoning: "How much the model reasons before answering, when a request doesn't say.",
  slots: "How many conversations a card serves at the same time. With more than one nobody waits for a free card, but each conversation is slower while others run. Each has the whole context, so a long context may not fit several times.",
  balance: "With several at once: how much of the card's time the writing conversations keep while another one's prompt is read.",
  prompt_order: "With several at once. Take turns: a part of each in turn, so every prompt moves on and all finish late. Shortest first: the prompt with the least left goes next, so a short question waits a few seconds and a long one waits for it. In order: one after the other, so a later prompt waits for all the earlier ones. Answers being written go on in every case, and no answer changes.",
  conversations_ram: "Memory for conversations set aside between turns, in GB. Automatic (auto) uses half of what is free; 0 turns it off.",
  conversations_disk: "Drive space, in GB, for conversations that no longer fit in memory. These also survive a restart. 0 is off.",
  conversations_folder: "Where conversations on the drive are kept. An SSD is best.",
  responses_mb: "Apps that use OpenAI's Responses API can continue a conversation by naming the last response instead of sending everything again. Those responses are kept in this much memory, the oldest given up first, and never on the drive. 0 keeps none.",
  host: "Off: only this computer can use the server. On: every device on your network can, at this computer's address.",
  port: "The port the server and this page use.",
  service: "Starts the server whenever the computer starts.",
  draft_mtp: "Guesses the next tokens with the model's own extra head, so several can be written in one step. Only the speed changes.",
  draft_lookup: "Guesses the next tokens from earlier text of the same conversation. Only the speed changes.",
  loop_guard: "What happens when the model starts repeating itself: nothing, a note in the response, a nudge out of it, ending the reasoning, or stopping the answer.",
  loop_escalate: "With nudge: if the loop goes on this many tokens after the nudge, the reasoning is ended. 0: never.",
  batch: "How many prompt tokens are read in one step. Smaller leaves more VRAM for context but reads prompts more slowly.",
  alias: "The model name apps see in the API.",
  stop_grace: "How long a running answer may finish when the server stops or restarts.",
  ngram_warm: "Reads the n-gram table into memory in the background right after the start, so the first answers draft at full speed.",
  image_fetch: "Lets requests give images as web addresses, which the server then downloads. Off accepts only images sent with the request.",
  image_max_mb: "Image files larger than this are refused.",
  image_cache_mb: "Keeps recently read images, so the same picture in a new conversation is not read again.",
  image_max_tokens: "Larger images are scaled down to this many tokens. Fewer reads faster; more keeps more detail.",
  image_threads: "How many processor threads work on images. Automatic uses one per core.",
  image_encoder: "Where pictures are encoded. On the card a photo takes about 0.6 seconds, in memory the card has anyway; its other conversations wait that long. On the processor it takes 5 to 7 seconds with AVX2 and minutes without, and other conversations go on.",
  model: "Where the model file is. Changing it here does not move the file.",
  ngram_file: "Where the n-gram table is, if it is not next to the model.",
  projector_file: "Where the image projector is, if it is not next to the model.",
  extra_args: "Options passed as they are to the server (see server/neo_server.py --help). For testing; most people leave it empty.",
  api_key: "A password that apps and this page must give. Changing it takes effect at once.",
};
const GROUPS = [["Model and engine", ["variant", "gpus", "load_at_start", "context", "ngram", "images", "reasoning"]],
                ["Conversations", ["slots", "balance", "prompt_order", "conversations_ram", "conversations_disk", "conversations_folder", "responses_mb"]],
                ["Access", ["host", "port", "api_key", "service"]]];
const MORE = [["Drafting and loops", ["draft_mtp", "draft_lookup", "loop_guard", "loop_escalate"]],
              ["Prompts and the server", ["batch", "alias", "stop_grace", "ngram_warm"]],
              ["Images", ["image_encoder", "image_fetch", "image_max_mb", "image_cache_mb", "image_max_tokens", "image_threads"]],
              ["Files", ["model", "ngram_file", "projector_file", "extra_args"]]];

async function loadAdvanced() {
  const v = $("view-advanced");
  try { settings = await api("/neo/settings"); } catch (e) { if (e.message !== "key") v.innerHTML = `<div class="box">${esc(e.message)}</div>`; return; }
  if (settings.error) { v.innerHTML = `<div class="box">${esc(settings.error)}</div>`; return; }
  original = {...settings.values}; edits = {};
  v.innerHTML = `<div class="grid g3" style="grid-template-columns:repeat(auto-fit,minmax(330px,1fr))">${GROUPS.map(([title, keys]) =>
      `<div class="box"><h3>${esc(title)}</h3>${keys.map(row).join("")}</div>`).join("")}</div>
    <details class="box more" id="more"${localStorage.getItem("neo.more") === "1" ? " open" : ""}><summary><h3 style="display:inline-flex;margin:0">More engine options</h3>
      <span class="muted small"> drafting, loops, prompt reading, images, files</span></summary>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(330px,1fr));margin:10px 0 0">${MORE.map(([title, keys]) =>
        `<div class="box inner"><h3>${esc(title)}</h3>${keys.map(row).join("")}</div>`).join("")}</div></details>
    ${settings.managed ? "" : `<div class="banner">This server was not started by ./neo, so the page can save settings but not restart it.</div>`}
    <div class="box" style="margin-top:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h3 style="margin:0">Updates ${info("Asks GitHub for the latest release when you click, and only then. Project Neo never looks for updates by itself, and the page does not update: ./neo update does, after testing the new version on your card.")}</h3>
        <button class="btn" id="update-check">Check for updates</button></div>
      <div id="update-result" class="muted small" style="margin-top:6px">Installed: version ${esc(settings.version || "?")}.</div></div>
    <div class="box" style="margin-top:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h3 style="margin:0">Server log ${info("What the server writes to .neo/server.log, the same as ./neo logs. Prompts and answers are not in it.")}</h3>
        <span style="display:flex;gap:10px;align-items:center"><input type="text" id="log-filter" placeholder="filter" style="width:130px;min-width:0">
        <select id="log-n"><option value="100">100 lines</option><option value="300" selected>300 lines</option><option value="1000">1,000 lines</option></select>
        <label class="muted small" style="display:flex;gap:6px;align-items:center">${sw("log-follow", true, "Follow")} follow</label></span></div>
      <pre class="log" id="log"></pre></div>
    <div class="applybar box" id="applybar" hidden><span id="apply-what"></span><span><button class="btn" id="discard">Discard</button> <button class="btn primary" id="apply">Apply</button></span></div>`;
  for (const k of Object.keys(LABEL)) if ($(`set-${k}`)) bind(k);
  $("set-slots").addEventListener("change", slotRows);
  slotRows();
  $("more").addEventListener("toggle", () => localStorage.setItem("neo.more", $("more").open ? "1" : "0"));
  $("discard").addEventListener("click", loadAdvanced);
  $("log-n").addEventListener("change", () => loadLog(true));
  $("log-filter").addEventListener("input", () => loadLog(false));
  loadLog(true);
  $("apply").addEventListener("click", apply);
  $("update-check").addEventListener("click", checkUpdates);
}

// "Check for updates": the server asks GitHub's API once per click (POST /neo/update-check); nothing is installed from here
async function checkUpdates() {
  const b = $("update-check"), out = $("update-result");
  b.disabled = true; out.textContent = "Asking GitHub…";
  let d;
  try { d = await api("/neo/update-check", {}); } catch (e) { b.disabled = false; if (e.message !== "key") out.textContent = e.message; return; }
  b.disabled = false;
  if (!d.ok) { out.innerHTML = `Installed: version ${esc(d.installed)}. ${esc(d.message)}`; return; }
  const when = d.published ? ` (${esc(new Date(d.published).toLocaleDateString())})` : "";
  const head = d.newer
    ? `<div class="banner" style="margin:8px 0">Version ${esc(d.latest)} is available; version ${esc(d.installed)} is installed.
         To update, run this in the Project Neo folder: <code>${esc(d.command)}</code>. It shows what is new, tests the new version on your card first, and keeps your models and settings.</div>`
    : d.newer === false ? `<div style="margin:6px 0">Version ${esc(d.installed)} is installed, and it is the newest (the latest release is ${esc(d.latest)}).</div>`
    : `<div style="margin:6px 0">Installed: ${esc(d.installed)}. Latest release: ${esc(d.latest)}.</div>`;
  out.innerHTML = head + `<div>${esc(d.name)}${when}${d.url ? ` · <a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">on GitHub</a>` : ""}</div>
    <pre class="log" id="update-notes" style="max-height:260px"></pre>`;
  $("update-notes").textContent = d.notes || "(no release notes)";
}

function row(k) {
  const v = settings.values[k], live = settings.live.includes(k);
  let ctl;
  if (k === "context") {  // a size from the list, or one's own in K (./neo config checks it, and that it fits with the slots)
    const mine = !OPTS.context.some(([val]) => val === String(v));
    ctl = `<span style="display:flex;gap:8px;align-items:center"><select id="set-context">${OPTS.context.map(([val, t]) =>
      `<option value="${val}"${(mine ? val === "custom" : val === String(v)) ? " selected" : ""}>${esc(t)}</option>`).join("")}</select>` +
      `<span id="set-context-own" ${mine ? "" : "hidden"}><input type="number" id="set-context-k" min="1" max="1024" step="1" ` +
      `value="${mine ? Math.round(+v / 1024) : ""}" style="width:90px;min-width:0" aria-label="Context in K"> K</span></span>`;
  } else if (OPTS[k]) ctl = `<select id="set-${k}">${OPTS[k].map(([val, t]) => `<option value="${val}"${val === String(v) ? " selected" : ""}>${esc(t)}</option>`).join("")}</select>`;
  else if (SWITCHES.has(k)) ctl = sw(`set-${k}`, v === "on", LABEL[k]);
  else if (k === "host") ctl = sw(`set-${k}`, !["127.0.0.1", "localhost", "::1"].includes(v), LABEL[k]);
  else if (k === "gpus") {
    const on = String(v).split(",");
    ctl = `<span id="set-gpus" style="display:flex;gap:10px;flex-wrap:wrap">${(settings.cards.length ? settings.cards : on.map((i) => ({index: +i, name: ""}))).map((c) =>
      `<label class="muted" title="${esc(c.name)}"><input type="checkbox" value="${c.index}"${on.includes(String(c.index)) ? " checked" : ""}> ${c.index}</label>`).join("")}</span>`;
  } else if (k === "api_key") ctl = `<span><span class="muted" id="key-state">${v ? "set" : "none"}</span> <button class="btn" id="set-api_key" type="button">${v ? "Change" : "Set"}</button></span>`;
  else ctl = `<span><input type="${NUMBERS.has(k) ? "number" : "text"}" id="set-${k}" value="${esc(v)}" ${k === "conversations_folder" ? 'placeholder=".neo/conversations"' : ""}${k === "extra_args" ? 'placeholder="none"' : ""} style="width:${WIDE.has(k) ? 220 : 110}px;min-width:0">${UNIT[k] ? ` <span class="muted small">${UNIT[k]}</span>` : ""}</span>`;
  return `<div class="setting" id="row-${k}"><span class="name">${esc(LABEL[k])} ${info(TIP[k])} <span class="tag${live ? " live" : ""}" hidden>${live ? "applies now" : "restart"}</span></span>${ctl}</div>`;
}

// balance and prompt order say who waits when a card serves several conversations: with one at a time they do nothing
function slotRows() {
  const one = value("slots") === "1";
  for (const k of ["balance", "prompt_order"]) {
    $(`row-${k}`).style.opacity = one ? 0.45 : "";
    $(`set-${k}`).disabled = one;
    $(`row-${k}`).title = one ? "Only with two or more at once on each card" : "";
  }
}

function value(k) {
  if (SWITCHES.has(k)) return isOn(`set-${k}`) ? "on" : "off";
  if (k === "host") return isOn("set-host") ? "0.0.0.0" : "127.0.0.1";
  if (k === "gpus") return [...$("set-gpus").querySelectorAll("input:checked")].map((x) => x.value).join(",");
  if (k === "context" && $("set-context").value === "custom") {
    const n = parseInt($("set-context-k").value, 10);
    return n > 0 ? String(n * 1024) : String(original.context);  // nothing typed yet: no change
  }
  return $(`set-${k}`).value.trim();
}

function bind(k) {
  if (k === "api_key") { $("set-api_key").addEventListener("click", keyDialog); return; }
  const el = $(`set-${k}`);
  const on = () => {
    const now = value(k);
    const same = k === "host" ? (["127.0.0.1", "localhost", "::1"].includes(original.host) === (now === "127.0.0.1")) : now === String(original[k]);
    if (same) delete edits[k]; else edits[k] = now;
    $(`row-${k}`).classList.toggle("changed", !same);
    $(`row-${k}`).querySelector(".tag").hidden = same;
    applyBar();
  };
  el.addEventListener("change", on);
  el.addEventListener("input", on);
  if (k === "context") {
    el.addEventListener("change", () => {
      const own = el.value === "custom";
      $("set-context-own").hidden = !own;
      if (own) { const box = $("set-context-k"); if (!box.value) box.value = Math.round(+original.context / 1024); box.focus(); on(); }
    });
    $("set-context-k").addEventListener("input", on);
  }
}

function needsRestart() { return Object.keys(edits).some((k) => !settings.live.includes(k)); }
function applyBar() {
  const n = Object.keys(edits).length, restart = needsRestart();
  $("applybar").hidden = !n;
  $("apply-what").innerHTML = `${n} change${n > 1 ? "s" : ""}` + (restart ? ` · <span class="w">the server restarts to use ${n > 1 ? "them" : "it"}</span>` : "");
  $("apply").textContent = restart ? "Apply and restart" : "Apply";
  if (edits.gpus === "") $("apply-what").innerHTML += ` · <span class="bad">pick at least one card</span>`;
  if (edits.host === "0.0.0.0" && !original.api_key) $("apply-what").innerHTML += ` · <span class="warn">no API key: anyone on the network can use it</span>`;
}

async function save() {
  const r = await api("/neo/settings", {changes: edits});
  const bad = Object.entries(r.results).filter(([, x]) => !x.ok);
  if (bad.length) throw new Error(bad.map(([k, x]) => `${LABEL[k] || k}: ${x.message || x.error}`).join("\n"));
  return r;
}

window.applyChanges = async (changes, what) => {
  if (!settings) { try { settings = await api("/neo/settings"); } catch (e) { flash(e.message, true); return; } }
  original = {...settings.values};
  edits = {...changes};
  applyTitle = what;
  return apply();
};
let applyTitle = null;

async function apply() {
  if (edits.gpus === "") return;
  if ("gpus" in edits && settings.live.includes("gpus") && !settings.empty) {  // cards change while the server runs, one at a time;
    // with no model loaded the setting is only saved: it is what ./neo load loads
    const was = String(original.gpus).split(",").map(Number), want = edits.gpus.split(",").map(Number);
    try {
      for (const g of want.filter((x) => !was.includes(x))) await api("/neo/cards", {action: "load", gpu: g});
      for (const g of was.filter((x) => !want.includes(x))) await api("/neo/cards", {action: "unload", gpu: g});
      flash("The cards are changing; the Monitor shows the progress.");
    } catch (e) { flash(e.message, true); }
    delete edits.gpus;
    if (!Object.keys(edits).length) { loadAdvanced(); return; }
  }
  if (!needsRestart()) {
    try { await save(); loadAdvanced(); flash("Saved; it applies now."); } catch (e) { flash(e.message, true); }
    return;
  }
  let plan;
  try { plan = await api("/neo/restart-plan"); } catch (e) { flash(e.message, true); return; }
  if (!plan.managed) { try { await save(); flash("Saved. This server was not started by ./neo: restart it yourself to use the changes."); loadAdvanced(); } catch (e) { flash(e.message, true); } return; }
  if (!plan.running && !plan.parked_ram) return doRestart("now", true, null);
  restartDialog(plan);
}

function restartDialog(plan) {
  window.openPop("dialog");
  $("pop-title").textContent = applyTitle ? `${applyTitle} needs a restart` : "These changes need a restart";
  applyTitle = null;
  $("pop-panel").className = "panel narrow";
  const keepPart = !plan.parked_ram ? "" : plan.storage
    ? `<label style="display:flex;gap:8px;align-items:flex-start;margin-top:10px"><input type="checkbox" id="rs-keep" checked> <span>Store the parked conversations on the drive, so they continue after the restart without being read again</span></label>`
    : plan.can_attach
    ? `<label style="display:flex;gap:8px;align-items:flex-start;margin-top:10px"><input type="checkbox" id="rs-keep" checked> <span>Keep the parked conversations: storing on the drive is off, so turn it on with <input type="number" id="rs-gb" value="20" min="1" style="width:70px;min-width:0"> GB</span></label>`
    : `<p class="muted">The ${plan.parked_ram} parked conversation${plan.parked_ram > 1 ? "s are" : " is"} lost by the restart and read again when ${plan.parked_ram > 1 ? "they come" : "it comes"} back: storing conversations on the drive is off ("Parked on the drive").</p>`;
  $("pop-body").innerHTML = `
    ${plan.running ? `<p>${plan.running} answer${plan.running > 1 ? "s are" : " is"} being written${plan.queued ? `, and ${plan.queued} request${plan.queued > 1 ? "s wait" : " waits"}` : ""}.</p>` : ""}
    ${plan.parked_ram ? `<p>${plan.parked_ram} conversation${plan.parked_ram > 1 ? "s are" : " is"} parked in memory or on the cards.</p>` : ""}
    ${keepPart}
    ${plan.parked_ram ? `<p class="muted small">Conversations under 2,048 tokens are quicker to read again than to store, so they are not kept.</p>` : ""}
    <div class="choices">
      ${plan.running ? `<button class="btn primary" id="rs-after">Restart after the ${plan.running > 1 ? `${plan.running} answers finish` : "answer finishes"} <span class="muted small">(new requests are turned away until it is back)</span></button>
        <button class="btn" id="rs-now">Restart now <span class="muted small">(stops the ${plan.running > 1 ? `${plan.running} answers` : "answer"})</span></button>`
        : `<button class="btn primary" id="rs-now">Restart</button>`}
      <button class="btn" data-close>Cancel</button></div>`;
  const go = (when) => doRestart(when, $("rs-keep") ? $("rs-keep").checked : false, $("rs-gb") && $("rs-keep").checked ? +$("rs-gb").value : null);
  if ($("rs-after")) $("rs-after").addEventListener("click", () => go("after"));
  $("rs-now").addEventListener("click", () => go("now"));
}

async function doRestart(when, keep, attachGb) {
  try {
    await save();
    await api("/neo/restart", {when, keep, attach_gb: attachGb});
    restartWatch = Date.now() / 1000;
    window.closePop();
    $("banner").innerHTML = `<div class="banner">Restarting${when === "after" ? " once the answers in progress are finished" : ""}… The page reconnects by itself.</div>`;
    loadAdvanced();
  } catch (e) { flash(e.message, true); }
}

function flash(text, bad) {
  $("banner").innerHTML = `<div class="banner" style="${bad ? "border-color:var(--red)" : ""};white-space:pre-line">${esc(text)}</div>`;
  setTimeout(() => { $("banner").innerHTML = ""; }, bad ? 15000 : 6000);
}

function keyDialog() {
  window.openPop("dialog");
  $("pop-title").textContent = original.api_key ? "Change the API key" : "Set an API key";
  $("pop-panel").className = "panel narrow";
  $("pop-body").innerHTML = `<p class="muted">Apps send it as "Authorization: Bearer KEY". This page asks for it too. At least 8 characters, no spaces.</p>
    <input type="password" id="k1" placeholder="New key" autocomplete="new-password" style="width:100%;margin-bottom:8px">
    <input type="password" id="k2" placeholder="The same key again" autocomplete="new-password" style="width:100%">
    <p class="small" id="k-msg" style="min-height:20px"></p>
    <div style="display:flex;justify-content:space-between;gap:8px">
      ${original.api_key ? `<button class="btn danger" id="k-remove">Remove the key</button>` : "<span></span>"}
      <span><button class="btn" data-close>Cancel</button> <button class="btn primary" id="k-set">Set key</button></span></div>`;
  const check = () => {
    const a = $("k1").value, b = $("k2").value;
    const msg = !a ? "" : /\s/.test(a) ? "No spaces." : a.length < 8 ? "At least 8 characters." : !b ? "Type it again below." : a !== b ? "The two do not match." : "✓ The two match.";
    $("k-msg").textContent = msg;
    $("k-msg").className = `small ${msg.startsWith("✓") ? "good" : "warn"}`;
    return msg.startsWith("✓");
  };
  $("k1").addEventListener("input", check);
  $("k2").addEventListener("input", check);
  $("k-set").addEventListener("click", () => { if (check()) setKey($("k1").value); });
  if ($("k-remove")) $("k-remove").addEventListener("click", () => {
    const open = !["127.0.0.1", "localhost", "::1"].includes(original.host);
    $("k-msg").innerHTML = open ? `<span class="warn">The server is open to the network: without a key anyone on it can use it.</span> <button class="btn danger" id="k-sure">Remove anyway</button>` : "";
    if (open) $("k-sure").addEventListener("click", () => setKey("")); else setKey("");
  });
  $("k1").focus();
}

async function setKey(k) {
  try {
    const r = await api("/neo/settings", {changes: {api_key: k}});
    if (!r.results.api_key.ok) throw new Error(r.results.api_key.message);
    key = k;
    if (k) sessionStorage.setItem("neo.key", k); else sessionStorage.removeItem("neo.key");
    if (localStorage.getItem("neo.key") !== null) { if (k) localStorage.setItem("neo.key", k); else localStorage.removeItem("neo.key"); }
    window.closePop();
    flash(k ? "The new key is in use." : "The key is removed.");
    loadAdvanced();
  } catch (e) { $("k-msg").textContent = e.message; $("k-msg").className = "small bad"; }
}

// ======================================================================= Hardware
// Laid out with the save bar first, cards and processor side by side, fans across the page with
// curves whose five points are dragged up and down. Every change applies at once through the helper (neo_hardware.py).
const CURVE_X = [0, 25, 50, 75, 100];
const SENSOR_NAMES = {cpu: "processor", gpu_max: "hottest card", systin: "board (SYSTIN)", cputin: "board (CPUTIN)", nvme: "NVMe drive"};
const sensorName = (k) => SENSOR_NAMES[k] || (k.startsWith("gpu") ? `card ${k.slice(3)}` : k);
let hw = null, hwTimer = null, hwDrag = null;

async function loadHardware(keepForm) {
  const v = $("view-hardware");
  let st;
  try { st = await api("/neo/hardware/state"); }
  catch (e) {
    if (e.message === "key") return;
    v.innerHTML = `<div class="box"><h3>Hardware controls are off</h3>
      <p>Power limits, clocks, the processor's boost and power limit, and fan curves can be set here. They need a small helper that runs as the
      administrator, so it is off until you turn it on. In the install folder, run:</p>
      <pre class="cmd">sudo ./neo hardware enable</pre>
      <p class="muted small">It changes nothing until you change something here. <code>sudo ./neo hardware disable</code> removes it again;
      <code>--dry-run</code> tries the page without touching the hardware.</p></div>`;
    hw = null;
    return;
  }
  if (keepForm && hw) { hw.now = st.now; hw.unsaved = st.unsaved; hw.history = st.history; hwLive(); return; }
  hw = st;
  renderHardware();
}

function renderHardware() {
  const v = $("view-hardware"), s = hw.live, now = hw.now, cards = Object.entries(now.gpus);
  const clocks = cards.length ? cards.map(([, g]) => new Set(g.clocks)).reduce((a, b) => new Set([...a].filter((x) => b.has(x)))) : new Set();
  const clockOpts = (val, none) => `<option value=""${!val ? " selected" : ""}>${none}</option>` + [...clocks].sort((a, b) => b - a).map((c) => `<option value="${c}"${+val === c ? " selected" : ""}>${c} MHz</option>`).join("");
  const lims = cards.map(([, g]) => g).filter((g) => g.min != null);
  const lo = lims.length ? Math.max(...lims.map((g) => g.min)) : 100, hi = lims.length ? Math.min(...lims.map((g) => g.max)) : 300;
  const pls = Object.values(s.gpu.power_limits), same = new Set(pls).size <= 1;
  v.innerHTML = `
    <div class="box savebar" style="margin-bottom:10px">
      <span id="hw-state" class="muted"></span>
      <span style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
        <label class="muted small" style="display:flex;gap:6px;align-items:center">${sw("hw-boot", s.apply_at_boot, "Apply at boot")} apply at boot ${info("Applies the saved settings each time the computer starts.")}</label>
        <button class="btn" id="hw-undo">Undo all</button> <button class="btn primary" id="hw-save">Save for boot</button></span></div>
    ${hw.dry_run ? `<div class="banner">Dry run: the helper reads everything but changes nothing. What it would do is listed at the bottom.</div>` : ""}
    <div class="grid g2">
    <div class="box"><h3>Cards</h3>
      <div class="setting"><span class="name">Power limit ${info(`The most power each card may draw (${lo}–${hi} W). Lower runs cooler and quieter, a little slower.`)}</span>
        <span><input type="number" id="hw-pl" min="${lo}" max="${hi}" step="5" value="${same && pls.length ? pls[0] : ""}" placeholder="${same ? "" : "mixed"}" style="width:90px;min-width:0"> W</span></div>
      <div class="setting"><span class="name">Clock cap ${info("Holds the cards at this clock or lower. Stock lets them boost on their own.")}</span>
        <select id="hw-cap">${clockOpts(s.gpu.clock_cap, "stock")}</select></div>
      <div class="setting"><span class="name">Low clocks when idle ${info("Drops the cards to a low clock after 3 seconds with nothing to do, and back at once when work comes.")}</span>
        <span style="display:flex;gap:8px;align-items:center"><select id="hw-idle" ${s.gpu.idle_clock ? "" : "hidden"}>${clockOpts(s.gpu.idle_clock || 544, "–")}</select>${sw("hw-idle-on", !!s.gpu.idle_clock, "Low clocks when idle")}</span></div>
      <div class="setting"><span class="name">Persistence mode ${info("Keeps the cards ready between programs, so they start at once and keep these settings.")}</span>${sw("hw-pm", s.gpu.persistence, "Persistence mode")}</div>
      <table class="small" style="margin-top:8px"><tr><th>card</th><th class="num">temp.</th><th class="num">power</th><th class="num">limit</th><th class="num">clock</th></tr>
        ${cards.map(([i]) => `<tr><td>${esc(i)}</td><td class="num" id="hw-t-${i}"></td><td class="num" id="hw-p-${i}"></td><td class="num" id="hw-l-${i}"></td><td class="num" id="hw-c-${i}"></td></tr>`).join("")}</table>
      <div class="muted small" id="hw-idle-now" style="margin-top:4px"></div>
    </div>
    <div class="box"><h3>Processor</h3>
      ${hw.can.boost ? `<div class="setting"><span class="name">Boost ${info("Lets the processor run above its base clock. Off runs cooler; prompts and images are handled more slowly.")}</span>${sw("hw-boost", s.cpu.turbo, "Boost")}</div>` : ""}
      <div class="setting"><span class="name">Governor ${info("How the clock follows the load. schedutil is the usual choice; performance stays high; powersave stays low.")}</span>
        <select id="hw-gov">${(now.cpu.governors.length ? now.cpu.governors : [s.cpu.governor]).map((g) => `<option${g === s.cpu.governor ? " selected" : ""}>${esc(g)}</option>`).join("")}</select></div>
      ${hw.can.pl1 ? `<div class="setting"><span class="name">Power limit ${info("The most power the processor may draw over time. Empty uses the board's own limit.")}</span>
        <span><input type="number" id="hw-pl1" min="35" max="400" step="5" value="${s.cpu.pl1_w || ""}" placeholder="${fmt(now.cpu.pl1_default_w)}" style="width:90px;min-width:0"> W</span></div>` : ""}
      <dl class="kv" style="margin-top:10px" id="hw-cpu-now"></dl>
    </div></div>
    ${hw.can.fans ? `<div class="box" style="margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h3 style="margin:0">Fans ${info("Each fan can follow the board's own curve, run at a fixed speed, or follow a curve on a temperature you pick. Drag a curve's points up or down.")}</h3>
        <button class="btn" id="hw-all-bios">All on the board's curve</button></div>
      <div class="fans">${hw.headers.map((i) => fanRow(String(i))).join("")}</div>
      <div class="safety">
        <div class="setting"><span class="name">Full speed above ${info("Every fan set here goes to full speed when the processor or a card reaches this temperature.")}</span>
          <span style="display:flex;gap:8px;align-items:center"><span id="hw-full-box" ${s.safety.full_above_c == null ? "hidden" : ""}><input type="number" id="hw-full" min="60" max="100" value="${s.safety.full_above_c ?? 85}" style="width:70px;min-width:0"> °C</span>${sw("hw-full-on", s.safety.full_above_c != null, "Full speed above")}</span></div>
        <div class="setting"><span class="name">Lowest fan speed ${info("No fixed speed or curve goes below this.")}</span><span><input type="number" id="hw-min" min="10" max="100" value="${s.safety.min_pct}" style="width:70px;min-width:0"> %</span></div>
        <div class="muted small" id="hw-safety-now"></div>
      </div></div>` : ""}
    <div class="box" id="hw-history"></div>`;
  hwBind();
  hwLive();
}

function fanRow(k) {
  const s = hw.live, f = s.fans[k] = s.fans[k] || {name: `fan${k}`, mode: "bios", pct: 60, sensor: "cpu", min_c: 30, max_c: 85, points: [30, 40, 60, 85, 100]};
  return `<div class="fan" data-fanrow="${k}">
    <div><input type="text" data-fan="${k}" data-k="name" value="${esc(f.name)}" aria-label="Fan name" style="width:100%;min-width:0"><div class="muted small">header ${k} · <span id="hw-rpm-${k}"></span></div></div>
    <select data-fan="${k}" data-k="mode" aria-label="Mode"><option value="bios"${f.mode === "bios" ? " selected" : ""}>board's curve</option><option value="fixed"${f.mode === "fixed" ? " selected" : ""}>fixed</option><option value="curve"${f.mode === "curve" ? " selected" : ""}>curve</option></select>
    <div class="fan-body">${f.mode === "fixed"
      ? `<div style="display:flex;gap:10px;align-items:center"><input type="range" min="0" max="100" value="${f.pct}" data-fan="${k}" data-k="pct" style="flex:1"><b id="hw-pct-${k}">${f.pct}%</b></div>`
      : f.mode === "curve" ? `<div class="curve-wrap">${curveSvg(k, f)}</div>` : `<span class="muted small">the board's own curve runs this fan</span>`}</div>
    <div class="fan-src">${f.mode === "curve" ? `<select data-fan="${k}" data-k="sensor" aria-label="Sensor">${hw.sensors.map((x) => `<option value="${x}"${x === f.sensor ? " selected" : ""}>${esc(sensorName(x))}</option>`).join("")}</select>
      <label class="muted small">from <input type="number" data-fan="${k}" data-k="min_c" value="${f.min_c}" style="width:58px;min-width:0"> to <input type="number" data-fan="${k}" data-k="max_c" value="${f.max_c}" style="width:58px;min-width:0"> °C</label>` : ""}
      <span class="muted small" id="hw-now-${k}"></span></div></div>`;
}

function curveSvg(k, f) {
  const W = 300, H = 74, y = (p) => H - 8 - (p / 100) * (H - 16), x = (c) => 8 + (c / 100) * (W - 16);
  const pts = f.points.map((p, i) => [x(CURVE_X[i]), y(p)]);
  return `<svg class="curve" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" data-curve="${k}">
    ${[0, 50, 100].map((p) => `<line class="grid" x1="0" y1="${y(p)}" x2="${W}" y2="${y(p)}"/>`).join("")}
    <polygon class="area" points="${x(0)},${y(0)} ${pts.map((p) => p.join(",")).join(" ")} ${x(100)},${y(0)}"/>
    <polyline class="line" points="${pts.map((p) => p.join(",")).join(" ")}"/>
    <line class="now" id="hw-curve-now-${k}" x1="-10" y1="0" x2="-10" y2="${H}"/>
    ${pts.map((p, i) => `<circle class="pt" cx="${p[0]}" cy="${p[1]}" r="6" data-pt="${i}"><title>${f.points[i]}%</title></circle>`).join("")}
    <text x="10" y="12">${f.points[4]}%</text><text x="10" y="${H - 11}">${f.min_c} °C</text><text x="${W - 10}" y="${H - 11}" text-anchor="end">${f.max_c} °C</text></svg>`;
}

// live readings only: the form keeps what is being edited
function hwLive() {
  if (!hw) return;
  const now = hw.now, sen = now.sensors || {}, s = hw.live;
  const set = (id, html) => { const el = $(id); if (el) el.innerHTML = html; };
  set("hw-state", hw.unsaved ? `<span class="w">Changed since the last save.</span> Changes apply at once and last until the computer restarts, unless saved.`
                             : "Everything here is saved. Changes apply at once.");
  if ($("hw-undo")) $("hw-undo").disabled = !hw.unsaved;
  for (const [i, g] of Object.entries(now.gpus)) {
    set(`hw-t-${i}`, `${fmt(g.temp)} °C`); set(`hw-p-${i}`, `${fmt(g.power)} W`); set(`hw-l-${i}`, `${fmt(g.limit)} W`); set(`hw-c-${i}`, `${fmt(g.clock)} MHz`);
  }
  set("hw-idle-now", now.idle_clocks ? "The cards are at their idle clock now." : "");
  const c = now.cpu;
  set("hw-cpu-now", `<dt>Temperature</dt><dd>${fmt(sen.cpu)} °C</dd><dt>Boost</dt><dd>${c.turbo == null ? "–" : c.turbo ? "on" : "off"}</dd>
    <dt>Governor</dt><dd>${esc(c.governor || "–")}</dd><dt>Power limit</dt><dd>${fmt(c.pl1_w)} W${c.tdp_w ? ` (rated ${fmt(c.tdp_w)} W)` : ""}</dd>`);
  for (const [k, f] of Object.entries(now.fans || {})) {
    const conf = s.fans[k] || {};
    set(`hw-rpm-${k}`, f.rpm ? `${fmt(f.rpm)} rpm` : "no fan");
    const t = conf.mode === "curve" ? sen[conf.sensor] : null, target = now.targets[k];
    set(`hw-now-${k}`, conf.mode === "bios" ? `${fmt(100 * f.pwm / 255)}% now` : conf.mode === "curve" ? `${esc(sensorName(conf.sensor))} ${fmt(t)} °C → ${fmt(target)}%` : `${fmt(target ?? conf.pct)}%`);
    const line = $(`hw-curve-now-${k}`);
    if (line && t != null) {
      const xx = 8 + Math.max(0, Math.min(1, (t - conf.min_c) / (conf.max_c - conf.min_c))) * 284;
      line.setAttribute("x1", xx); line.setAttribute("x2", xx);
    }
  }
  set("hw-safety-now", now.overheat ? `<span class="bad">Over the limit: the fans are at full speed.</span>` : "");
  set("hw-history", `<h3>Recent changes</h3>` + (hw.history.length ? hw.history.slice(0, 6).map((h) => `<div class="muted small">${clock(h.time)} · ${esc(h.why)}: ${esc(h.done.join(", "))}${h.errors.length ? ` <span class="bad">${esc(h.errors.join("; "))}</span>` : ""}</div>`).join("")
    : `<div class="muted small">None since the helper started.</div>`));
}

function hwSend(path, soon) {
  clearTimeout(hwTimer);
  hwTimer = setTimeout(async () => {
    try {
      const r = await api(`/neo/hardware/${path}`, {settings: hw.live});
      const keep = hw.live;
      hw = r.state;
      if (path === "apply") { hw.live = keep; hwLive(); } else renderHardware();
      if (r.errors.length) flash(r.errors.join("\n"), true);
    } catch (e) { flash(e.message, true); loadHardware(); }
  }, soon ? 400 : 0);
}

function hwBind() {
  const s = hw.live;
  const on = (id, fn, redraw) => { const el = $(id); if (el) el.addEventListener("change", () => { fn(el); if (redraw) renderHardware(); hwSend("apply", true); }); };
  on("hw-pl", (el) => { if (el.value) for (const i of Object.keys(hw.now.gpus)) s.gpu.power_limits[i] = +el.value; });
  on("hw-cap", (el) => { s.gpu.clock_cap = el.value ? +el.value : null; });
  on("hw-idle", (el) => { s.gpu.idle_clock = +el.value; });
  on("hw-idle-on", () => { s.gpu.idle_clock = isOn("hw-idle-on") ? (+$("hw-idle").value || 544) : null; }, true);
  on("hw-pm", () => { s.gpu.persistence = isOn("hw-pm"); });
  on("hw-boost", () => { s.cpu.turbo = isOn("hw-boost"); });
  on("hw-gov", (el) => { s.cpu.governor = el.value; });
  on("hw-pl1", (el) => { s.cpu.pl1_w = el.value ? +el.value : null; });
  on("hw-full", (el) => { s.safety.full_above_c = +el.value; });
  on("hw-full-on", () => { s.safety.full_above_c = isOn("hw-full-on") ? (+$("hw-full").value || 85) : null; }, true);
  on("hw-min", (el) => { s.safety.min_pct = +el.value; });
  on("hw-boot", () => { s.apply_at_boot = isOn("hw-boot"); });
  for (const el of document.querySelectorAll("[data-fan]")) {
    const ev = el.type === "range" ? "input" : "change";
    el.addEventListener(ev, () => {
      const f = s.fans[el.dataset.fan];
      f[el.dataset.k] = el.type === "number" || el.type === "range" ? +el.value : el.value;
      if (el.dataset.k === "pct") $(`hw-pct-${el.dataset.fan}`).textContent = `${el.value}%`;
      if (["mode", "sensor", "min_c", "max_c"].includes(el.dataset.k)) renderHardware();
      hwSend("apply", true);
    });
  }
  if ($("hw-all-bios")) $("hw-all-bios").addEventListener("click", () => { for (const f of Object.values(s.fans)) f.mode = "bios"; renderHardware(); hwSend("apply"); });
  $("hw-undo").addEventListener("click", () => hwSend("revert"));
  $("hw-save").addEventListener("click", () => hwSend("save"));
}

// dragging a curve's point up or down (mouse or finger)
document.addEventListener("pointerdown", (ev) => {
  const pt = ev.target.closest && ev.target.closest("[data-pt]");
  if (!pt || !hw) return;
  const svg = pt.closest("svg");
  hwDrag = {k: svg.dataset.curve, i: +pt.dataset.pt, svg};
  ev.preventDefault();
});
document.addEventListener("pointermove", (ev) => {
  if (!hwDrag) return;
  const r = hwDrag.svg.getBoundingClientRect(), H = 74;
  const pct = Math.round(Math.max(0, Math.min(100, 100 * ((r.bottom - ev.clientY) / r.height * H - 8) / (H - 16))));
  const f = hw.live.fans[hwDrag.k];
  f.points[hwDrag.i] = pct;
  hwDrag.svg.outerHTML = curveSvg(hwDrag.k, f);
  hwDrag.svg = document.querySelector(`svg[data-curve="${hwDrag.k}"]`);
});
document.addEventListener("pointerup", () => { if (hwDrag) { hwDrag = null; hwSend("apply", true); } });
setInterval(() => {
  if (tab === "hardware" && !document.hidden && hw && !hwDrag) loadHardware(true);
  else if (tab === "hardware" && !hw && !document.hidden) loadHardware();
}, 3000);

// the server log on the Advanced tab: follows the end while "follow" is on
let logLines = [];
async function loadLog(fetchIt) {
  const el = $("log");
  if (!el) return;
  if (fetchIt) { try { logLines = (await api(`/neo/log?n=${$("log-n").value}`)).lines; } catch (e) { return; } }
  const f = $("log-filter").value.trim().toLowerCase();
  const atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 20;
  el.textContent = (f ? logLines.filter((l) => l.toLowerCase().includes(f)) : logLines).join("\n") || "(empty)";
  if (isOn("log-follow") && (atEnd || fetchIt === "first")) el.scrollTop = el.scrollHeight;
}
setInterval(() => { if (tab === "advanced" && !document.hidden && $("log") && isOn("log-follow")) loadLog(true); }, 2000);
