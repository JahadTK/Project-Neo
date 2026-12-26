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
let pageVersion = null;  // the version this page came from: the server's when the page was opened

window.openTab = (name) => { if (name === "advanced") loadAdvanced(); if (name === "hardware") loadHardware(); };
window.onStats = (d) => {
  if (!pageVersion && d.server) pageVersion = d.server.version;
  // back: a new process that serves, or one started with no model (load_at_start = off), which never becomes ready by itself
  if (restartWatch && (d.ready || d.empty) && !d.restarting && d.up < (Date.now() / 1000 - restartWatch)) {
    restartWatch = null;
    const on = d.library.filter((m) => ["ready", "loading"].includes(m.state));
    $("banner").innerHTML = `<div class="banner">The server is back${on.length ? `: ${on.map((m) => `${esc(m.short)} ${esc(m.quant)} ${m.state === "ready" ? "is loaded" : "is loading"}`).join(", ")}` : ", with no model loaded"}.</div>`;
    setTimeout(() => { $("banner").innerHTML = ""; }, 8000);
    if (tab === "advanced") loadAdvanced();
  } else if (d.restarting) {
    $("banner").innerHTML = `<div class="banner">Restarting${d.restarting.when === "after" ? " once the answers in progress are finished" : ""}… The page reconnects by itself.</div>`;
  }
};

// ======================================================================= Advanced
const OPTS = {
  ngram: [["auto", "automatic"], ["ram", "in memory"], ["drive", "from the drive"]],
  ngram_table: [["full", "full (41 GB)"], ["small", "small (22 GB)"]],
  reasoning: [["off", "off"], ["low", "low"], ["high", "high"], ["xhigh", "extra high"]],
  loop_guard: [["off", "off"], ["report", "report only"], ["nudge", "nudge"], ["end_reasoning", "end the reasoning"], ["stop", "stop the answer"]],
  image_encoder: [["card", "the card"], ["processor", "the processor"]],
  load_on_request: [["off", "off"], ["last", "on the cards it had last"], ["first", "on the first free cards"]],
  after_unload: [["wait", "requests wait for Load"], ["load", "a request loads it again"]],
  balance: [["writing", "writing first"], ["balanced", "balanced"], ["reading", "reading first"]],
  prompt_order: [["shortest", "shortest first"], ["turns", "take turns"], ["order", "in order"]],
  batch: [["auto", "automatic"], ["2048", "2,048 tokens"], ["1024", "1,024 tokens"], ["512", "512 tokens"]],
};

const SWITCHES = new Set(["images", "service", "load_at_start", "draft_mtp", "draft_lookup", "ngram_warm", "image_fetch"]);
const NUMBERS = new Set(["port", "loop_escalate", "stop_grace", "image_max_mb", "image_cache_mb", "image_max_tokens", "responses_mb", "idle_unload"]);
const SPANS = new Set(["conversations_days", "conversations_unused"]), SPAN = ["weeks", "days", "hours", "minutes"];  // a time: a number and its unit
const spanOf = (v) => { const [n, u] = String(v || 0).split(" "); return [n, SPAN.find((x) => u && x[0] === u[0]) || "days"]; };
const spanText = (n, u) => !+n ? "0" : u === "days" ? String(+n) : `${+n} ${+n === 1 ? u.slice(0, -1) : u}`;  // as conf.check stores it
// what the time means in words: 0 is "never" for the one and "all" for the other
const SPAN_SAYS = {
  conversations_days: (n, u) => +n ? `without asking, once unused for ${spanWords(n, u)}` : "off: none is deleted by itself",
  conversations_unused: (n, u) => +n ? `takes those unused for ${spanWords(n, u)}` : "takes all that are not in use",
};
const spanWords = (n, u) => `${+n} ${+n === 1 ? u.slice(0, -1) : u}`;
const WIDE = new Set(["conversations_folder", "projector_file", "extra_args"]);
const LABEL = {load_at_start: "Load at the start what was loaded", idle_unload: "Unload when idle after", load_on_request: "Load for a request", after_unload: "After unloading by hand", ngram: "N-gram table", ngram_table: "N-gram table size (IQ3, IQ2)", images: "Images", reasoning: "Default reasoning",
               balance: "When one reads and others write", prompt_order: "When several prompts wait",
               conversations_ram: "Parked in memory", conversations_disk: "Parked on the drive", conversations_folder: "Folder on the drive", conversations_days: "Delete automatically after", conversations_unused: "Delete button: only if unused for",
               responses_mb: "Kept for apps to continue",
               host: "Open to the network", port: "Port", api_key: "API key", service: "Start with the computer",
               draft_mtp: "MTP drafting", draft_lookup: "N-gram drafting", loop_guard: "Loop guard", loop_escalate: "End a loop after",
               batch: "Prompt tokens per step", stop_grace: "Time to finish at a stop", ngram_warm: "Load the n-gram table at start",
               image_fetch: "Fetch images from addresses", image_max_mb: "Largest image file", image_cache_mb: "Memory for recent images",
               image_max_tokens: "Most tokens per image", image_threads: "Threads for images", image_encoder: "Pictures are encoded on",
               projector_file: "Where the image projector is", extra_args: "Extra server options"};
const UNIT = {idle_unload: "min", loop_escalate: "tokens", stop_grace: "s", image_max_mb: "MB", image_cache_mb: "MB", image_max_tokens: "tokens", responses_mb: "MB", conversations_ram: "GB", conversations_disk: "GB"};
const TIP = {
  load_at_start: "On: the models that were loaded last are loaded on the same cards when the server starts. Off: it starts with none, and the cards stay free until you load one.",
  idle_unload: "A model that gets no request for so many minutes is unloaded, so that its cards are free. 0: never. The other models are not touched.",
  conversations_days: "Conversations that nobody went on with for so long are deleted without asking, in memory and on the drive. 0: never. One in use is never deleted. Your apps keep their own chats; one that goes on later is read again from its start.",
  conversations_unused: "Which conversations the button below takes, and Delete unused in the list on the Monitor: those that nobody went on with for so long. 0: every one that no request is using. Nothing is deleted until you click.",
  load_on_request: "When a request names a model that is not loaded, the model is loaded and the request waits, usually 10 to 60 seconds. Only on cards that nothing else uses: a request never takes a card from another model. Off: such requests get an error.",
  after_unload: "Only with Load for a request. After you unload a model by hand, requests for it wait for you to load it again (the default), or load it themselves.",
  ngram: "Where the n-gram table is read from. In memory is fastest; from the drive saves the memory. Answers are the same.",
  ngram_table: "For the IQ3_XXS and IQ2_S models, which share one table. Q4_K_XL always uses its own (11.5 GB). Full is the table as released. Small is the same table rounded to 8 bits: about half the memory and half the drive space, for computers that cannot hold the full one. Answers can differ a little. If the other file is not here yet, run ./neo config ngram_table small (or full) in a terminal once: it downloads it, after asking; conversations stored on the drive are read again.",
  images: "Lets requests include PNG, JPEG and WebP pictures. The first time, the 0.9 GB image projector is downloaded.",
  reasoning: "How much the model reasons before answering, when a request doesn't say.",
  balance: "With several at once: how much of the card's time the writing conversations keep while another one's prompt is read.",
  prompt_order: "With several at once. Take turns: a part of each in turn, so every prompt moves on and all finish late. Shortest first: the prompt with the least left goes next, so a short question waits a few seconds and a long one waits for it. In order: one after the other, so a later prompt waits for all the earlier ones. Answers being written go on in every case, and no answer changes.",
  conversations_ram: "Memory for conversations set aside between turns, in GB, shared by the loaded models. Automatic (auto) uses half of what is free; 0 turns it off.",
  conversations_disk: "Drive space for all models together, in GB, for conversations that no longer fit in memory. These also survive a restart. 0 is off.",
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
  stop_grace: "How long a running answer may finish when the server stops or restarts.",
  ngram_warm: "Reads the n-gram table into memory in the background right after the start, so the first answers draft at full speed.",
  image_fetch: "Lets requests give images as web addresses, which the server then downloads. Off accepts only images sent with the request.",
  image_max_mb: "Image files larger than this are refused.",
  image_cache_mb: "Keeps recently read images, so the same picture in a new conversation is not read again.",
  image_max_tokens: "Larger images are scaled down to this many tokens. Fewer reads faster; more keeps more detail.",
  image_threads: "How many processor threads work on images. Automatic uses one per core.",
  image_encoder: "Where pictures are encoded. On the card a photo takes about 0.6 seconds, in memory the card has anyway; its other conversations wait that long. On the processor it takes 5 to 7 seconds with AVX2 and minutes without, and other conversations go on.",
  projector_file: "Where the image projector is, if it is not next to the model.",
  extra_args: "Options passed as they are to the server (see server/neo_server.py --help). For testing; most people leave it empty.",
  api_key: "A password that apps and this page must give. Changing it takes effect at once.",
};
const GROUPS = [["Loading and engine", ["load_at_start", "idle_unload", "load_on_request", "after_unload", "ngram", "ngram_table", "images", "reasoning"]],
                ["Conversations", ["balance", "prompt_order", "conversations_ram", "conversations_disk", "conversations_folder", "responses_mb", "conversations_days", "conversations_unused"]],
                ["Names for apps", []],
                ["Access", ["host", "port", "api_key", "service"]]];
const MORE = [["Drafting and loops", ["draft_mtp", "draft_lookup", "loop_guard", "loop_escalate"]],
              ["Prompts and the server", ["batch", "stop_grace", "ngram_warm"]],
              ["Images", ["image_encoder", "image_fetch", "image_max_mb", "image_cache_mb", "image_max_tokens", "image_threads"]],
              ["Files", ["projector_file", "extra_args"]]];

async function loadAdvanced() {
  const v = $("view-advanced");
  try { settings = await api("/neo/settings"); } catch (e) { if (e.message !== "key") v.innerHTML = `<div class="box">${esc(e.message)}</div>`; return; }
  if (settings.error) { v.innerHTML = `<div class="box">${esc(settings.error)}</div>`; return; }
  original = {...settings.values}; edits = {};
  pageVersion = pageVersion || settings.version;
  v.innerHTML = `<div class="grid g3" style="grid-template-columns:repeat(auto-fit,minmax(330px,1fr))">${GROUPS.map(([title, keys]) =>
      `${title === "Names for apps" ? `<div class="stack">` : ""}<div class="box"${title === "Conversations" ? ' id="box-conv"' : ""}><h3>${esc(title)}</h3>${keys.map((k) => (k === "conversations_days" ? DELETE_HEAD : "") + row(k)).join("")}${title === "Conversations" ? FORGET_ROW : title === "Names for apps" ? nameRows() : ""}</div>${title === "Access" ? "</div>" : ""}`).join("")}</div>
    <details class="box more" id="more"${localStorage.getItem("neo.more") === "1" ? " open" : ""}><summary><h3 style="display:inline-flex;margin:0">More engine options</h3>
      <span class="muted small"> drafting, loops, prompt reading, images, files</span></summary>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(330px,1fr));margin:10px 0 0">${MORE.map(([title, keys]) =>
        `<div class="box inner"><h3>${esc(title)}</h3>${keys.map(row).join("")}</div>`).join("")}</div></details>
    ${settings.managed ? "" : `<div class="banner">This server was not started by ./neo, so the page can save settings but not restart it.</div>`}
    <div class="box" style="margin-top:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h3 style="margin:0">Updates ${info("Asks GitHub for the latest release when you click, and only then. Project Neo never looks for updates by itself. A new version is tested on your card before it replaces this one, and you can go back.")}</h3>
        <span style="display:flex;gap:8px"><button class="btn" id="update-back" hidden></button><button class="btn" id="update-check">Check for updates</button></span></div>
      <div id="update-result" class="muted small" style="margin-top:6px">Installed: version ${esc(settings.version || "?")}.</div></div>
    <div class="box" style="margin-top:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h3 style="margin:0">Server log ${info("What the server writes to .neo/server.log, the same as ./neo logs. Prompts and answers are not in it.")}</h3>
        <span style="display:flex;gap:10px;align-items:center"><input type="text" id="log-filter" placeholder="filter" style="width:130px;min-width:0">
        <select id="log-n"><option value="100">100 lines</option><option value="300" selected>300 lines</option><option value="1000">1,000 lines</option></select>
        <label class="muted small" style="display:flex;gap:6px;align-items:center">${sw("log-follow", true, "Follow")} follow</label></span></div>
      <pre class="log" id="log"></pre></div>
    <div class="applybar box" id="applybar" hidden><span id="apply-what"></span><span><button class="btn" id="discard">Discard</button> <button class="btn primary" id="apply">Apply</button></span></div>`;
  for (const k of Object.keys(LABEL)) if ($(`set-${k}`)) bind(k);
  bindNames();
  afterRow();
  $("set-load_on_request").addEventListener("change", afterRow);
  $("more").addEventListener("toggle", () => localStorage.setItem("neo.more", $("more").open ? "1" : "0"));
  $("discard").addEventListener("click", loadAdvanced);
  $("log-n").addEventListener("change", () => loadLog(true));
  $("log-filter").addEventListener("input", () => loadLog(false));
  loadLog(true);
  $("apply").addEventListener("click", apply);
  $("update-check").addEventListener("click", checkUpdates);
  updateRow();
  $("forget").addEventListener("click", askForget);
}

// "Delete now": asks on the box itself, as "Unload the model" does on its card; says how many and how much first
const DELETE_HEAD = `<h4 class="sub">Deleting conversations</h4>`;
const FORGET_ROW = `<div class="setting"><span class="name">Delete now ${info("Deletes the conversations that nobody went on with for the time above, in memory, on the cards and on the drive. With 0 that is every one that no request is using, and the responses kept for apps to continue, as ./neo forget. To choose single ones: Conversations on the Monitor.")}</span><button class="btn" id="forget" type="button">Delete unused…</button></div>
  <div id="forget-done" class="muted small" hidden></div>`;
async function askForget() {
  const box = $("box-conv"), gb = (x) => `${(x / 1e9).toFixed(1)} GB`;
  let r;
  $("forget").disabled = true;
  try { r = await api("/neo/forget", {dry: true, unused: true}); } catch (e) { if (e.message !== "key") flash(e.message, true); return; } finally { $("forget").disabled = false; }
  const parts = [r.stored ? `${r.stored} on the drive (${gb(r.stored_bytes)})` : "", r.memory ? `${r.memory} in memory and on the cards` : "", r.responses ? `${r.responses} responses kept for apps` : ""].filter(Boolean);
  const say = (t) => { $("forget-done").hidden = false; $("forget-done").textContent = t; };
  if (!parts.length) return say((r.unused_s ? `No conversation has been unused for ${r.unused}` : "There are no conversations to delete") + (r.running ? `; ${r.running} in use stay.` : "."));
  box.classList.add("asking");
  box.insertAdjacentHTML("beforeend", `<div class="card-ask" role="alertdialog" aria-labelledby="forget-q" aria-describedby="forget-d">
    <div class="card-ask-q"><h3 id="forget-q">Delete the conversations${r.unused_s ? ` unused for ${esc(r.unused)}` : ""}?</h3><p class="muted" id="forget-d">${parts.join(", ")}.${r.running ? ` ${r.running} that a request is using stay${r.running === 1 ? "s" : ""}.` : ""}
      Your apps keep their own chats; one that goes on is read again from its start. This cannot be undone.</p></div>
    <div class="card-ask-btns"><button class="btn danger" id="forget-yes">Delete</button><button class="btn" id="forget-no">Cancel</button></div></div>`);
  const close = () => { box.classList.remove("asking"); const a = box.querySelector(".card-ask"); if (a) a.remove(); $("forget").focus(); };
  $("forget-no").addEventListener("click", close);
  $("forget-yes").addEventListener("click", async () => {
    $("forget-yes").disabled = $("forget-no").disabled = true;
    try { r = await api("/neo/forget", {dry: false, unused: true}); close(); say(`Deleted: ${r.stored} on the drive (${gb(r.stored_bytes)}), ${r.memory} in memory.`); }
    catch (e) { close(); if (e.message !== "key") flash(e.message, true); }
  });
  $("forget-no").focus();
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
         ${d.cannot ? `It cannot be installed from here: ${esc(d.cannot)}<br>In a terminal, in the Project Neo folder: <code>${esc(d.command)}</code>`
           : `<div style="margin-top:8px"><button class="btn primary" id="update-now">Update to ${esc(d.latest)}</button></div>`}</div>`
    : d.newer === false ? `<div style="margin:6px 0">Version ${esc(d.installed)} is installed, and it is the newest (the latest release is ${esc(d.latest)}).</div>`
    : `<div style="margin:6px 0">Installed: ${esc(d.installed)}. Latest release: ${esc(d.latest)}.</div>`;
  out.innerHTML = head + `<div>${esc(d.name)}${when}${d.url ? ` · <a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">on GitHub</a>` : ""}</div>
    <pre class="log" id="update-notes" style="max-height:260px"></pre>`;
  $("update-notes").textContent = d.notes || "(no release notes)";
  if ($("update-now")) $("update-now").addEventListener("click", () => askUpdate(d.latest, false));
}

// "Update now" and "Go back": asked first, then ./neo update runs on the server's computer and this page follows it, also while the server is off
function askUpdate(version, back) {
  window.openPop("dialog");
  $("pop-title").textContent = back ? `Go back to version ${version}?` : `Update to version ${version}?`;
  $("pop-panel").className = "panel narrow";
  $("pop-body").innerHTML = `<p>${back ? "The version from before the last update is put back and started. Models and settings stay as they are."
      : "The new version is downloaded while the server goes on. Then the server stops for a few minutes, and the new version is tested on your card. It replaces this one only if the test goes well; otherwise this one starts again. Models and settings stay as they are."}</p>
    <p class="muted">Answers in progress are finished first (for up to ten minutes). ${+original.conversations_disk > 0 ? "Conversations are kept on the drive." : "Conversations are read again afterwards, because \"Parked on the drive\" is off."}
      ${original.load_at_start === "off" ? "The model is not loaded afterwards, because \"Load the model at start\" is off." : ""}</p>
    <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:12px"><button class="btn" id="up-no">Cancel</button><button class="btn primary" id="up-yes">${back ? "Go back" : "Update"}</button></div>`;
  $("up-no").addEventListener("click", closePop);
  $("up-yes").addEventListener("click", async () => {
    $("up-yes").disabled = true;
    try { await api("/neo/update", {back}); } catch (e) { closePop(); if (e.message !== "key") flash(e.message, true); return; }
    closePop();
    followUpdate(Date.now());
  });
  $("up-no").focus();
}
let following = false;
async function followUpdate(since) {
  if (following) return;
  following = true;
  const show = (html) => { const el = $("update-result"); if (el) el.innerHTML = html; };
  let u = null;
  for (;;) {
    let off = false;
    try { u = await api("/neo/update"); } catch (e) { off = true; if (e.message === "key") break; }
    if (u && !off && !u.running && (u.finished || 0) * 1000 > since - 5000) break;
    const keys = u ? Object.keys(u.steps).filter((k) => u.back ? ["waiting", "starting"].includes(k) : true) : [], at = u ? keys.indexOf(u.step) : -1;
    show(`<div class="banner" style="margin:8px 0">${u && u.to ? `${u.back ? "Going back" : "Updating"} to version ${esc(u.to)}` : "Updating"}. You can leave this page open or come back later.
      <ol style="margin:8px 0 0;padding-left:20px">${keys.map((k, i) => `<li${i === at ? ' style="color:var(--ink);font-weight:600"' : ' class="muted"'}>${esc(u.steps[k])}${i < at ? " ✓" : i === at ? "…" : ""}</li>`).join("")}</ol>
      ${off ? `<div class="muted small" style="margin-top:6px">The server is off for a moment.</div>` : ""}</div>`);
    if (u && !off && !u.running && Date.now() - since > 60000) break;  // it never began
    await new Promise((r) => setTimeout(r, 2000));
  }
  following = false;
  if (u) updateEnded(u);
}
function updateEnded(u) {
  const el = $("update-result");
  if (!el || !u.finished) return;
  const old = u.ok && u.to && u.to !== pageVersion;  // after the reload the page is the new one, and there is nothing left to reload
  el.innerHTML = `<div class="banner" style="margin:8px 0">${u.ok ? "" : `<span class="bad">${u.back ? "Going back" : "The update"} did not work.</span> `}<span id="update-says" style="white-space:pre-wrap"></span>
    ${old ? ` <button class="btn" id="update-reload">Reload the page</button>` : ""}</div>`;
  $("update-says").textContent = u.message || "";
  if ($("update-reload")) $("update-reload").addEventListener("click", () => location.reload());
}
// on opening the tab: an update that runs, or ended a short while ago, and the way back
async function updateRow() {
  let u;
  try { u = await api("/neo/update"); } catch (e) { return; }
  if (u.running) return followUpdate(Date.now());
  if (u.finished && Date.now() / 1000 - u.finished < 900) updateEnded(u);
  if (u.previous && $("update-back")) { $("update-back").hidden = false; $("update-back").textContent = `Go back to ${u.previous}`; $("update-back").onclick = () => askUpdate(u.previous, true); }
}

function row(k) {
  const v = settings.values[k], live = settings.live.includes(k);
  let ctl;
  if (OPTS[k]) ctl = `<select id="set-${k}">${OPTS[k].map(([val, t]) => `<option value="${val}"${val === String(v) ? " selected" : ""}>${esc(t)}</option>`).join("")}</select>`;
  else if (SWITCHES.has(k)) ctl = sw(`set-${k}`, v === "on", LABEL[k]);
  else if (k === "host") ctl = sw(`set-${k}`, !["127.0.0.1", "localhost", "::1"].includes(v), LABEL[k]);
  else if (SPANS.has(k)) {
    const [n, u] = spanOf(v);
    ctl = `<span style="display:flex;gap:6px"><input type="number" min="0" step="1" id="set-${k}" value="${esc(n)}" style="width:64px;min-width:0" aria-label="${esc(LABEL[k])}"><select id="set-${k}-unit" aria-label="Unit">${SPAN.map((x) => `<option${x === u ? " selected" : ""}>${x}</option>`).join("")}</select></span>`;
  } else if (k === "api_key") ctl = `<span><span class="muted" id="key-state">${v ? "set" : "none"}</span> <button class="btn" id="set-api_key" type="button">${v ? "Change" : "Set"}</button></span>`;
  else ctl = `<span><input type="${NUMBERS.has(k) ? "number" : "text"}" id="set-${k}" value="${esc(v)}" ${k === "conversations_folder" ? 'placeholder=".neo/conversations"' : ""}${k === "extra_args" ? 'placeholder="none"' : ""} style="width:${WIDE.has(k) ? 220 : 110}px;min-width:0">${UNIT[k] ? ` <span class="muted small">${UNIT[k]}</span>` : ""}</span>`;
  return `<div class="setting" id="row-${k}"><span class="name">${esc(LABEL[k])} ${info(TIP[k])} <span class="tag${live ? " live" : ""}" hidden>${live ? "applies now" : "restart"}</span>${
    SPAN_SAYS[k] ? `<span class="says muted small" id="says-${k}">${esc(SPAN_SAYS[k](...spanOf(v)))}</span>` : ""}</span>${ctl}</div>`;
}

// balance and prompt order say who waits when a card serves several conversations: with one at a time they do nothing
// after_unload means something only with load on request
function afterRow() {
  const off = value("load_on_request") === "off";
  $("row-after_unload").style.opacity = off ? 0.45 : "";
  $("set-after_unload").disabled = off;
  $("row-after_unload").title = off ? "Only with Load when a request comes on" : "";
}

// the name each model has for apps: they choose the model by it
function nameRows() {
  return `<p class="muted small" style="margin:0 0 6px">Apps choose a model by its name. Each tells them its own context, abilities and reasoning.</p>` + settings.models.map((m) =>
    `<div class="setting names" id="row-${m.key}"><span class="name">${esc(m.short)} ${quant(m)}</span><input type="text" id="name-${m.key}" value="${esc(settings.values[`${m.key}.alias`] || "")}" placeholder="${esc(m.name)}" aria-label="Name of ${esc(m.short)} ${esc(m.quant)} for apps"></div>`).join("");
}
function bindNames() {
  for (const m of settings.models) $(`name-${m.key}`).addEventListener("input", (e) => {
    const k = `${m.key}.alias`, now = e.target.value.trim();
    if (now === (original[k] || "")) delete edits[k]; else edits[k] = now;
    $(`row-${m.key}`).classList.toggle("changed", k in edits);
    applyBar();
  });
}

function value(k) {
  if (SWITCHES.has(k)) return isOn(`set-${k}`) ? "on" : "off";
  if (k === "host") return isOn("set-host") ? "0.0.0.0" : "127.0.0.1";
  if (SPANS.has(k)) return spanText($(`set-${k}`).value.trim(), $(`set-${k}-unit`).value);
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
    if (SPAN_SAYS[k]) $(`says-${k}`).textContent = SPAN_SAYS[k](el.value.trim(), $(`set-${k}-unit`).value);
    applyBar();
  };
  for (const x of SPANS.has(k) ? [el, $(`set-${k}-unit`)] : [el]) {
    x.addEventListener("change", on);
    x.addEventListener("input", on);
  }
}

const needsRestart = () => Object.keys(edits).some((k) => !settings.live.includes(k));
function applyBar() {
  const n = Object.keys(edits).length, restart = needsRestart();
  $("applybar").hidden = !n;
  $("apply-what").innerHTML = `${n} change${n > 1 ? "s" : ""}` + (restart ? ` · <span class="w">the server restarts to use ${n > 1 ? "them" : "it"}</span>` : "");
  $("apply").textContent = restart ? "Apply and restart" : "Apply";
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
