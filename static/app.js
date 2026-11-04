"use strict";
/* ComfyUI Orchestrator — single-file vanilla JS UI */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked" || k === "disabled" || k === "selected") el[k] = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmtT = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
const ago = (t) => { const s = Date.now() / 1000 - t; return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)}m ago` : s < 86400 ? `${Math.floor(s / 3600)}h ago` : `${Math.floor(s / 86400)}d ago`; };

function md(text) {  // tiny, safe markdown: **bold**, *italic*, `code`, lists, paragraphs
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<i>$2</i>");
  const out = []; let list = null;
  const flush = () => { if (list) { out.push(`<${list.t}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.t}>`); list = null; } };
  for (const line of String(text).split("\n")) {
    let m;
    if ((m = line.match(/^\s*[-*•]\s+(.*)/))) { if (!list || list.t !== "ul") { flush(); list = { t: "ul", items: [] }; } list.items.push(m[1]); }
    else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { if (!list || list.t !== "ol") { flush(); list = { t: "ol", items: [] }; } list.items.push(m[1]); }
    else if (!line.trim()) flush();
    else { flush(); const hm = line.match(/^#{1,4}\s+(.*)/); out.push(`<p>${hm ? "<b>" + inline(hm[1]) + "</b>" : inline(line)}</p>`); }
  }
  flush();
  return out.join("");
}

const FAMILY_LABEL = { ltx25: "LTX 2.5", minimax_h3: "MiniMax H3" };
const famLabel = (f) => FAMILY_LABEL[f] || f;
const state = {
  families: ["ltx25"],
  projects: [], pid: null, project: null, status: null, tab: "workflow", pending: [], open: new Set(),
  config: null, models: null, workflows: null, busy: false, livePhase: null, liveMsg: "", progress: {},
  evAbort: null, lastEv: 0, renderLater: false, log: [],
};

function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "show" + (err ? " err" : "");
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.className = ""), err ? 6000 : 3000);
}
/* A reply the page cannot read as JSON used to surface as a bare "Unexpected end of JSON input". Say which request, the HTTP status and what arrived instead. */
async function readJson(r, what) {
  const txt = await r.text();
  try { return JSON.parse(txt); } catch {
    const body = txt.trim();
    const m = `${what || r.url.replace(location.origin, "")}: the server sent ${body ? "a reply that is not JSON" : "an empty reply"} (HTTP ${r.status})${body ? ": " + body.slice(0, 80) : ""}`;
    toast(m, true); throw new Error(m);
  }
}
async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.method = o.method || "POST"; o.headers = { "content-type": "application/json" }; o.body = JSON.stringify(o.json); delete o.json; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || JSON.stringify(j); } catch { /* ignore */ }
    toast(msg, true); throw new Error(msg);
  }
  return readJson(r, `${(opts.method || "GET")} ${path.replace(/^\/api\/projects\/[^/]+/, "")}`);
}
const pfile = (rel, bust) => `/api/projects/${state.pid}/files/${rel}${bust ? "?t=" + bust : ""}`;

/* ------------------------------------------------------------------ top bar / status */
/* Whole-app pause: stop everything, unload the models and free the GPU; Resume carries on where it was. */
function pauseButtons(p) {
  const st = p ? p.state : "running";
  const call = async (path, body) => { await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) }); pollStatus(); };
  if (st === "running") return h("button", { class: "small", title: "Finish the step in progress, then unload Qwen and free ComfyUI so you can use the GPU for something else. Nothing new starts until you press Resume.", onclick: () => call("/api/pause") }, "⏸ Pause");
  return h("span", { class: "row", style: "gap:4px" },
    h("button", { class: "small primary", title: "Load the models again and carry on where it stopped", onclick: () => call("/api/resume") }, "▶ Resume"),
    st === "pausing" && h("button", { class: "small", title: "Don't wait: interrupt the picture being drawn. The running job starts again from the queue when you resume.", onclick: () => call("/api/pause", { now: true }) }, "Stop right now"));
}

async function pollStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    state.status = s;
    const g = s.vram.gpu;
    const loaded = s.vram.ollama_loaded.map((m) => `${m.name} (${m.size_vram_gb}${m.size_gb ? " of " + m.size_gb : ""} GB on the GPU${m.gpu_pct != null && m.gpu_pct < 97 ? " ⚠ " + (100 - m.gpu_pct) + "% on the CPU: slow" : ""})`).join(", ") || "none";
    $("#pills").replaceChildren(...[
      h("span", { class: "pill", title: "Ollama" }, h("i", { class: "dot" + (s.ollama ? " on" : "") }), "Ollama"),
      h("span", { class: "pill", title: "ComfyUI" }, h("i", { class: "dot" + (s.comfy ? " on" : "") }), "ComfyUI"),
      g && h("span", { class: "pill", title: g.name }, "GPU", h("span", { class: "vrambar" }, h("i", { style: `width:${(100 * g.used_mb / g.total_mb).toFixed(0)}%` })), `${(g.used_mb / 1024).toFixed(1)}/${(g.total_mb / 1024).toFixed(0)} GB`),
      h("span", { class: "pill", title: "Models resident in Ollama" }, "LLM: ", loaded),
      s.planner_vision === false && h("span", { class: "pill", style: "color:var(--bad)", title: "The planner model has no vision projector (mmproj) — it cannot see images" }, "⚠ planner can't see images"),
      pauseButtons(s.pause),
    ].filter(Boolean));
    let ph = "idle", cls = "idle", detail = "";
    const act = s.activity;
    if (s.busy && act && act.msg) {                                  // what the app says it is doing right now (server-side), with how long this step has been going
      ph = act.phase === "working" ? (s.vram.phase !== "idle" ? s.vram.phase : "working") : act.phase; cls = ph;
      const secs = act.since ? Math.max(0, Math.round((s.server_now || Date.now() / 1000) - act.since)) : 0;
      detail = (act.job ? act.job + ": " : "") + act.msg.replace(/^(Qwen|ComfyUI): /, "") + (secs >= 5 ? ` · ${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}` : "");
    } else if (s.busy && s.busy.startsWith("pipeline")) { ph = state.livePhase || "working"; cls = ph; detail = state.liveMsg || ""; }
    else if (s.busy && s.busy.startsWith("chat")) { ph = "planner"; cls = "planner"; }
    else if (s.vram.phase !== "idle") { ph = s.vram.phase; cls = s.vram.phase; }
    if (s.pause && s.pause.state !== "running") { ph = s.pause.state === "paused" ? "paused" : "pausing"; cls = "idle"; detail = s.pause.state === "paused" ? "the models are unloaded and the GPU is free: press Resume to carry on" : "finishing: " + ((s.pause.waiting_for || []).join(", ") || "the current step"); }
    const el = $("#phase"); el.textContent = ph + (detail ? " · " + detail : ""); el.className = "phase " + cls;
    state.busy = !!s.busy;
    const mine = s.busy && state.pid && s.busy.endsWith(state.pid);
    state.pipelineRunning = !!(mine && s.busy.startsWith("pipeline"));
    $("#sendBtn").disabled = !!state.sending;                         // while the GPU is busy a message is queued, not blocked
    $("#sendBtn").textContent = s.busy && !state.sending ? "Send (queued)" : "Send";
    $("#sendBtn").title = s.busy && !state.sending ? "The GPU is busy: your message is saved and Qwen reads it as soon as it can run again" : "";
  } catch { /* server restarting */ }
}

/* ------------------------------------------------------------------ projects */
async function loadProjects() {
  state.projects = await api("/api/projects");
  const box = $("#projectList"); box.replaceChildren();
  for (const p of state.projects) {
    box.append(h("div", { class: "proj" + (p.id === state.pid ? " active" : ""), onclick: () => selectProject(p.id) },
      h("div", { class: "t" }, p.title),
      h("div", { class: "s" }, `${p.shots} shots · ${p.assets} assets · ${ago(p.updated)}`),
      h("button", { class: "x", title: "Delete project", onclick: async (e) => { e.stopPropagation(); if (confirm(`Delete "${p.title}" and all its files?`)) { await api(`/api/projects/${p.id}`, { method: "DELETE" }); if (state.pid === p.id) { state.pid = null; state.project = null; renderAll(); } loadProjects(); } } }, "×")));
  }
}
async function newProject() {
  const p = await api("/api/projects", { json: { title: "Untitled project" } });
  await loadProjects(); await selectProject(p.id); $("#input").focus();
}
async function selectProject(pid) {
  state.pid = pid; localStorage.setItem("pid", pid);
  state.pending = []; state.log = []; state.livePhase = null; state.liveMsg = "";
  await refreshProject(); connectEvents(); loadProjects();
}
async function refreshProject() {
  if (!state.pid) return;
  try { state.project = await api(`/api/projects/${state.pid}`); } catch { state.project = null; }
  if (state.lorasFor !== state.pid) { state.lorasFor = state.pid; try { state.loras = await api(`/api/video_loras?pid=${state.pid}`); } catch { state.loras = []; } }
  renderAll();
}

/* ------------------------------------------------------------------ chat */
function renderMessages() {
  const box = $("#messages"); box.replaceChildren();
  const p = state.project;
  $("#chatEmpty").classList.toggle("hidden", !!(p && p.messages.length));
  if (!p) return;
  for (const m of p.messages) {
    if (m.hidden || (m.role === "user" && /^\[app\]/.test(m.content || ""))) continue;          // the app's own instructions to Qwen are never shown as if the user typed them
    if (m.role === "note") { box.append(h("div", { class: "msg system", html: md(m.content) })); continue; }
    if (m.role === "user") {
      const atts = (m.assets || []).map((id) => p.assets.find((a) => a.id === id)).filter(Boolean);
      box.append(h("div", { class: "msg user" + (m.auto ? " auto" : "") + (m.queued ? " queued" : "") }, h("div", { html: md(m.content) }),
        m.queued ? h("div", { class: "autotag" }, "⏳ queued: Qwen reads this as soon as the GPU is free") : null,
        m.auto ? h("div", { class: "autotag" }, "⏱ sent automatically: you did not reply, so the assistant went ahead with its own recommendation") : null,
        atts.length ? h("div", { class: "atts" }, atts.map((a) => a.kind === "image" ? h("img", { src: pfile(a.path), title: a.name }) : h("span", { class: "chip" }, (a.kind === "audio" ? "🎵 " : "🎞 ") + a.name))) : null));
    } else if (m.role === "assistant") {
      const el = h("div", { class: "msg assistant" });
      if (m.thinking) el.append(h("details", { class: "think" }, h("summary", {}, "Thinking"), h("pre", {}, m.thinking)));
      if (m.content) el.append(h("div", { html: md(m.content) }));
      for (const c of m.tool_calls || []) el.append(h("span", { class: "toolchip" }, "⚙ " + (c.function?.name || "tool")));
      if (el.children.length) box.append(el);
    } else if (m.role === "tool") {
      const bad = /^error|PROBLEMS/.test(m.content);
      const last = box.lastElementChild;
      const chip = h("span", { class: "toolchip" + (bad ? " err" : "") }, `${bad ? "⚠" : "✓"} ${m.tool_name}: ${m.content}`);
      // replace the pending "⚙ name" chip from the assistant message with the result
      const pend = last && [...last.querySelectorAll(".toolchip")].find((c) => c.textContent === "⚙ " + m.tool_name);
      if (pend) pend.replaceWith(chip); else box.append(chip);
    }
  }
  box.scrollTop = box.scrollHeight;
}

async function sendMessage() {
  const ta = $("#input"); const text = ta.value.trim();
  if ((!text && !state.pending.length) || state.sending) return;
  if (!state.pid) await newProject();
  if (state.busy) {                                                    // the GPU is busy: not refused, saved for Qwen to read as soon as it can run again
    const assets = state.pending.map((a) => a.id);
    try {
      const r = await api(`/api/projects/${state.pid}/chat`, { json: { text, assets } });
      state.pending = []; renderAttachments(); ta.value = ""; autosize();
      toast(r && r.queued ? "Saved: Qwen will read it as soon as the GPU is free" : "Sent");
    } catch { /* toasted */ }
    await refreshProject(); return;
  }
  const assets = state.pending.map((a) => a.id);
  state.pending = []; renderAttachments(); ta.value = ""; autosize();
  const box = $("#messages"); $("#chatEmpty").classList.add("hidden");
  const p = state.project;
  const atts = assets.map((id) => p.assets.find((a) => a.id === id)).filter(Boolean);
  box.append(h("div", { class: "msg user" }, h("div", { html: md(text) }),
    atts.length ? h("div", { class: "atts" }, atts.map((a) => a.kind === "image" ? h("img", { src: pfile(a.path) }) : h("span", { class: "chip" }, "🎵 " + a.name))) : null));
  const bubble = h("div", { class: "msg assistant" });
  const status = h("div", { class: "msg system" }, "Thinking…");
  const think = h("details", { class: "think hidden" }, h("summary", {}, "Thinking…"), h("pre", {}));
  const body = h("div", { class: "typing" });
  bubble.append(think, body); box.append(status, bubble); box.scrollTop = box.scrollHeight;
  state.busy = true; state.sending = true; $("#sendBtn").disabled = true;
  let acc = "", startReq = false;
  try {
    const r = await fetch(`/api/projects/${state.pid}/chat`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text, assets }) });
    if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail; } catch { /* */ } throw new Error(d); }
    const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        let ev; try { ev = JSON.parse(line.slice(5)); } catch { throw new Error("the chat stream sent a cut-off message (" + line.slice(0, 60) + "…)"); }
        if (ev.type === "phase") status.textContent = ev.msg === "ready" ? "Model ready" : ev.msg;
        else if (ev.type === "thinking") { think.classList.remove("hidden"); $("pre", think).textContent += ev.text; $("pre", think).scrollTop = 1e9; }
        else if (ev.type === "token") { if (!acc) { status.remove(); think.open = false; $("summary", think).textContent = "Thinking"; } acc += ev.text; body.innerHTML = md(acc); }
        else if (ev.type === "tool") {
          const bad = /^error|PROBLEMS/.test(ev.result);
          bubble.insertBefore(h("span", { class: "toolchip" + (bad ? " err" : "") }, `${bad ? "⚠" : "✓"} ${ev.name}${ev.args_summary ? " — " + ev.args_summary : ""}${bad ? " · " + ev.result : ""}`), body);
        } else if (ev.type === "project") refreshProject();
        else if (ev.type === "warning") toast(ev.msg, true);
        else if (ev.type === "critic") bubble.insertBefore(h("span", { class: "toolchip" + (ev.verdict === "fail" ? " err" : "") }, `🧐 storyboard critic: ${ev.verdict === "pass" ? "all checks passed" : ev.issues.length + " problem(s) — the planner is fixing them"}`), body);
        else if (ev.type === "error") { bubble.append(h("div", { class: "toolchip err" }, "⚠ " + ev.msg)); toast(ev.msg, true); }
        else if (ev.type === "pipeline_started") { startReq = true; if (!(state.project && state.project.workflow === "gated")) state.tab = "board"; }
        box.scrollTop = box.scrollHeight;
      }
    }
  } catch (e) { bubble.append(h("div", { class: "toolchip err" }, "⚠ " + e.message)); }
  body.classList.remove("typing"); status.remove(); state.sending = false;
  await refreshProject(); loadProjects(); pollStatus();
  if (startReq) toast("Generation started — ComfyUI now owns the GPU");
}

/* ------------------------------------------------------------------ attachments */
function renderAttachments() {
  $("#attachments").replaceChildren(...state.pending.map((a, i) => h("span", { class: "att" },
    a.kind === "image" ? h("img", { src: pfile(a.path) }) : h("span", {}, a.kind === "audio" ? "🎵" : "🎞"),
    h("span", {}, a.name), h("span", { class: "x", onclick: () => { state.pending.splice(i, 1); renderAttachments(); } }, "×"))));
}
async function uploadFiles(files, role = "reference") {
  if (!state.pid) await newProject();
  for (const f of files) {
    const fd = new FormData(); fd.append("file", f); fd.append("role", role);
    try {
      toast(`Uploading ${f.name}…`);
      const a = await api(`/api/projects/${state.pid}/assets`, { method: "POST", body: fd });
      state.pending.push(a);
      if (a.kind === "audio" && a.transcribing) toast("Audio uploaded — transcribing in the background");
    } catch { /* toasted */ }
  }
  await refreshProject(); renderAttachments();
}
function autosize() { const t = $("#input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 200) + "px"; }

/* ------------------------------------------------------------------ pipeline events (SSE) */
async function connectEvents() {
  if (state.evAbort) state.evAbort.abort();
  const ac = new AbortController(); state.evAbort = ac; state.lastEv = 0;
  const pid = state.pid;
  for (let attempt = 0; !ac.signal.aborted && pid === state.pid; attempt++) {
    try {
      const r = await fetch(`/api/projects/${pid}/events?since=${state.lastEv}`, { signal: ac.signal });
      const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
      for (;;) {
        const { done, value } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
          if (line.startsWith("data:")) onEvent(JSON.parse(line.slice(5)));
        }
      }
    } catch { /* reconnect */ }
    await new Promise((res) => setTimeout(res, 1500));
  }
}
let refreshTimer = null;
function onEvent(ev) {
  if (ev.id) state.lastEv = Math.max(state.lastEv, ev.id);
  switch (ev.type) {
    case "progress": {
      state.progress[ev.shot + ":" + ev.stage] = ev.max ? ev.value / ev.max : 0;
      const b = document.querySelector(`[data-bar="${ev.shot}:${ev.stage}"] i`);
      if (b) b.style.width = (100 * state.progress[ev.shot + ":" + ev.stage]).toFixed(0) + "%";
      return;
    }
    case "ping": return;
    case "log": state.log.push({ t: Date.now() / 1000, level: ev.level, msg: ev.msg }); if (state.tab === "activity") appendLog(ev); return;
    case "phase": state.livePhase = ev.phase; state.liveMsg = ev.msg; pollStatus(); break;
    case "idle": state.livePhase = null; state.liveMsg = ""; pollStatus(); break;
    case "error": toast(ev.msg, true); break;
  }
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(async () => {
    const focused = document.activeElement && document.activeElement.closest("#tabBody textarea, #tabBody input, #tabBody select");
    if (focused) { state.renderLater = true; return; }
    await refreshProject();
  }, 350);
}

/* ------------------------------------------------------------------ tabs */
function renderTab() {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === state.tab));
  const body = $("#tabBody"); const keep = body.scrollTop;
  if (state.focus && state.project && (state.project.shots || []).some((s) => s.id === state.focus)) { body.replaceChildren(); renderFocus(body); body.scrollTop = keep; return; }   // one scene fills the pane (focus.js)
  state.focus = null;
  if (state.tab !== "workflow") body.replaceChildren();                 // the workflow tab builds itself off-screen and swaps in (no blank flash while it loads)
  ({ workflow: renderWorkflow, board: renderBoard, script: renderScript, assets: renderAssets, activity: renderActivity, models: renderModels, workflows: renderWorkflows, settings: renderSettings }[state.tab])(body);
  body.scrollTop = keep;
}
function renderAll() { renderMessages(); renderAttachments(); renderAutoAnswer(); renderTab(); }

/* ---- auto-answer: the assistant asked something and nobody replied */
function renderAutoAnswer() {
  const box = $("#autoAnswer"); clearInterval(state.aaTimer);
  const pq = state.project && state.project.pending_question;
  const pg = state.project && state.project.pending_gate;
  if (!pq && pg) {                                        // the workflow itself is waiting on a decision (a gate, a pick), not a chat question
    const skewG = (state.project.server_now || Date.now() / 1000) - Date.now() / 1000;
    const whenG = h("b", {}, "");
    const tickG = () => { const left = Math.max(0, Math.round(pg.deadline - (Date.now() / 1000 + skewG))); whenG.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`; };
    box.replaceChildren(h("div", { class: "grow" }, "⏱ Waiting for your decision. In ", whenG, ` I'll ${pg.summary}.`),
      h("button", { class: "small", onclick: async () => { await api(`/api/projects/${state.pid}/decision/hold`, { method: "POST" }); refreshProject(); } }, "Wait, I'll decide"),
      h("button", { class: "small primary", onclick: async () => { await api(`/api/projects/${state.pid}/decision/go_now`, { method: "POST" }); } }, "Go ahead now"));
    box.classList.remove("hidden"); tickG(); state.aaTimer = setInterval(tickG, 1000);
    return;
  }
  if (!pq) { box.classList.add("hidden"); return; }
  const skew = (state.project.server_now || Date.now() / 1000) - Date.now() / 1000;     // server clock minus ours, so the countdown is right even if the clocks differ
  const when = h("b", {}, "");
  const tick = () => { const left = Math.max(0, Math.round(pq.deadline - (Date.now() / 1000 + skew))); when.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`; };
  box.replaceChildren(h("div", { class: "grow" }, "⏱ Waiting for your answer. In ", when, ` I'll go ahead with: “${pq.reply}”`),
    h("button", { class: "small", onclick: async () => { await api(`/api/projects/${state.pid}/chat/hold`, { method: "POST" }); refreshProject(); } }, "Wait, I'll answer"),
    h("button", { class: "small primary", onclick: async () => { await api(`/api/projects/${state.pid}/chat/go_now`, { method: "POST" }); } }, "Go ahead now"));
  box.classList.remove("hidden"); tick(); state.aaTimer = setInterval(tick, 1000);
}
let aaTyped = 0;
function aaTyping() {                                    // composing an answer: ask the server not to fire for a while
  const pq = state.project && state.project.pending_question;
  if (!pq || Date.now() - aaTyped < 10000 || !$("#input").value.trim()) return;
  aaTyped = Date.now();
  fetch(`/api/projects/${state.pid}/chat/typing`, { method: "POST" }).then(() => refreshProject()).catch(() => {});
}

/* ---- "use my own image": the picture becomes THE image of that reference / keyframe */
async function uploadOwnImage(path, file, extra = {}) {
  const send = (confirmed) => { const fd = new FormData(); fd.append("file", file); fd.append("confirm", confirmed ? "true" : "false"); for (const [k, v] of Object.entries(extra)) fd.append(k, v); return fetch(`/api/projects/${state.pid}${path}`, { method: "POST", body: fd }); };
  let r = await send(false);
  if (r.status === 409) {
    let d = null; try { d = (await r.json()).detail; } catch { /* */ }
    if (d && d.requires_confirmation) {
      const pl = d.plan, ids = [...new Set(pl.stale.map((x) => x.shot).filter(Boolean))];
      if (!confirm(`Using your picture means redoing ${ids.length} shot(s) that were made from the old one: ${ids.join(", ")}\n${pl.images} image(s), ${pl.clips} clip(s), about ${Math.max(1, Math.round((pl.eta_s || 0) / 60))} min.\nThe older versions are kept.\n\nGo ahead?`)) return null;
      r = await send(true);
    } else { toast((typeof d === "string" ? d : JSON.stringify(d)) || r.statusText, true); return null; }
  }
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* */ } toast(m, true); return null; }
  return readJson(r, "your picture");
}
function ownImageButton(label, path, extra = {}, title = "") {
  return h("button", { class: "small", title: title || "Pick a picture from your computer: it becomes the final image for this slot (not checked or changed by the app). Older versions stay in the history.", onclick: () => {
    const i = document.createElement("input"); i.type = "file"; i.accept = "image/*";
    i.onchange = async () => { if (!i.files[0]) return; toast("Uploading…"); const r = await uploadOwnImage(path, i.files[0], extra); if (r) { toast("Your picture is now used" + ((r.stale || []).length ? ": the shots built on the old one are queued for redoing in the step they belong to" : "")); await refreshProject(); renderTab(); } };
    i.click(); } }, label);
}

/* ---- storyboard */
function statusChip(st, label) {
  const s = st.status; const txt = { pending: "queued", running: "rendering", generated: "to review", reviewing: "reviewing", retry: "revising", done: "done", failed: "failed" }[s] || s;
  return h("span", { class: "st " + s, title: label }, `${label}: ${txt}`, st.unresolved && s === "done" ? " ⚑" : "");
}
/* An Ingredients shot has no keyframe: its first picture is the REFERENCE SHEET (everything the shot lists, laid out on one canvas), which is what the clip is made from. */
state.sheets = state.sheets || {};
const KEYLESS = ["ingredients", "h3_refs"];            // no keyframe: made straight from the reference pictures
function sheetSlot(shot, p) {
  const slot = h("div", { class: "slot" }, h("span", { class: "lbl" }, "Reference sheet"));
  const key = JSON.stringify([shot.id, shot.continuity, shot.entities, (p.entities || []).filter((e) => (shot.entities || []).includes(e.id)).map((e) => [e.id, e.user_asset, (e.stages.keyframe.attempts || []).length, e.stages.keyframe.selected]), p.aspect || ""]);
  const show = (d) => {
    slot.replaceChildren(h("span", { class: "lbl" }, shot.continuity === "h3_refs" ? "References (MiniMax H3)" : "Reference sheet"));
    if (d.kind === "pictures") {                                          // MiniMax H3: separate numbered pictures, tagged <Picture N> in the prompt
      if (!d.panels.length) { slot.append(h("div", { class: "muted" }, "no pictures yet" + (d.missing.length ? ": pick one for " + d.missing.join(", ") : ""))); return; }
      slot.append(h("div", { style: "display:flex;flex-wrap:wrap;gap:6px" }, d.panels.map((x) => h("a", { href: pfile(x.file), target: "_blank", title: `<Picture ${x.n}> ${x.name} (${x.type})`, style: "text-align:center;font-size:11px;text-decoration:none" },
        h("img", { src: pfile(x.file), style: "height:84px;border-radius:5px;display:block" }), `<Picture ${x.n}> ${x.name}`))),
        d.missing.length ? h("div", { class: "muted", style: "color:var(--bad)" }, "⚠ no picture for: " + d.missing.join(", ")) : null, h("div", { class: "muted", style: "font-size:12px" }, "Hover a picture for its tag; the prompt that will be sent is in this box's tooltip.", ));
      slot.title = d.prompt; return;
    }
    if (!d.file) { slot.append(h("div", { class: "muted" }, "no pictures yet" + (d.missing.length ? ": pick one for " + d.missing.join(", ") : ""))); return; }
    slot.append(h("a", { href: pfile(d.file, d.t), target: "_blank" }, h("img", { src: pfile(d.file, d.t), title: d.prompt })),
      h("div", { class: "muted", style: "font-size:12px" }, d.panels.map((x) => ({ character: "👤", location: "📍", prop: "📦" })[x.type] + " " + x.name).join(" · ")),
      d.missing.length ? h("div", { class: "muted", style: "color:var(--bad)" }, "⚠ no picture for: " + d.missing.join(", ")) : null);
  };
  const c = state.sheets[shot.id];
  if (c && c.key === key) { show(c.data); return slot; }
  slot.append("building the sheet…");
  api(`/api/projects/${state.pid}/shots/${shot.id}/sheet`, { method: "POST" }).then((d) => { state.sheets[shot.id] = { key, data: d }; show(d); }).catch(() => { slot.append(" (could not build it)"); });
  return slot;
}
function mediaSlot(shot, stage, p, label) {
  if (stage === "keyframe" && KEYLESS.includes(shot.continuity) && shot.kind === "video" && !shot.entity_type) return sheetSlot(shot, p);
  const st = shot.stages[stage];
  const slot = h("div", { class: "slot" }, h("span", { class: "lbl" }, label || (stage === "keyframe" ? "Keyframe" : "Clip")));
  const atts = st.attempts; const sel = st.selected ?? atts.length - 1; const a = atts[sel];
  const running = st.status === "running";
  if (stage === "video" && shot.kind === "image") { slot.append("still only"); return slot; }
  if (a && a.file && !running) {
    if (stage === "keyframe") slot.append(h("a", { href: pfile(a.file), target: "_blank" }, h("img", { src: pfile(a.thumb || a.file), loading: "lazy" })));
    else slot.append(h("video", { src: pfile(a.file), poster: a.thumb ? pfile(a.thumb) : undefined, controls: true, preload: "none", loop: true }),
      a.segments && a.segments.length > 1 ? h("div", { class: "muted", title: a.segments.map((x) => `${x.n}: ${x.seconds}s`).join(" · ") }, `${a.guide ? "🧭 guided" : "⛓"} ${a.segments.length} segments · ${a.seconds ? a.seconds + "s" : ""}`) : null,
      a.choreo ? h("div", { class: "muted", title: a.choreo.summary || "" }, "🎬 plan: " + (a.choreo.summary || "") + " · ", h("a", { href: pfile(a.choreo.control), target: "_blank" }, "animatic")) : null,
      a.guide ? h("div", { class: "muted" }, "motion guide: ", h("a", { href: pfile(a.guide.file), target: "_blank" }, `fast clip at ${a.guide.speed}x`)) : null,
      a.end_image ? h("div", { class: "muted" }, "↦ ends on ", h("a", { href: pfile(a.end_image), target: "_blank" }, h("img", { src: pfile(a.end_image), style: "height:34px;vertical-align:middle;border-radius:3px" }))) : null,
      a.notes && a.notes.length ? h("div", { class: "muted" }, "⚠ " + a.notes.join("; ")) : null);
  } else if (a && a.file && running) {
    slot.append(h("img", { src: pfile(a.thumb || a.file), style: "opacity:.35" }));
  } else slot.append(running ? "rendering…" : st.status === "failed" ? "failed" : stage === "video" && shot.stages.keyframe.status !== "done" ? "waiting for keyframe" : "not rendered");
  if (running) slot.append(h("div", { class: "bar", "data-bar": `${shot.id}:${stage}` }, h("i", { style: `width:${(100 * (state.progress[shot.id + ":" + stage] || 0)).toFixed(0)}%` })));
  [...slot.childNodes].forEach((n) => { if (n.nodeType === 3 && n.textContent === "null") n.remove(); });   // append(null) writes the text "null"
  return slot;
}
function attemptsView(shot, stage) {
  const st = shot.stages[stage]; if (!st.attempts.length) return null;
  const sel = st.selected ?? st.attempts.length - 1;
  return h("div", { class: "field" }, h("label", {}, `${stage === "keyframe" ? "Keyframe" : "Clip"} attempts`),
    h("div", { class: "attempts" }, st.attempts.map((a, i) => h("div", { class: "attempt" + (i === sel ? " sel" : ""), title: (a.review?.issues || [a.error]).filter(Boolean).join("\n"),
      onclick: async () => { if (a.file) { await api(`/api/projects/${state.pid}/shots/${shot.id}/select`, { json: { stage, index: i } }); refreshProject(); } } },
      a.thumb ? h("img", { src: pfile(a.thumb), title: [a.model_id, a.reposition && `repositioned: frame ${a.reposition.frame} of ${a.reposition.frames} of a ${a.reposition.seconds}s clip from ${a.reposition.source_label} — ${a.reposition.motion}`, a.strategy && a.strategy !== "reposition" && ("refs: " + a.strategy), (a.strategy === "replace" || a.strategy === "layout") && (a.swapped && a.swapped.length ? "critic: swapped in " + a.swapped.join(", ") : "critic: scene already matched the reference — no edit"),
        a.swap_instruction].filter(Boolean).join("\n") }) : h("div", { style: "height:70px;display:flex;align-items:center;justify-content:center;color:var(--bad)" }, "✗ failed"),
      h("div", { class: "m", title: a.fix ? `${a.fix.name} (${a.fix.strength}) on attempt ${a.fix.source_attempt + 1}${a.fix.instruction ? ": " + a.fix.instruction : ""}` : (a.loras || []).map((l) => `${l.lora} ${l.strength}`).join(", ") }, `#${a.n} ${a.reposition ? "🎬" : a.fix ? "🪄" : (a.loras || []).length ? "✨" : ""} ${a.review ? (a.review.verdict === "pass" ? "✓" : "✗ " + (a.review.failed_check || "")) : ""} ${a.render_s ? "· " + a.render_s + "s" : ""}`)))),
    stage === "video" && (state.loras || []).some((x) => x.route === "v2v" && x.usable) && st.attempts.some((a) => a.file) ? h("button", { class: "small", title: "Make a changed version of this clip with a repair/effect LoRA (colourise, deblur, remove a person, add water, day to night, upscale). The original stays as an earlier attempt.", onclick: async () => {
      const opts = state.loras.filter((x) => x.route === "v2v" && x.usable);
      const which = prompt("Which LoRA?\n" + opts.map((x) => `${x.id} — ${x.name}`).join("\n"), opts[0].id); if (!which) return;
      const lo = opts.find((x) => x.id === which.trim()); if (!lo) return toast("Unknown LoRA", true);
      const instruction = prompt(`What should change? (${lo.prompt_hint || lo.summary})`, "") ?? ""; 
      await api(`/api/projects/${state.pid}/shots/${shot.id}/fix`, { json: { lora: lo.id, instruction } }); toast(`${lo.name} queued on ${shot.id}`); refreshProject(); } }, "Fix with a LoRA…") : null,
    stage === "keyframe" ? ownImageButton("📤 Use my own image", shot.entity_type ? `/references/${shot.id}/upload` : `/shots/${shot.id}/keyframe/upload`, {}, shot.entity_type ? "Use a picture of your own as this reference" : "Use a picture of your own as this shot's keyframe (cropped to the project's frame)") : null,
    stage === "keyframe" && st.attempts.some((a) => a.file) ? h("button", { class: "small", title: "The pieces are in the picture but in the wrong places (the raccoon is under the table)? A short clip is made in which they move into place, and the frame where it is right becomes the keyframe.", onclick: async () => {
      const motion = prompt("What should move, and where should it end up?\n(e.g. 'The raccoon climbs up onto the table and sits on top of it, facing the camera.')", ""); if (!motion) return;
      await api(`/api/projects/${state.pid}/shots/${shot.id}/reposition`, { json: { motion } }); toast(`Repositioning ${shot.id}…`); refreshProject(); } }, "Reposition via a clip…") : null,
    h("button", { class: "small", title: "The critic missed a defect in the selected attempt? Add it to critic_tests/bad", onclick: async () => {
      const defect = prompt("What is wrong with this asset that the critic missed? (e.g. 'raccoon has two tails, right side behind the body')"); if (!defect) return;
      const r = await api(`/api/projects/${state.pid}/critic_tests`, { json: { shot_id: shot.id, stage, index: sel, defect, good: false } }); toast("Added to " + r.saved); } }, "Report missed defect"),
    (() => { const a = st.attempts[sel]; const iss = a?.review?.issues || (a?.error ? [a.error] : []); return iss.length ? h("ul", { class: "issues" }, iss.map((x) => h("li", {}, x))) : null; })());
}
/* Where this shot's first frame comes from: always offered, even before anything was drawn: upload a picture, or pick one already uploaded (the Assets tab). In ingredients mode it
   switches the shot to an ordinary image-to-video clip made from that picture. */
async function keyframeFromAsset(shot, assetId) {
  const go = (confirmed) => fetch(`/api/projects/${state.pid}/shots/${shot.id}/keyframe/from_asset`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ asset_id: assetId, confirm: confirmed }) });
  let r = await go(false);
  if (r.status === 409) {
    let d = null; try { d = (await r.json()).detail; } catch { /* */ }
    if (d && d.requires_confirmation) {
      const ids = [...new Set(d.plan.stale.map((x) => x.shot).filter(Boolean))];
      if (!confirm(`Using this picture means redoing the clip${ids.length > 1 ? "s" : ""} made from the old keyframe: ${ids.join(", ")}. Go ahead?`)) return;
      r = await go(true);
    }
  }
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* */ } toast(m, true); return; }
  toast(`${assetId} is now the keyframe of ${shot.id}`); delete state.sheets[shot.id]; await refreshProject();
}
function keyframeSource(shot, p, ing, imgs) {
  const pics = (p.assets || []).filter((a) => a.kind === "image" && a.role !== "style");
  const sel = h("select", { onchange: async (e) => { const v = e.target.value; e.target.value = ""; if (v) await keyframeFromAsset(shot, v); } },
    h("option", { value: "" }, "— pick an uploaded picture —"), ...pics.map((a) => h("option", { value: a.id }, `${a.name} (${a.id})`)));
  return h("div", { class: "field" }, h("label", { title: "The first frame of this shot's clip" }, ing ? "Start from one of my pictures instead of the reference sheet" : "Keyframe: my own picture"),
    h("div", { class: "row", style: "gap:8px;align-items:center" }, sel,
      ownImageButton("📤 Upload one", `/shots/${shot.id}/keyframe/upload`, {}, "Use a picture of your own as this shot's keyframe (fitted to the frame)." + (ing ? " The shot then stops being made from the reference sheet." : ""))),
    ing ? h("div", { class: "muted", style: "font-size:12px" }, "This makes the shot an ordinary image-to-video clip that starts on that picture.") : null);
}
function shotCard(shot, p) {
  const open = state.open.has(shot.id);
  const imgs = p.assets.filter((a) => a.kind === "image");
  const card = h("div", { class: "shot" + (open ? " open" : "") });
  const head = h("header", { onclick: (e) => { if (e.target.closest("button")) return; open ? state.open.delete(shot.id) : state.open.add(shot.id); card.classList.toggle("open"); } },
    h("span", { class: "n" }, shot.id.replace("s", "#")), h("span", { class: "title" }, shot.title), focusButton(shot),
    h("span", { class: "badge " + shot.kind }, shot.kind), shot.graphic && h("span", { class: "badge", title: "text/graphic: rendered with a text-capable model" }, "Aa"),
    h("span", { class: "muted" }, `${(+shot.duration).toFixed(1)}s`),
    shot.continuity === "extend" && h("span", { class: "badge", title: "a longer shot: made in segments, each starting from the last frame of the one before" }, "⛓ extended"),
    shot.continuity === "guided" && h("span", { class: "badge", title: "a long shot of one fluid motion: the whole motion is rendered once as a fast clip, then cut up, slowed down and used to steer each segment" }, "🧭 guided"),
    shot.continuity === "ingredients" && h("span", { class: "badge", title: "no keyframe: this clip is made straight from the reference pictures (Ingredients LoRA)" }, "🧩 from references"),
    shot.continuity === "choreographed" && h("span", { class: "badge", title: "the motion is planned, drawn as a Blender animatic and repainted by the video model" }, "🎬 choreographed" + (shot.motion_engine ? " · " + shot.motion_engine.toUpperCase() : "")),
    shot.continuity === "h3_refs" && h("span", { class: "badge", title: "no keyframe: this clip is made straight from the reference pictures (MiniMax H3 reference-to-video)" }, "🧩 H3 references"),
    shot.continuity === "first_last" && h("span", { class: "badge", title: "one clip that starts on the keyframe and ends on a chosen picture" }, "↦ " + (shot.end_from || "next_shot")),
    shot.audio_start != null && h("span", { class: "muted", title: "audio range" }, `♪ ${fmtT(shot.audio_start)}–${fmtT(shot.audio_end)}`),
    (shot.entities || []).map((id) => { const e = (p.entities || []).find((x) => x.id === id); return e && h("span", { class: "chip", title: e.entity_type }, ({ character: "👤", location: "📍", prop: "📦" })[e.entity_type] + " " + e.name); }),
    !(KEYLESS.includes(shot.continuity) && shot.kind === "video") && statusChip(shot.stages.keyframe, "key"), shot.kind !== "image" && statusChip(shot.stages.video, "clip"));
  const ing = KEYLESS.includes(shot.continuity) && shot.kind === "video";            // no keyframe: a reference sheet instead
  const media = h("div", { class: "media" }, mediaSlot(shot, "keyframe", p), mediaSlot(shot, "video", p));
  const f = {};
  const body = h("div", { class: "body" },
    shot.description && h("div", { class: "muted" }, shot.description),
    ing ? h("div", { class: "muted" }, "No keyframe in this mode: the clip is made from the reference sheet on the left (the pictures of everything ticked under “Items on the reference sheet”) and the motion prompt below. Name those items in the motion prompt.",
          (f.kf = h("textarea", { rows: 1, value: shot.keyframe_prompt, style: "display:none" })))
        : h("div", { class: "field" }, h("label", {}, "Keyframe prompt"), (f.kf = h("textarea", { rows: 4, value: shot.keyframe_prompt }))),
    h("div", { class: "field" }, h("label", {}, "Motion prompt"), (f.mo = h("textarea", { rows: 4, value: shot.motion_prompt }))),
    h("div", { class: "row field" },
      h("div", {}, h("label", {}, "Kind"), (f.kind = h("select", {}, ["video", "lipsync", "image"].map((k) => h("option", { value: k, selected: k === shot.kind }, k))))),
      h("div", {}, h("label", {}, "Duration (s)"), (f.dur = h("input", { type: "number", step: "0.1", min: "1", value: shot.duration, style: "width:90px" }))),
      h("div", {}, h("label", {}, "Audio start"), (f.as = h("input", { type: "number", step: "0.1", value: shot.audio_start ?? "", style: "width:90px" }))),
      h("div", {}, h("label", {}, "Audio end"), (f.ae = h("input", { type: "number", step: "0.1", value: shot.audio_end ?? "", style: "width:90px" }))),
      h("div", { style: ing ? "display:none" : "" }, h("label", {}, "Reference method"), (f.rm = h("select", { title: "auto: edit directly when the look model supports references, else replace. replace: the look model draws the scene, Qwen Image Edit swaps in the reference character/prop." },
        [["", "auto"], ["direct", "direct (edit model sees refs)"], ["replace", "replace (Qwen swaps in refs)"], ["layout", "layout (depth ControlNet places subjects)"]].map(([v, l]) => h("option", { value: v, selected: (shot.ref_mode || "") === v }, l))))),
      shot.kind !== "image" && h("div", {}, h("label", {}, "Video model"), (f.fam = h("select", {}, h("option", { value: "" }, "project default"), state.families.map((x) => h("option", { value: x, selected: shot.video_family === x }, famLabel(x))))))),
    shot.kind === "video" && h("div", { class: "field" },
      h("div", { class: "row" },
        h("div", {}, h("label", { title: "single: one clip. extend: a longer shot made of several clips, each starting from the last frame of the one before. first_last: one clip that starts on the keyframe AND ends on a chosen picture." }, "Continuity"),
          (f.cont = h("select", {}, [["single", "single clip"], ["extend", "extend (longer shot, chained clips)"], ["guided", "guided (one fluid motion over a long shot)"], ["first_last", "first + last frame"], ["ingredients", "ingredients (no keyframe: LTX video straight from the references)"], ["h3_refs", "MiniMax H3 references (no keyframe: separate numbered pictures)"], ["choreographed", "choreographed (planned motion drawn in Blender, then repainted)"]].map(([v, l]) => h("option", { value: v, selected: (shot.continuity || "single") === v }, l))))),
        h("div", {}, h("label", { title: "choreographed: which model repaints the planned motion. LTX is faster and truer to the keyframe; MiniMax H3 is about twice as slow and freer." }, "Repaint with"),
          (f.eng = h("select", {}, [["", "project default"], ["ltx", "LTX 2.5"], ["h3", "MiniMax H3"]].map(([v, l]) => h("option", { value: v, selected: (shot.motion_engine || "") === v }, l))))),
        h("div", {}, h("label", { title: "The picture the clip must end on. 'next shot' = the next shot's keyframe, so this shot flows straight into it." }, "Ends on"),
          (f.endf = h("select", {}, [["", "(nothing)"], ["next_shot", "the next shot's keyframe"], ["generate", "a picture made from this keyframe (describe below)"], ...p.shots.filter((x) => x.id !== shot.id).map((x) => [x.id, `keyframe of ${x.id} · ${x.title}`])]
            .map(([v, l]) => h("option", { value: v, selected: (shot.end_from || "") === v }, l))))),
        h("div", { class: "grow" }, h("label", {}, "What is different in the last frame"), (f.endc = h("input", { type: "text", value: shot.end_change || "", placeholder: "e.g. the stag has turned to face the camera", style: "width:100%" })))),
      h("label", { title: "guided: write the ENTIRE motion from start to finish as one quick action (it is rendered once at high speed, then slowed down to steer each segment)" }, "Guide prompt (guided: the whole motion in one go)"), (f.guide = h("textarea", { rows: 2, value: shot.guide_prompt || "" })),
      h("label", {}, "Segment prompts (extend: one per line, each continues where the last ended; leave empty to reuse the motion prompt)"), (f.segs = h("textarea", { rows: 3, value: (shot.segment_prompts || []).join("\n") }))),
    shot.kind === "video" && (state.loras || []).some((x) => x.route === "modifier" && x.usable) ? h("div", { class: "field" }, h("label", { title: "Applied when this shot's clip is rendered. Qwen can set these too." }, "Video LoRAs (optional, max 2)"),
      h("div", { class: "row" }, (state.loras || []).filter((x) => x.route === "modifier" && x.usable).map((x) => h("label", { style: "cursor:pointer;text-transform:none;font-size:13px;display:flex;gap:4px;align-items:center", title: x.summary },
        h("input", { type: "checkbox", "data-vlora": x.id, checked: (shot.video_loras || []).some((v) => v.lora === x.id), style: "width:auto" }), x.name)))) : null,
    (p.entities || []).length ? h("div", { class: "field" }, h("label", {}, ing ? "Items on the reference sheet (characters, locations, props)" : "Cast & sets in this shot (max 3)"), h("div", { class: "row" }, p.entities.map((e) =>
      h("label", { style: "cursor:pointer;text-transform:none;font-size:13px;display:flex;gap:4px;align-items:center" },
        h("input", { type: "checkbox", checked: (shot.entities || []).includes(e.id), "data-ent": e.id, style: "width:auto" }), ({ character: "👤", location: "📍", prop: "📦" })[e.entity_type] + " " + e.name)))) : null,
    imgs.length && !ing ? h("div", { class: "field" }, h("label", {}, "Extra reference images"), h("div", { class: "refs" }, imgs.map((a) => {
      const on = shot.refs.includes(a.id);
      return h("label", { style: "cursor:pointer;display:flex;flex-direction:column;align-items:center;gap:2px;font-size:11px;text-transform:none" },
        h("img", { src: pfile(a.path), style: on ? "outline:2px solid var(--accent)" : "opacity:.5" }),
        h("span", {}, h("input", { type: "checkbox", checked: on, "data-ref": a.id, style: "width:auto" }), " " + a.id));
    }))) : null,
    keyframeSource(shot, p, ing, imgs),
    !ing && attemptsView(shot, "keyframe"), shot.kind !== "image" && attemptsView(shot, "video"),
    h("div", { class: "row field" },
      h("button", { onclick: async () => { await saveShot(shot, f, card); toast("Saved — affected renders marked for regeneration"); } }, "Save edits"),
      !ing && h("button", { disabled: state.busy, onclick: async () => { await saveShot(shot, f, card); regen([shot.id], ["keyframe", "video"]); } }, "Regenerate keyframe + clip"),
      shot.kind !== "image" && h("button", { disabled: state.busy || shot.stages.keyframe.status !== "done", onclick: async () => { await saveShot(shot, f, card); regen([shot.id], ["video"]); } }, ing ? "Regenerate clip" : "Regenerate clip only")));
  card.append(head, media, body);
  return card;
}
function entityCard(e, p) {
  const open = state.open.has(e.id);
  const card = h("div", { class: "shot ent" + (open ? " open" : "") });
  const icon = ({ character: "👤", location: "📍", prop: "📦" })[e.entity_type];
  const users = p.shots.filter((s) => (s.entities || []).includes(e.id));
  const head = h("header", { onclick: (ev) => { if (ev.target.closest("button")) return; open ? state.open.delete(e.id) : state.open.add(e.id); card.classList.toggle("open"); } },
    h("span", { class: "n" }, icon), h("span", { class: "title" }, e.name), h("span", { class: "badge" }, e.entity_type),
    h("span", { class: "muted" }, `${users.length} shot${users.length === 1 ? "" : "s"}`),
    e.user_asset ? h("span", { class: "st done" }, "your image") : statusChip(e.stages.keyframe, "ref"));
  let slot;
  if (e.user_asset) { const a = p.assets.find((x) => x.id === e.user_asset); slot = h("div", { class: "slot" }, h("span", { class: "lbl" }, "Reference"), a ? h("img", { src: pfile(a.path) }) : "missing image"); }
  else slot = mediaSlot(e, "keyframe", p, "Reference");
  const f = {};
  const imgs = p.assets.filter((a) => a.kind === "image");
  const body = h("div", { class: "body" },
    h("div", { class: "field" }, h("label", {}, "Visual description"), (f.vis = h("textarea", { rows: 3, value: e.visual }))),
    h("div", { class: "field" }, h("label", {}, "Reference render prompt"), (f.kf = h("textarea", { rows: 3, value: e.keyframe_prompt }))),
    h("div", { class: "field" }, h("label", {}, "Use one of my images instead of rendering"), (f.ua = h("select", {}, h("option", { value: "" }, "— render a reference —"), imgs.map((a) => h("option", { value: a.id, selected: a.id === e.user_asset }, `${a.id} · ${a.name}`))))),
    !e.user_asset && attemptsView(e, "keyframe"),
    users.length ? h("div", { class: "muted field" }, "Used by: " + users.map((s) => s.id).join(", ")) : null,
    h("div", { class: "row field" },
      h("button", { onclick: async () => { await saveEntity(e, f); toast("Saved — this reference and the shots built on it will be re-rendered"); } }, "Save edits"),
      h("button", { disabled: state.busy, onclick: async () => { await saveEntity(e, f); await api(`/api/projects/${p.id}/generate`, { json: { entity_ids: [e.id], shot_ids: users.map((s) => s.id), stages: ["refs", "keyframe", "video"], redo: true } }); toast("Regenerating reference and dependent shots"); pollStatus(); refreshProject(); } }, "Regenerate reference + its shots")));
  card.append(head, h("div", { class: "media", style: "grid-template-columns:1fr" }, slot), body);
  return card;
}
async function saveEntity(e, f) {
  await api(`/api/projects/${state.pid}/entities/${e.id}`, { method: "PATCH", json: { visual: f.vis.value, keyframe_prompt: f.kf.value, user_asset: f.ua.value } });
  await refreshProject();
}
async function saveShot(shot, f, card) {
  const refs = $$("[data-ref]", card).filter((c) => c.checked).map((c) => c.dataset.ref);
  const ents = $$("[data-ent]", card).filter((c) => c.checked).map((c) => c.dataset.ent);
  const num = (el) => (el.value === "" ? null : +el.value);
  const r = await api(`/api/projects/${state.pid}/shots/${shot.id}`, { method: "PATCH", json: { continuity: f.cont ? f.cont.value : undefined, end_from: f.endf ? f.endf.value : undefined, end_change: f.endc ? f.endc.value : undefined,
    video_loras: $$("[data-vlora]", card).length ? $$("[data-vlora]", card).filter((c) => c.checked).map((c) => ({ lora: c.dataset.vlora })) : undefined,
    guide_prompt: f.guide ? f.guide.value : undefined, motion_engine: f.eng ? f.eng.value : undefined, segment_prompts: f.segs ? f.segs.value.split("\n").map((x) => x.trim()).filter(Boolean) : undefined, keyframe_prompt: f.kf.value, motion_prompt: f.mo.value, kind: f.kind.value, duration: num(f.dur), audio_start: num(f.as), audio_end: num(f.ae), reference_assets: refs, entities: ents, ref_mode: f.rm ? (f.rm.value || "auto") : "auto", video_family: f.fam ? f.fam.value : (shot.video_family || "") } });
  if (r && r._problems && r._problems.length) toast(r._problems.join(" · "), true);
  await refreshProject();
}
async function regen(ids, stages) {
  await api(`/api/projects/${state.pid}/generate`, { json: { shot_ids: ids, stages, redo: true } });
  toast("Generation started"); pollStatus(); refreshProject();
}
function renderBoard(body) {
  const p = state.project;
  if (!p) { body.append(h("div", { class: "muted" }, "Create or select a project to begin.")); return; }
  const shots = p.shots;
  body.append(h("div", { class: "row", style: "margin-bottom:12px" },
    h("input", { value: p.title, style: "flex:1;font-weight:600;min-width:160px", onchange: async (e) => { await api(`/api/projects/${p.id}`, { method: "PATCH", json: { title: e.target.value } }); await refreshProject(); loadProjects(); } }),
    h("select", { style: "width:auto", title: "Canvas", onchange: async (e) => { await api(`/api/projects/${p.id}`, { method: "PATCH", json: { aspect: e.target.value } }); toast("Canvas changed — regenerate shots to apply"); refreshProject(); } },
      ["16:9", "9:16", "1:1"].map((a) => h("option", { value: a, selected: p.settings.aspect === a }, `${a} (${a === p.settings.aspect ? p.settings.width + "×" + p.settings.height : ""})`.replace(" ()", "")))),
    h("select", { style: "width:auto", title: "Video model used for clips (re-generate clips to apply)", onchange: async (e) => { await api(`/api/projects/${p.id}`, { method: "PATCH", json: { video_family: e.target.value } }); toast("Video model changed — regenerate clips to apply"); refreshProject(); } },
      state.families.map((f) => h("option", { value: f, selected: (p.settings.video_family || "ltx25") === f }, "🎞 " + famLabel(f)))),
  ));
  if (!state.registry) { api("/api/registry").then((r) => { state.registry = r; }).catch(() => {}); }
  body.append(lookCard(p));
  if (p.final) body.append(h("div", { class: "card" }, h("h3", {}, "Final cut"), h("video", { class: "final", controls: true, src: pfile(p.final, p.final_t) }),
    h("div", { class: "row", style: "margin-top:8px" }, h("a", { href: pfile(p.final), download: "final.mp4" }, h("button", { class: "small" }, "Download")))));
  if (!shots.length) { body.append(h("div", { class: "card muted" }, "No storyboard yet. Describe your idea in the chat — the planner will write the script and split it into shots here.")); return; }

  const done = shots.filter((s) => s.stages.keyframe.status === "done" && (s.kind === "image" || s.stages.video.status === "done")).length;
  const entPending = (p.entities || []).some((e) => !e.user_asset && ["pending", "retry", "failed", "generated"].includes(e.stages.keyframe.status));
  const pending = entPending || shots.some((s) => ["keyframe", "video"].some((st) => (s.kind !== "image" || st === "keyframe") && ["pending", "retry", "failed", "generated"].includes(s.stages[st].status)));
  const banner = h("div", { class: "banner" + (state.pipelineRunning ? "" : pending ? " warn" : "") },
    h("div", { class: "grow" }, state.pipelineRunning ? h("span", {}, h("b", {}, (state.livePhase || "working") + ": "), state.liveMsg || "") : h("span", {}, `${done}/${shots.length} shots complete · ~${shots.reduce((a, s) => a + (+s.duration || 0), 0).toFixed(0)}s`)),
    state.pipelineRunning
      ? h("button", { class: "danger", onclick: async () => { await api(`/api/projects/${p.id}/cancel`, { method: "POST" }); toast("Cancelling…"); } }, "Cancel")
      : [h("button", { class: "primary", disabled: state.busy || !pending, title: "Render everything that is not finished yet, then review", onclick: async () => { const r = await api(`/api/projects/${p.id}/generate`, { json: { review: true } }); toast(r && r.started === false ? (r.why || "Nothing to start right now") : "Generation started"); pollStatus(); refreshProject(); } }, pending ? "Generate" : "All rendered"),
         h("button", { disabled: state.busy || !shots.some((s) => s.stages.keyframe.attempts.length), onclick: async () => { try { toast("Assembling…"); await api(`/api/projects/${p.id}/assemble`, { method: "POST" }); refreshProject(); } catch { /* toasted */ } } }, "Assemble final")]);
  body.append(banner);
  if ((p.entities || []).length) {
    body.append(h("h3", { style: "margin:14px 0 8px" }, "Cast & sets ", h("span", { class: "muted", style: "font-weight:400" }, "— rendered once, then reused as reference for every shot that lists them")));
    const cast = h("div", { class: "cast" }); for (const e of p.entities) cast.append(entityCard(e, p)); body.append(cast);
    body.append(h("h3", { style: "margin:14px 0 8px" }, "Shots"));
  }
  for (const s of shots) body.append(shotCard(s, p));
}

/* ---- script */
function renderScript(body) {
  const p = state.project; if (!p) return;
  const f = {};
  const lines = ((p.transcript || {}).lines || []);
  const gated = p.workflow === "gated";
  const audioAsset = p.assets.find((x) => x.kind === "audio" && x.role !== "ignore");
  const audioUrl = audioAsset ? pfile(audioAsset.path) : "";
  const save = async () => {
    // the film's title and the project's name are one thing to the user: keep both in step, then reload so every tab shows what was saved
    await api(`/api/projects/${p.id}`, { method: "PATCH", json: { title: f.title.value || p.title, plan: { title: f.title.value, logline: f.logline.value, script: f.script.value } } });
    await refreshProject(); loadProjects(); toast("Saved");
  };
  const stamp = /^\s*\d+:\d\d(?:\.\d+)?\s*[–-]\s*\d+:\d\d(?:\.\d+)?\s*/;
  body.append(h("div", { class: "card" },
    gated ? h("div", { class: "banner" }, h("div", { class: "grow" }, "Your audio is transcribed automatically when you upload it, and Qwen reads that transcript to write the brief (fix words in the transcript card below). The film's real script is made and approved on the Script step in the Workflow tab. This box is for your own notes; if you paste the exact words here, “Align transcript to this text” re-runs the transcript with your words and the timing from the audio.")) : null,
    h("div", { class: "field" }, h("label", {}, "Title"), (f.title = h("input", { value: p.plan.title || p.title }))),
    h("div", { class: "field" }, h("label", {}, "Logline"), (f.logline = h("input", { value: p.plan.logline || "" }))),
    h("div", { class: "field" }, h("label", {}, "Script"), (f.script = h("textarea", { rows: 22, value: p.plan.script || "" }))),
    h("div", { class: "row field" }, h("button", { onclick: save }, "Save"),
      gated && p.assets.some((x) => x.kind === "audio") ? h("button", { title: "Re-run the transcript of your audio using the words in the Script box above (timestamps at the start of a line are ignored); the timing comes from the audio.", onclick: async () => {
        const known = f.script.value.split("\n").map((l) => l.replace(stamp, "").trim()).filter(Boolean).join("\n");
        if (!known) return toast("Paste the exact words into the Script box first", true);
        await save(); await api(`/api/projects/${p.id}/transcript/start`, { json: { known_text: known } }); toast("Aligning the transcript to your text…"); refreshProject(); } }, "Align transcript to this text") : null,
      h("span", { class: "muted" }, gated ? "Saved with the project." : "The planner sees your edits next time you chat."))));
  if (gated && lines.length) {
    body.append(h("div", { class: "card", style: "margin-top:12px" }, h("h3", {}, `Transcript of your audio (${lines.length} lines)`),
      h("div", { class: "muted" }, "Qwen reads this transcript, so the brief follows what is said. Fix wrong words or times here (each change saves when you leave the box; ▶ plays just that line)."),
      h("div", { class: "transcript" }, lines.map((s) => h("div", { class: "row", style: "align-items:center;gap:6px;margin:2px 0;flex-wrap:nowrap" },
        timeEditor(s, audioUrl, async (times) => { const r = await sendConfirm(`/transcript/lines/${s.id}`, "PUT", times); if (r) { if (r._warn) toast("Saved, but it " + r._warn); else toast("Times saved"); await refreshProject(); } return r; }),
        h("input", { value: s.text, style: "flex:1", onchange: async (e) => { try { const r = await sendConfirm(`/transcript/lines/${s.id}`, "PUT", { text: e.target.value }); if (r) toast("Line saved"); } catch (err) { toast(String(err.message || err), true); } } })))),
      h("div", { class: "row", style: "margin-top:8px" }, h("button", { class: "small", title: "Copy the transcript into the Script box above (you can then edit it and press Save)", onclick: () => { f.script.value = lines.map((s) => s.text).join("\n"); toast("Copied into the Script box; edit it, then Save"); } }, "Copy into the Script box"))));
  }
}

/* ---- a transcript line's start and end: editable, with a play button to hear exactly that stretch of the audio */
const parseTime = (s) => { s = String(s).trim().replace(",", "."); const m = /^(\d+):(\d+(?:\.\d+)?)$/.exec(s); if (m) return +m[1] * 60 + +m[2]; const x = Number(s); return s !== "" && isFinite(x) ? x : null; };
const fmtTime = (x) => `${Math.floor(x / 60)}:${(x % 60).toFixed(1).padStart(4, "0")}`;
function timeEditor(line, audioUrl, save) {
  const box = h("span", { class: "row", style: "gap:3px;align-items:center;flex-wrap:nowrap;white-space:nowrap" });
  const mk = (key) => h("input", { value: fmtTime(line[key]), title: key === "start" ? "When this line starts (m:ss.s or seconds). Press Enter or click away to save." : "When this line ends (m:ss.s or seconds)", style: "width:62px;text-align:center",
    onkeydown: (e) => { if (e.key === "Enter") e.target.blur(); },
    onchange: async (e) => {
      const v = parseTime(e.target.value);
      if (v == null) { toast("Type a time like 0:03.2 or 3.2", true); e.target.value = fmtTime(line[key]); return; }
      const body = key === "start" ? { start: v, end: line.end } : { start: line.start, end: v };
      const r = await save(body);
      if (!r) e.target.value = fmtTime(line[key]);                 // refused: show what is still saved
    } });
  const play = h("button", { class: "small", title: "Play just this line", onclick: () => {
    const au = (window.__lineAudio = window.__lineAudio || new Audio());
    if (!au.paused && au.dataset.line === line.id + audioUrl) { au.pause(); play.textContent = "▶"; return; }
    au.pause(); au.src = audioUrl; au.dataset.line = line.id + audioUrl;
    const go = () => { au.currentTime = Math.max(0, line.start - 0.15); au.play(); play.textContent = "■"; };
    au.onloadedmetadata = go; if (au.readyState >= 1) go();
    au.ontimeupdate = () => { if (au.currentTime >= line.end + 0.1) { au.pause(); play.textContent = "▶"; } };
    au.onpause = () => { play.textContent = "▶"; };
  } }, "▶");
  box.append(play, mk("start"), "–", mk("end"));
  return box;
}

function metaText(m) {
  const s = m.sampler || {};
  return [m.tool ? `Made with ${m.tool}` : "", m.model ? `Model: ${m.model}` : "", (m.loras || []).length ? "LoRAs: " + m.loras.map((l) => `${l.name} (${l.strength})`).join(", ") : "",
    Object.keys(s).length ? "Settings: " + Object.entries(s).filter(([k]) => k !== "seed").map(([k, v]) => `${k} ${v}`).join(", ") : "", (m.extra || []).length ? "Also used: " + m.extra.join(", ") : "",
    m.positive ? `Prompt: ${m.positive}` : "", m.negative ? `Negative: ${m.negative}` : "", ...(m.notes || []).map((n) => "Note: " + n)].filter(Boolean).join("\n");
}

/* ---- assets */
function renderAssets(body) {
  const p = state.project; if (!p) return;
  const styleIn = h("input", { type: "file", accept: "image/*", multiple: true, style: "display:none", onchange: async (e) => { await uploadFiles([...e.target.files], "style"); e.target.value = ""; renderTab(); } });
  body.append(h("div", { class: "row", style: "margin-bottom:12px" }, h("button", { class: "primary", onclick: () => $("#fileInput").click() }, "Upload images / audio"),
    h("button", { title: "An image in the style you want the film to be in. Qwen studies its look and works out how to reproduce it.", onclick: () => styleIn.click() }, "🎨 Upload a style reference"), styleIn,
    h("span", { class: "muted" }, "Reference images keep characters & style consistent; audio is used for lip-sync and timing.")));
  const grid = h("div", { class: "grid" });
  for (const a of p.assets) {
    grid.append(h("div", { class: "asset" },
      a.kind === "image" ? h("img", { src: pfile(a.path) }) : h("div", { style: "height:100px;display:flex;align-items:center;justify-content:center;font-size:30px" }, a.kind === "audio" ? "🎵" : "🎞"),
      h("div", { class: "m" }, h("b", {}, a.id), " · ", a.name, h("div", { class: "muted" }, a.kind === "image" ? `${a.width}×${a.height}` : a.duration ? fmtT(a.duration) : ""),
        a.kind === "image" ? h("select", { title: "What is this picture for? 'Appears in the film' = a product, character or prop to draw as it is. 'Style reference' = the film should LOOK like this picture (its subject is not used).", style: "margin-top:4px;width:100%",
          onchange: async (e) => { try { await api(`/api/projects/${p.id}/assets/${a.id}`, { method: "PATCH", json: { role: e.target.value } }); toast(e.target.value === "style" ? "Now a style reference: Qwen will study its look" : "Now something that appears in the film"); refreshProject(); } catch { e.target.value = a.role === "style" ? "style" : "reference"; } } },
          h("option", { value: "reference", selected: a.role !== "style" }, "Appears in the film"), h("option", { value: "style", selected: a.role === "style" }, "🎨 Style reference")) : null,
        a.meta ? h("details", { style: "margin-top:4px" }, h("summary", { class: "muted", title: "This picture's file carries the recipe it was made with; Qwen reads it" }, "ℹ how it was made"),
          h("div", { class: "muted", style: "font-size:12px;white-space:pre-wrap" }, metaText(a.meta))) : null),
      h("button", { class: "x", title: "Remove", onclick: async () => { if (confirm(`Remove ${a.name}?`)) { await api(`/api/projects/${p.id}/assets/${a.id}`, { method: "DELETE" }); refreshProject(); } } }, "×")));
  }
  body.append(grid);
  for (const a of p.assets.filter((x) => x.kind === "audio")) {
    body.append(h("div", { class: "card", style: "margin-top:12px" }, h("h3", {}, `${a.id} · ${a.name}`), h("audio", { controls: true, src: pfile(a.path), style: "width:100%" }),
      a.transcribing ? h("div", { class: "muted" }, "Transcribing…") : a.transcript ? h("div", { class: "transcript" }, a.transcript.map((s) => h("div", {}, h("b", {}, `${fmtT(s.start)}–${fmtT(s.end)} `), s.text)))
        : p.workflow === "gated" ? (((p.transcript || {}).lines || []).length
          ? h("div", { class: "transcript" }, h("div", { class: "muted" }, "Transcript from the Script step (edit it there):"), p.transcript.lines.map((s) => h("div", {}, h("b", {}, `${fmtT(s.start)}–${fmtT(s.end)} `), s.text)))
          : h("div", {}, h("div", { class: "muted" }, "Not transcribed yet. A new upload is transcribed automatically (music with no words is set aside as instrumental); if this one was not, press the button."),
            h("button", { class: "small", style: "margin-top:6px", title: "Run the transcription now instead of waiting for the Script step", onclick: async () => { try { await api(`/api/projects/${p.id}/transcript/start`, { json: { asset_id: a.id } }); toast("Transcribing…"); refreshProject(); } catch (e) { toast(String(e.message || e), true); } } }, "Transcribe now")))
        : h("div", { class: "muted" }, "No transcript (the speech-to-text helper is not set up: whisper_python in config.json)")));
  }
}

/* ---- activity */
function appendLog(ev) {
  const box = $("#logbox"); if (!box) return;
  box.append(h("div", { class: ev.level }, ev.msg)); box.scrollTop = box.scrollHeight;
}
function renderActivity(body) {
  const s = state.status;
  body.append(h("div", { class: "card" }, h("h3", {}, "GPU memory control"),
    h("div", { class: "muted", style: "margin-bottom:8px" }, "The orchestrator swaps these automatically; use the buttons to do it by hand."),
    h("div", { class: "row" },
      h("button", { disabled: state.busy, onclick: () => vram("planner") }, "Load planner (unload ComfyUI)"),
      h("button", { disabled: state.busy, onclick: () => vram("comfy") }, "Unload LLMs (ComfyUI only)"),
      h("button", { disabled: state.busy, onclick: () => vram("free") }, "Free everything")),
    s && h("div", { class: "muted", style: "margin-top:8px" }, `Phase: ${s.vram.phase} · Planner: ${s.planner} · Runner: ${s.runner || "off"} (${s.runner_mode})`)));
  const p = state.project;
  const box = h("div", { class: "logbox", id: "logbox" });
  for (const l of (p ? p.log : [])) box.append(h("div", { class: l.level }, l.msg));
  body.append(h("h3", {}, "Log"), box); box.scrollTop = box.scrollHeight;
}
async function vram(t) { try { toast("Working…"); await api(`/api/vram/${t}`, { method: "POST" }); toast("Done"); pollStatus(); } catch { /* toasted */ } }


/* ---- image look (model + LoRAs locked per project) */
function lookCard(p) {
  const L = p.look;
  if (!L) {
    return h("div", { class: "card" }, h("div", { class: "row" }, h("b", {}, "Image look"),
      h("span", { class: "muted", style: "flex:1" }, "Not chosen yet — the router picks ONE image model (+ LoRAs) for the whole project from your model registry when you press Generate."),
      h("button", { disabled: state.busy || !p.shots.length, onclick: async () => { try { toast("Choosing the look…"); await api(`/api/projects/${p.id}/route`, { json: {} }); refreshProject(); } catch { /* toasted */ } } }, "Choose now")));
  }
  const sel = h("select", { style: "width:auto", title: "Override the model (re-renders all images)" }, h("option", { value: "" }, "override model…"),
    ...(state.registry ? Object.values(state.registry.models).filter((m) => m.kind === "t2i" && m.ready && !m.variant_of).map((m) => h("option", { value: m.id }, m.name || m.id)) : []));
  sel.onchange = async () => { if (!sel.value || !confirm("Switch the look to " + sel.value + "? Existing images will be marked for re-render.")) { sel.value = ""; return; }
    await api(`/api/projects/${p.id}/route`, { json: { model: sel.value } }); refreshProject(); };
  const s = L.settings || {};
  return h("div", { class: "card" },
    h("div", { class: "row" }, h("b", {}, "Image look: "), h("span", {}, L.project_look), h("span", { class: "badge" }, "locked"), L.manual && h("span", { class: "badge" }, "manual"),
      h("span", { style: "flex:1" }), sel,
      h("button", { class: "small", disabled: state.busy, title: "Choose again from the registry (marks images for re-render)", onclick: async () => { if (!confirm("Re-route the look? Existing images will be marked for re-render.")) return; try { toast("Re-routing…"); await api(`/api/projects/${p.id}/route`, { json: {} }); refreshProject(); } catch { /* */ } } }, "Re-route"),
      h("button", { class: "small", onclick: async () => { await api(`/api/projects/${p.id}/look`, { method: "DELETE" }); refreshProject(); }, title: "Unlock: the router decides again at the next generation" }, "Unlock")),
    h("div", { class: "row", style: "margin-top:6px" },
      h("span", { class: "chip" }, "🖼 " + L.model), L.edit_model && h("span", { class: "chip", title: "used for shots with reference images" }, "✎ " + L.edit_model),
      L.text_model && h("span", { class: "chip", title: "used for title cards / readable text" }, "Aa " + L.text_model),
      (L.loras || []).map((l) => h("span", { class: "chip" }, `🎨 ${l.name.replace(".safetensors", "")} ×${l.strength}`)),
      h("span", { class: "chip" }, `${s.resolution || ""} · ${s.steps || "?"} steps${s.cfg ? " · cfg " + s.cfg : ""}`)),
    h("div", { class: "muted", style: "margin-top:6px" }, L.reason),
    h("div", { class: "muted", style: "margin-top:4px;font-size:12px" }, "Fallbacks if the critic keeps failing: " + (L.fallbacks || []).join(" → ") + (L.post && L.post.length ? " · post: " + L.post.join(", ") : "")),
    L.license_warning && h("div", { class: "issues", style: "margin-top:6px" }, h("li", {}, L.license_warning)));
}

/* ---- models tab: registry, flags, verification, bake-off */
async function renderModels(body) {
  try { state.loras = await api(`/api/video_loras?pid=${state.pid || ""}`); } catch (e) { state.loras = state.loras || []; }
  const reg = await api("/api/registry"); state.registry = reg;
  if (state.tab !== "models") return;
  const job = await (await fetch("/api/job")).json();
  const gens = Object.values(reg.models).filter((m) => m.kind === "t2i" || m.kind === "edit").sort((a, b) => (a.base + a.id).localeCompare(b.base + b.id));
  const loras = Object.values(reg.models).filter((m) => m.kind === "lora" && m.domain === "image");
  body.append(h("div", { class: "card" }, h("h3", {}, "Model registry"),
    h("div", { class: "muted", style: "white-space:pre-line" }, (reg.report && reg.report.text) || "No scan yet."),
    (reg.report && reg.report.new && reg.report.new.length) ? h("div", { class: "banner warn", style: "margin-top:8px" }, h("div", { class: "grow" }, "New since last scan: " + reg.report.new.join(", ")),
      h("button", { disabled: state.busy, onclick: async () => { const ids = reg.report.new.filter((i) => reg.models[i] && reg.models[i].kind === "t2i"); if (!ids.length) return toast("None of the new files is an image generator"); await api("/api/bakeoff", { json: { quick: true, models: ids } }); toast("Bake-off started for the new models"); pollStatus(); renderTab(); } }, "Bake-off for new models")) : null,
    h("div", { class: "row", style: "margin-top:8px" },
      h("button", { onclick: async () => { toast("Scanning…"); await api("/api/registry/rescan", { method: "POST" }); renderTab(); } }, "Rescan folder"),
      h("button", { onclick: async () => { await api("/api/benchmark", { json: {} }); toast("Benchmarking every model file (speed + peak VRAM)…"); pollStatus(); renderTab(); }, disabled: state.busy, title: "Measures seconds/image and peak VRAM for each installed model file (fp8/int8/NVFP4 variants separately)" }, "Benchmark speed/VRAM"),
      h("button", { disabled: state.busy, title: "Render with/without each unverified LoRA on its suspected base and compare", onclick: async () => { await api("/api/registry/verify", { json: {} }); toast("Verifying LoRAs…"); renderTab(); } }, "Test-load unverified LoRAs"))));
  if (job.kind) {
    body.append(h("div", { class: "banner" + (job.done ? "" : " warn") }, h("div", { class: "grow" }, h("b", {}, `${job.kind}: `), job.done ? (job.error ? "failed — " + job.error : "finished") : (job.log || []).slice(-1)[0] || "running…")));
    if (!job.done) setTimeout(() => { if (state.tab === "models") renderTab(); }, 4000);
  }
  // generators
  const tbl = h("table", { class: "tbl" }, h("tr", {}, ["Model", "Base", "", "s/img", "VRAM", "Measured (pass/n)", "LoRAs"].map((x) => h("th", {}, x))));
  for (const m of gens) {
    const ms = Object.entries(m.measured || {}).map(([c, v]) => `${c} ${v.pass}/${v.n}`).join(" · ") || "— prior only";
    tbl.append(h("tr", {}, h("td", { title: m.license_note }, m.name || m.id, m.variant_of ? " (variant)" : ""), h("td", {}, m.base), h("td", {}, m.ready ? "✓" : h("span", { class: "st failed", title: (m.missing || []).join(", ") }, "missing")),
      h("td", {}, m.speed_s_per_image ?? "—"), h("td", {}, m.vram_gb_measured ? m.vram_gb_measured + " GB" : "~" + (m.vram_gb || "?") + " GB"), h("td", { class: "muted" }, ms), h("td", {}, (m.loras || []).length)));
  }
  body.append(h("div", { class: "card" }, h("h3", {}, "Image generators"), tbl));
  const vlt = h("table", { class: "tbl" }, h("tr", {}, ["LoRA", "LTX", "Used for", "What it does", "Available"].map((x) => h("th", {}, x))));
  for (const l of (state.loras || [])) vlt.append(h("tr", {}, h("td", { title: l.file }, l.name), h("td", {}, l.ltx), h("td", {}, { modifier: "a shot (while rendering)", v2v: "fixing a finished clip", internal: "guided long shots", none: "—" }[l.route]),
    h("td", { class: "muted", title: [(l.use_when || []).length ? "Use when: " + l.use_when.join("; ") : "", (l.avoid_when || []).length ? "Avoid when: " + l.avoid_when.join("; ") : ""].filter(Boolean).join("\n") }, l.summary),
    h("td", {}, l.usable ? "✓" : h("span", { class: "muted", title: l.why_not }, "not usable"))));
  body.append(h("div", { class: "card" }, h("h3", {}, "Video LoRAs"), h("div", { class: "muted" }, "What Qwen knows about each LoRA lives in video_loras.json (edit the use-when / avoid-when text to change how it chooses). Only the ✓ ones are offered to it."), vlt));
  // flags
  const warn = reg.flags.filter((f) => f.severity === "warn"), info = reg.flags.filter((f) => f.severity !== "warn");
  body.append(h("div", { class: "card" }, h("h3", {}, `Verify-first report (${warn.length} warnings, ${info.length} notes)`),
    h("ul", { class: "issues", style: "color:var(--warn)" }, warn.map((f) => h("li", {}, f.msg))),
    h("details", {}, h("summary", { class: "muted" }, "notes"), h("ul", { class: "issues", style: "color:var(--muted)" }, info.map((f) => h("li", {}, f.msg))))));
  // LoRAs
  const lt = h("table", { class: "tbl" }, h("tr", {}, ["LoRA", "Base", "Confidence", "Tags"].map((x) => h("th", {}, x))));
  for (const l of loras.sort((a, b) => (a.base + a.id).localeCompare(b.base + b.id))) {
    lt.append(h("tr", {}, h("td", { title: (l.evidence || []).join("\n") }, l.id), h("td", {}, l.base), h("td", {}, l.verified ? "✓ test-loaded" : l.base_confidence), h("td", { class: "muted" }, (l.style_tags || []).join(", "))));
  }
  body.append(h("details", { class: "card" }, h("summary", {}, h("b", {}, `LoRAs (${loras.length})`)), lt));
  // bake-off
  const CATS = ["photoreal", "cinematic", "illustration", "text_poster", "lineart", "sticker", "surreal", "product"];
  const boxes = CATS.map((c) => h("label", { style: "display:inline-flex;gap:4px;margin-right:10px;text-transform:none" }, h("input", { type: "checkbox", checked: true, "data-cat": c, style: "width:auto" }), c));
  const quick = h("input", { type: "checkbox", checked: true, style: "width:auto" });
  body.append(h("div", { class: "card" }, h("h3", {}, "Bake-off"),
    h("div", { class: "muted" }, `Renders standard prompts with every candidate model (matching LoRA where one exists), scores them with the critic and replaces the starting priors with measured results. Categories without scores: ${(reg.no_scores || []).join(", ") || "none"}.`),
    h("div", { style: "margin-top:8px" }, boxes), h("div", { class: "row", style: "margin-top:8px" }, h("label", { style: "text-transform:none" }, quick, " quick (3 prompts × 1 seed; full = 8 × 2)"),
      h("button", { class: "primary", disabled: state.busy, onclick: async () => { const cats = $$("[data-cat]").filter((c) => c.checked).map((c) => c.dataset.cat); if (!cats.length) return; await api("/api/bakeoff", { json: { categories: cats, quick: quick.checked } }); toast("Bake-off started"); pollStatus(); renderTab(); } }, "Run bake-off"))));
  const runs = await api("/api/bakeoff/runs");
  for (const run of runs.slice(0, 2)) for (const [cat, per] of Object.entries(run.categories)) {
    const sheet = per._sheet;
    const rows = Object.entries(per).filter(([k]) => !k.startsWith("_")).sort((a, b) => b[1].pass / b[1].n - a[1].pass / a[1].n);
    body.append(h("div", { class: "card" }, h("h3", {}, `${cat} — ${run.date}`), sheet && h("img", { src: "/api/bakeoff/file/" + sheet, style: "width:100%;border-radius:8px" }),
      h("table", { class: "tbl" }, h("tr", {}, ["Model", "Pass", "Critical", "s/img", "LoRA", ""].map((x) => h("th", {}, x))),
        rows.map(([mid, v]) => h("tr", {}, h("td", {}, mid), h("td", {}, `${v.pass}/${v.n}`), h("td", {}, v.critical), h("td", {}, v.secs), h("td", { class: "muted" }, v.lora || "—"),
          h("td", {}, h("button", { class: "small", title: "Your pick outweighs the critic's score for this category", onclick: async () => { await api("/api/bakeoff/preference", { json: { category: cat, model: mid } }); toast(`${mid} is now preferred for ${cat}`); } }, "Prefer")))))));
  }
}

/* ---- workflows */
async function renderWorkflows(body) {
  const wfs = await api("/api/workflows"); state.workflows = wfs;
  if (state.tab !== "workflows") return;
  body.append(h("p", { class: "muted" }, "ComfyUI workflows the orchestrator can use. Each has an API-format graph plus a .meta.json describing its inputs (see README to add your own)."));
  for (const w of wfs) {
    body.append(h("div", { class: "card wf" }, h("div", { class: "grow" }, h("div", { class: "row" }, h("b", {}, w.title), h("span", { class: "badge" }, w.stage), w.ok ? h("span", { class: "st done" }, "ready") : h("span", { class: "st failed" }, "problems")),
      h("div", { class: "muted" }, w.description), !w.ok && h("ul", { class: "issues" }, w.problems.map((x) => h("li", {}, x)))),
      h("button", { class: "small danger", onclick: async () => { if (confirm(`Delete workflow ${w.name}?`)) { await api(`/api/workflows/${w.name}`, { method: "DELETE" }); renderTab(); } } }, "Delete")));
  }
  const f = {};
  body.append(h("div", { class: "card" }, h("h3", {}, "Import a workflow"),
    h("div", { class: "muted", style: "margin-bottom:8px" }, "Accepts a ComfyUI workflow saved from the UI (.json) or exported with “Save (API Format)”. Parameters are auto-detected; refine workflows/<name>.meta.json if needed."),
    h("div", { class: "form2" },
      h("label", {}, "File"), (f.file = h("input", { type: "file", accept: ".json" })),
      h("label", {}, "Name (id)"), (f.name = h("input", { placeholder: "my_wan_i2v" })),
      h("label", {}, "Title"), (f.title = h("input", {})),
      h("label", {}, "Description for the LLMs"), (f.desc = h("textarea", { rows: 3, placeholder: "When should this workflow be used?" })),
      h("label", {}, "Stage"), (f.stage = h("select", {}, h("option", { value: "keyframe" }, "keyframe (image)"), h("option", { value: "video" }, "video (image → clip)"))),
      h("label", {}, "Kind"), (f.kind = h("select", {}, h("option", { value: "image" }, "image"), h("option", { value: "video" }, "video")))),
    h("div", { class: "row", style: "margin-top:10px" }, h("button", { class: "primary", onclick: async () => {
      if (!f.file.files[0] || !f.name.value) return toast("Choose a file and a name", true);
      const fd = new FormData(); fd.append("file", f.file.files[0]); fd.append("name", f.name.value); fd.append("title", f.title.value); fd.append("description", f.desc.value); fd.append("stage", f.stage.value); fd.append("kind", f.kind.value);
      const r = await api("/api/workflows/import", { method: "POST", body: fd }); toast(`Imported ${r.name}`); renderTab();
    } }, "Import"))));
}

/* ---- settings */
const SETTING_GROUPS = [
  ["Connections", [["ollama_url", "Ollama URL"], ["comfy_url", "ComfyUI URL"]]],
  ["Models", [["planner_model", "Planner / reviewer (vision)", "model"], ["planner_ctx", "Planner context (tokens)"], ["planner_think", "Show planner reasoning"],
    ["runner_model", "Runner (small) model", "model"], ["runner_mode", "Runner mode", ["lazy", "always", "off"]], ["runner_ctx", "Runner context"]]],
  ["Chat", [["auto_answer_s", "Seconds to wait for your answer before the assistant goes ahead with its own recommendation (0 = never)"], ["auto_answer_max", "Most automatic replies in a row (resets when you speak)"]]],
  ["Critic", [["auto_review", "Review results automatically (vision model checks every shot and re-renders failures; slower, off by default)"], ["max_attempts", "Max attempts per asset (then best-of + needs_review)"], ["critic_crops", "Anatomy check also on zoomed crops of each subject"], ["critic_style_check", "Style consistency check"],
    ["critic_video_checks", "Video checks (anatomy, start_match, identity, motion, morphing, camera)"], ["critic_audio_checks", "Audio content/sync checks on lip-sync clips"], ["storyboard_review", "Storyboard checks after planning"],
    ["final_continuity_review", "Continuity check across cuts at the end"], ["escalate_after", "Escalate when this many shots fail the same consistency check"], ["review_frames", "Frames between first and last frame of a clip"], ["review_max_side", "Image size sent to the critic (px)"]]],
  ["Image models", [["models_dir", "ComfyUI models folder (scanned on start)"], ["auto_route", "Choose the image model automatically per project"], ["fallback_after", "Failed attempts before switching to a fallback model"], ["ref_mode", "Reference images: how to use them", ["auto", "direct", "replace"]]]],
  ["Video LoRAs", [["video_lora_experimental", "Try video LoRAs made for LTX 2.3 on the LTX 2.5 model (look / style LoRAs; untested, so the assistant only uses them when you ask for that look)"]]],
  ["Output", [["aspect", "Default canvas for new projects", ["16:9", "9:16", "1:1"]], ["video_family", "Default video model", ["ltx25", "minimax_h3"]], ["final_audio", "Final audio", ["auto", "master", "clips"]]]],
  ["Audio", [["whisper_python", "Whisper venv python"], ["whisper_model", "Whisper model"]]],
];
async function renderSettings(body) {
  const cfg = (await api("/api/config")).config; let models = [];
  try { models = await api("/api/models"); } catch { /* ollama down */ }
  if (state.tab !== "settings") return;
  const inputs = {};
  for (const [group, fields] of SETTING_GROUPS) {
    const form = h("div", { class: "form2" });
    for (const [key, label, extra] of fields) {
      let el;
      if (typeof cfg[key] === "boolean") el = h("input", { type: "checkbox", checked: cfg[key], style: "width:auto" });
      else if (extra === "model") el = h("select", {}, ...(models.some((m) => m.name === cfg[key]) ? [] : [h("option", { value: cfg[key] }, cfg[key])]), models.map((m) => h("option", { value: m.name, selected: m.name === cfg[key] }, `${m.name} (${m.size_gb} GB${m.caps.includes("vision") ? ", vision" : ""})`)));
      else if (Array.isArray(extra)) el = h("select", {}, extra.map((o) => h("option", { value: o, selected: o === cfg[key] }, o)));
      else el = h("input", { type: typeof cfg[key] === "number" ? "number" : "text", value: Array.isArray(cfg[key]) ? cfg[key].join(", ") : cfg[key] });
      inputs[key] = el; form.append(h("label", {}, label), el);
    }
    body.append(h("div", { class: "card" }, h("h3", {}, group), form));
  }
  body.append(h("button", { class: "primary", onclick: async () => {
    const out = {}; for (const [k, el] of Object.entries(inputs)) out[k] = el.type === "checkbox" ? el.checked : el.value;
    await api("/api/config", { method: "PUT", json: out }); toast("Settings saved"); pollStatus();
  } }, "Save settings"));
}

/* ------------------------------------------------------------------ boot */
function bind() {
  $("#newProject").onclick = newProject;
  $("#sendBtn").onclick = sendMessage;
  const ta = $("#input");
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
  ta.addEventListener("input", autosize);
  ta.addEventListener("input", aaTyping);
  ta.addEventListener("paste", (e) => { const fs = [...(e.clipboardData?.files || [])]; if (fs.length) { e.preventDefault(); uploadFiles(fs); } });
  $("#attachBtn").onclick = () => $("#fileInput").click();
  $("#fileInput").onchange = async (e) => { await uploadFiles([...e.target.files]); e.target.value = ""; };
  const pane = $("#chatPane");
  ["dragenter", "dragover"].forEach((ev) => pane.addEventListener(ev, (e) => { e.preventDefault(); pane.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => pane.addEventListener(ev, (e) => { e.preventDefault(); pane.classList.remove("drag"); }));
  pane.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));
  $$("#tabs button").forEach((b) => (b.onclick = () => { state.tab = b.dataset.tab; state.focus = null; document.body.classList.remove("focus-wide"); renderTab(); }));
  document.addEventListener("focusout", () => setTimeout(() => { if (state.renderLater && !document.activeElement.closest("#tabBody textarea, #tabBody input, #tabBody select")) { state.renderLater = false; refreshProject(); } }, 50));
}
(async function init() {
  bind(); try { state.families = await (await fetch("/api/video_families")).json(); } catch { /* */ }
  await loadProjects();
  const last = localStorage.getItem("pid");
  const target = state.projects.find((p) => p.id === last) || state.projects[0];
  if (target) await selectProject(target.id); else renderAll();
  pollStatus(); setInterval(pollStatus, 3000);
  try {  // a rescan on startup may have found new model files: say so and offer a bake-off
    const r = await (await fetch("/api/registry")).json(); state.registry = r;
    if (r.report && r.report.new && r.report.new.length) toast(`New model files found: ${r.report.new.slice(0, 4).join(", ")} — run a bake-off from the Models tab`);
  } catch { /* */ }
})();
