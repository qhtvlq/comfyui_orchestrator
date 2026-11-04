"use strict";
/* Gated workflow screens: stage bar, brief form, style picker, reference board, keyframe filmstrip, review timeline, queue.
   Depends on app.js globals ($, h, api, state, pfile, toast, fmtT, refreshProject). */

const WF = { data: null, voices: null, script: null, styles: null, refs: null, jobs: [], shots: null, combine: new Set(), loading: false };
const API = (path) => `/api/projects/${state.pid}${path}`;
const post = (path, json = {}) => api(API(path), { json });
/* a change that would redo finished shots answers 409 + the plan: show it, and only repeat the request with confirm when the user agrees */
async function sendConfirm(path, method, json) {
  const go = (extra) => fetch(API(path), { method, headers: { "content-type": "application/json" }, body: JSON.stringify({ ...json, ...extra }) });
  let r = await go({});
  if (r.status === 409) {
    let d = null; try { d = (await r.json()).detail; } catch { /* */ }
    if (d && d.requires_confirmation) {
      const pl = d.plan, ids = [...new Set(pl.stale.map((a) => a.shot).filter(Boolean))];
      if (!confirm(`This redoes ${ids.length} finished shot(s): ${ids.join(", ")}\n${pl.images} image(s), ${pl.clips} clip(s), ${fmtEta(pl.eta_s)}.\n${pl.notes.join("; ")}\n\nEverything else is kept. Go ahead?`)) return null;
      r = await go({ confirm: true });
    } else { toast((typeof d === "string" ? d : JSON.stringify(d)) || r.statusText, true); return null; }
  }
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* */ } toast(m, true); return null; }
  return readJson(r, `${method} ${path}`);
}
/* go back to an earlier step and remove everything made after it (rewind.py); the server describes what goes, the user confirms */
async function rewindTo(target) {
  const go = (confirmed) => fetch(API("/rewind"), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ target, confirm: confirmed }) });
  let r = await go(false), d = null;
  if (r.status === 409) { try { d = (await r.json()).detail; } catch { /* */ } }
  if (d && d.requires_confirmation) {
    const pl = d.plan;
    if (!confirm(`Rewind to ${pl.label}?\n\nThis removes:\n - ${pl.removes.join("\n - ") || "(nothing)"}\n\nKept: ${pl.keeps.join("; ")}\n\n${pl.note}`)) return;
    r = await go(true);
  }
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* */ } toast(m, true); return; }
  WF.view = null; toast("Rewound"); await refreshProject(); renderTab();
}
const fmtEta = (s) => (s < 90 ? `~${Math.round(s)}s` : `~${Math.round(s / 60)} min`);
const fmtDur = (s) => (s < 90 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`);
const bestAttempt = (atts, best) => { const i = best ?? atts.length - 1; return atts[i] && atts[i].file ? atts[i] : [...atts].reverse().find((a) => a.file); };

async function loadWF() {
  if (!state.pid) return;
  WF.loading = true;
  try {
    WF.data = await api(API("/workflow"));
    if (WF.data.workflow === "gated") {
      WF.jobs = await api(API("/jobs"));
      if (WF.data.stage === "script") WF.script = await api(API("/script"));
      if (WF.data.stage === "voices") WF.voices = await api(API("/voices"));
      if (["style", "references"].includes(WF.data.stage) || WF.data.look_bible) WF.styles = await api(API("/styles"));
      if (WF.data.gates && WF.data.gates.style) WF.refs = await api(API("/references"));
    }
    if (WF.view && WF.data && WF.data.workflow === "gated") {            // looking back at a finished step: load what that step showed
      const get = async (key, path) => { try { WF[key] = await api(API(path)); } catch { /* that step has nothing to show */ } };
      if (WF.view === "script") await get("script", "/script");
      if (WF.view === "voices") await get("voices", "/voices");
      if (WF.view === "style") await get("styles", "/styles");
      if (WF.view === "references") await get("refs", "/references");
    }
  } catch { /* toasted */ }
  WF.loading = false;
}

/* a finished step opened from the stage bar is shown as it was left: everything can be read, played and opened, nothing can be changed */
function lockView(node) {
  const lock = () => node.querySelectorAll("button, input, textarea, select").forEach((el) => {
    if (el.closest("[data-keep]")) return;
    if (el.tagName === "TEXTAREA" || (el.tagName === "INPUT" && !["checkbox", "radio", "file", "button", "submit"].includes(el.type))) el.readOnly = true;   // still selectable, so text can be copied
    else el.disabled = true;
  });
  lock();
  new MutationObserver(lock).observe(node, { childList: true, subtree: true });        // parts of a panel arrive after a fetch
}
function chosenStyleCard() {
  const lb = (WF.styles || {}).look_bible || (WF.data || {}).look_bible;
  if (!lb) return h("div", { class: "banner warn" }, h("div", { class: "grow" }, "No style has been chosen for this project."));
  return h("div", { class: "card" }, h("h3", {}, "Chosen style: " + (lb.name || "")),
    h("div", { class: "row", style: "align-items:flex-start;gap:12px;flex-wrap:wrap" },
      lb.style_reference ? h("a", { href: pfile(lb.style_reference), target: "_blank" }, h("img", { src: pfile(lb.style_reference), style: "width:320px;max-width:100%;border-radius:6px" })) : null,
      h("div", { class: "grow", style: "min-width:240px" }, h("div", {}, lb.description || ""),
        h("div", { class: "muted", style: "margin-top:6px" }, "Model: " + (lb.model || "?") + ((lb.loras || []).length ? " + " + lb.loras.map((l) => l.name).join(", ") : "")),
        lb.palette ? h("div", { class: "muted" }, "Palette: " + lb.palette) : null,
        h("div", { class: "muted", style: "margin-top:6px" }, "Words put before every image: " + (lb.prefix || "(none)")),
        h("div", { class: "muted" }, "Words put after every image: " + (lb.suffix || "(none)")),
        lb.negative ? h("div", { class: "muted" }, "Never: " + lb.negative) : null,
        lb.reason ? h("div", { class: "muted", style: "margin-top:6px" }, "Why this model: " + lb.reason) : null)));
}

/* The tab is built OFF-SCREEN and swapped in when it is complete: it needs several fetches, and clearing the tab first made it flash blank on every refresh (every progress event of a running job).
   Only the newest render may swap in. */
let wfRenderSeq = 0;
async function renderWorkflow(body) {
  const seq = ++wfRenderSeq, tmp = h("div", {});
  const keep = body.scrollTop;
  await buildWorkflow(tmp);
  if (seq !== wfRenderSeq || state.tab !== "workflow") return;
  body.replaceChildren(...tmp.childNodes);
  body.scrollTop = keep;
}

async function buildWorkflow(body) {
  const p = state.project;
  if (!p) { body.append(h("div", { class: "muted" }, "Create or select a project to begin.")); return; }
  const stamp = p.id + ":" + (p.updated || "");
  await loadWF();
  if (state.tab !== "workflow" || state.pid !== p.id) return;
  const d = WF.data;
  if (!d || d.workflow !== "gated") { state.tab = "board"; renderTab(); return; }
  const panels = { intake: briefPanel, script: scriptPanel, voices: voicesPanel, style: stylePanel, references: referencesPanel, keyframes: keyframesPanel, clips: keyframesPanel, review: reviewPanel, final: reviewPanel };
  const at = d.stages.findIndex((s) => s.id === d.stage), vi = WF.view ? d.stages.findIndex((s) => s.id === WF.view) : -1;
  if (WF.viewPid !== p.id || vi < 0 || vi >= at) WF.view = null;          // only steps already passed can be looked back at
  WF.viewPid = p.id;
  body.append(stageBar(d), queuePanel());
  if (!WF.view) { const rm = refModeBar(d); if (rm) body.append(rm); }
  if (WF.view) {
    const label = d.stages[vi].label;
    body.append(h("div", { class: "banner", "data-keep": "1" }, h("div", { class: "grow" }, `👁 Looking back at step ${vi + 1}, ${label}, as it was left. Nothing can be changed from here.`
      + ((d.gates || {})[WF.view === "intake" ? "brief" : WF.view] === "skipped" ? " This step was skipped: this project did not need it." : "")),
      ["style", "references", "keyframes", "clips", "review"].includes(WF.view) ? h("button", { title: "Remove everything made after this step and start it over", onclick: () => rewindTo(WF.view) }, `↩ Rewind to ${label} and start over`) : null,
      h("button", { class: "primary", onclick: () => { WF.view = null; renderTab(); } }, `Back to step ${at + 1}, ${d.stages[at].label}`)));
    const box = h("div", {});
    if (WF.view === "style") box.append(chosenStyleCard());
    try { box.append(panels[WF.view]({ ...d, stage: WF.view, awaiting: null })); } catch (e) { box.append(h("div", { class: "muted" }, "This step has nothing to show.")); }
    lockView(box);
    body.append(box);
    return;
  }
  const panel = panels[d.stage];
  if (["keyframes", "clips", "review", "final"].includes(d.stage)) { const rs = referenceStrip(state.project); if (rs) body.append(rs); }
  body.append(panel(d));
  const rendered = (state.project.shots || []).filter((s) => s.stages.keyframe.attempts.some((a) => a.file));
  if (rendered.length && !["keyframes", "clips"].includes(d.stage)) {       // keyframes made earlier or by a re-run show here too, not only at the keyframes stage
    const strip = h("div", { style: "display:flex;gap:8px;overflow-x:auto" });
    rendered.forEach((s) => strip.append(h("div", { class: "card", style: "min-width:200px" }, h("b", {}, s.title || s.id), mediaSlot(s, "keyframe", state.project, ""), shotBadge(s))));
    body.append(h("div", { class: "card" }, h("b", {}, `Keyframes so far (${rendered.length} of ${state.project.shots.length})`)), strip);
  }
  if (d.stale && d.stale.length) body.append(h("div", { class: "card" }, h("b", {}, `${d.stale.length} stale asset(s)`), h("div", { class: "muted" }, d.stale.join(", "))));
}

/* ---------------------------------------------------------------- the references used (shown on every step after they were chosen) */
function referenceImage(e, p) {
  if (e.user_asset) { const a = (p.assets || []).find((x) => x.id === e.user_asset); return a ? { file: a.path, own: true } : null; }
  const st = e.stages && e.stages.keyframe, att = st && st.attempts && st.attempts.length ? st.attempts[st.selected ?? st.attempts.length - 1] : null;
  const c = (e.candidates || []).find((x) => x.id === e.chosen);
  const f = (att && att.file) || (c && c.file);
  return f ? { file: f, thumb: (att && att.thumb) || (c && c.thumb), own: false } : null;
}
function referenceStrip(p) {
  const ents = p.entities || [];
  if (!ents.length) return null;
  const strip = h("div", { style: "display:flex;gap:10px;overflow-x:auto;padding-bottom:4px" });
  for (const e of ents) {
    const im = referenceImage(e, p);
    strip.append(h("div", { style: "min-width:130px;text-align:center" },
      im ? h("a", { href: pfile(im.file), target: "_blank", title: `${e.name} (${e.entity_type})` }, h("img", { src: pfile(im.thumb || im.file), style: "height:120px;border-radius:6px;max-width:170px;object-fit:contain" })) : h("div", { class: "muted", style: "height:120px;display:flex;align-items:center;justify-content:center" }, "no image"),
      h("div", {}, h("b", {}, e.name)), h("div", { class: "muted", style: "font-size:12px" }, ({ character: "👤", location: "📍", prop: "📦" })[e.entity_type] + " " + e.entity_type + (im && im.own ? " · your picture" : ""))));
  }
  return h("details", { class: "card", open: true }, h("summary", {}, h("b", {}, `References used (${ents.length})`), h("span", { class: "muted" }, "  every shot's keyframe is drawn with the ones it lists")), strip);
}

/* ---------------------------------------------------------------- uploaded references: no style, no generated pictures, clips made straight from the user's own pictures (refmode.py) */
function refModeBar(d) {
  const ix = (id) => d.stages.findIndex((s) => s.id === id);
  if (ix(d.stage) > ix("references") || d.workflow !== "gated") return null;
  const sel = h("select", { onchange: async (e) => { const r = await fetch(API("/references_mode"), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode: e.target.value }) });
      if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail; } catch { /* */ } toast(m, true); } else { const j = await r.json(); toast(j.message); }
      await refreshProject(); renderTab(); } },
    h("option", { value: "generate", selected: d.references_mode !== "uploaded" }, "generate the references and a style for me"),
    h("option", { value: "uploaded", selected: d.references_mode === "uploaded" }, "I will upload every reference (no style, nothing generated)"));
  return h("div", { class: "row", style: "margin-bottom:8px;gap:8px", title: "In the second mode the app skips style exploration and image generation: you pick an uploaded picture for each character, location and prop, and every clip is made straight from them (Ingredients LoRA)." },
    h("span", { class: "muted" }, "References:"), sel);
}
function uploadedReferencesPanel(d) {
  const p = state.project, wrap = h("div", {});
  const ents = p.entities || [], pics = (p.assets || []).filter((a) => a.kind === "image" && a.role !== "style");
  const left = ents.filter((e) => !e.user_asset || !pics.some((a) => a.id === e.user_asset));
  const assign = async (eid, aid) => { await api(API(`/entities/${eid}/asset`), { method: "PUT", json: { asset_id: aid || null } }); await refreshProject(); renderTab(); };
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Your references"),
    h("div", { class: "muted" }, "Nothing is drawn in this mode. Below is every character, location and prop the storyboard needs: pick the picture you uploaded for each (or upload one here). When every item has a picture, approve: each clip is then made straight from those pictures (Ingredients LoRA, up to 6 s per shot)."),
    !ents.length ? h("div", { class: "muted", style: "margin-top:6px" }, "The assistant is drafting the storyboard and the list of items…") : null,
    h("div", { class: "row", style: "margin-top:8px;gap:8px" },
      h("button", { disabled: !left.length || !pics.length, title: "Match pictures to items by their file names", onclick: async () => { const r = await post("/references/suggest"); toast(Object.keys(r.assigned).length ? `Matched ${Object.keys(r.assigned).length} by name` + (r.left.length ? `; still to pick: ${r.left.join(", ")}` : "") : "Nothing matched by name: pick them below", !Object.keys(r.assigned).length); await refreshProject(); renderTab(); } }, "Match by file name"),
      h("button", { class: "primary", disabled: !ents.length || !!left.length || state.busy, title: left.length ? "Pick a picture for: " + left.map((e) => e.name).join(", ") : "", onclick: async () => { try { await api(API("/gate/references/approve"), { method: "POST" }); toast("Approved: making the clips"); refreshProject(); } catch { /* toasted */ } } }, "Approve and make the clips"))));
  for (const e of ents) {
    const cur = pics.find((a) => a.id === e.user_asset);
    const sel = h("select", { onchange: (ev) => assign(e.id, ev.target.value) }, h("option", { value: "" }, "— pick a picture —"), ...pics.map((a) => h("option", { value: a.id, selected: a.id === e.user_asset }, `${a.name} (${a.id})`)));
    const up = h("input", { type: "file", accept: "image/*", style: "display:none", onchange: async (ev) => { const f = ev.target.files[0]; if (!f) return; toast("Uploading…"); const fd = new FormData(); fd.append("file", f); fd.append("role", "reference");
      const a = await api(`/api/projects/${state.pid}/assets`, { method: "POST", body: fd }); await assign(e.id, a.id); } });
    wrap.append(h("div", { class: "card" }, h("div", { class: "row", style: "gap:12px;align-items:flex-start" },
      cur ? h("a", { href: pfile(cur.path), target: "_blank" }, h("img", { src: pfile(cur.path), style: "height:120px;max-width:170px;object-fit:contain;border-radius:6px" })) : h("div", { class: "muted", style: "width:120px;height:120px;display:flex;align-items:center;justify-content:center;border:1px dashed var(--muted,#888);border-radius:6px" }, "no picture"),
      h("div", { class: "grow" }, h("div", {}, h("b", {}, e.name), h("span", { class: "muted" }, ` (${e.entity_type})`), cur ? h("span", { class: "st done", style: "margin-left:8px" }, "✓") : h("span", { class: "st pending", style: "margin-left:8px" }, "pick one")),
        h("div", { class: "muted", style: "margin:4px 0" }, (e.visual || "").slice(0, 220)),
        h("div", { class: "row", style: "gap:6px" }, sel, h("button", { class: "small", onclick: () => up.click() }, "📤 Upload one"), up)))));
  }
  return wrap;
}

/* ---------------------------------------------------------------- stage bar */
function stageBar(d) {
  const idx = d.stages.findIndex((s) => s.id === d.stage);
  const bar = h("div", { class: "row", style: "gap:4px;margin-bottom:10px;flex-wrap:wrap" });
  d.stages.forEach((s, i) => bar.append(h("span", { class: "pill",
    style: `opacity:${i > idx ? 0.45 : 1};${i === idx ? "outline:2px solid var(--accent,#6aa);" : ""}${i <= idx ? "cursor:pointer;" : ""}${WF.view === s.id ? "outline:2px dashed var(--accent,#6aa);" : ""}`,
    title: i < idx ? "Click to look at this step as it was left (read-only)" : i === idx ? "The current step" : "Not reached yet",
    onclick: i <= idx ? () => { WF.view = i === idx ? null : s.id; renderTab(); } : null },
    `${i + 1}. ${s.label}`, d.gates && d.gates[({ intake: "brief", script: "script", voices: "voices", style: "style", references: "references", keyframes: "keyframes" })[s.id]] ? " ✓" : "")));
  return bar;
}

/* ---------------------------------------------------------------- queue */
function jobLabel(j) {
  const skew = (state.project && state.project.server_now ? state.project.server_now - Date.now() / 1000 : 0);
  const run = j.status === "running" && j.started ? Math.max(0, Date.now() / 1000 + skew - j.started) : null;
  const slow = run != null && j.est_s && run > j.est_s * 1.5;
  return `${j.kind} · ${j.status}` + (run != null ? ` ${fmtDur(run)} so far` : "") + ` · ${run != null ? "usually" : "about"} ${fmtEta(j.est_s || 0).replace("~", "")}` + (slow ? " · taking longer than usual" : "");
}
if (!window.__jobClock) {                        // the "so far" time keeps counting between refreshes
  window.__jobClock = setInterval(() => {
    for (const el of document.querySelectorAll("[data-job]")) {
      const j = (typeof WF !== "undefined" && WF.jobs || []).find((x) => x.id === el.dataset.job);
      if (j && j.status === "running" && el.firstChild) el.firstChild.textContent = jobLabel(j);
    }
  }, 5000);
}
function queuePanel() {
  const live = WF.jobs.filter((j) => ["queued", "running", "paused"].includes(j.status));
  if (!live.length) return h("div", {});
  const loaded = state.status ? state.status.vram.ollama_loaded.map((m) => m.name).join(", ") || "none" : "?";
  const box = h("div", { class: "card" }, h("h3", {}, "Queue"), h("div", { class: "muted" }, `Loaded in Ollama: ${loaded}`));
  for (const j of live) {
    box.append(h("div", { class: "row", style: "margin-top:4px" },
      h("span", { class: "grow jobline", "data-job": j.id, title: j.est_basis || "" }, jobLabel(j), j.note ? ` · ${j.note}` : ""),
      j.status === "paused" ? h("button", { class: "small", onclick: async () => { await api(API(`/jobs/${j.id}/resume`), { method: "POST" }); renderTab(); } }, "Resume")
        : h("button", { class: "small", onclick: async () => { await api(API(`/jobs/${j.id}/pause`), { method: "POST" }); renderTab(); } }, "Pause"),
      h("button", { class: "small danger", onclick: async () => { await api(API(`/jobs/${j.id}/cancel`), { method: "POST" }); renderTab(); } }, "Cancel")));
  }
  return box;
}

/* ---------------------------------------------------------------- Gate 0: brief */
function briefPanel(d) {
  const b = d.brief || {};
  const f = {};
  const field = (key, label, el) => h("label", { class: "fld" }, h("div", { class: "muted" }, label), (f[key] = el));
  const ta = (v, rows = 2) => h("textarea", { rows, style: "width:100%" }, v || "");
  const card = h("div", { class: "card" }, h("h3", {}, "Brief"),
    h("div", { class: "muted" }, "Review what the planner understood. Edit anything, then approve to start style exploration."),
    field("premise", "Premise", ta(b.premise, 3)), field("tone", "Tone", ta(b.tone, 1)), field("audience", "Audience", ta(b.audience, 1)),
    field("target_length_s", "Target length (seconds)", h("input", { type: "number", value: b.target_length_s ?? "" })),
    field("aspect", "Aspect", h("select", {}, ["16:9", "9:16", "1:1"].map((a) => h("option", { value: a, selected: (b.aspect || "16:9") === a }, a)))),
    field("must_have", "Must have (one per line)", ta((b.must_have || []).join("\n"), 3)), field("avoid", "Avoid (one per line)", ta((b.avoid || []).join("\n"), 3)),
    h("div", { class: "row", style: "margin-top:8px" },
      h("button", { onclick: async () => { await api(API("/brief/draft"), { method: "POST" }); toast("Brief re-drafted from the conversation"); renderTab(); } }, "Draft from chat"),
      h("button", { onclick: save }, "Save"),
      h("button", { class: "primary", disabled: state.busy, onclick: async () => { await save(); await api(API("/gate/brief/approve"), { method: "POST" }); toast("Brief approved — generating style samples"); refreshProject(); } }, "Approve brief")));
  async function save() {
    const json = {}; for (const k of Object.keys(f)) json[k] = f[k].value;
    await api(API("/brief"), { method: "PUT", json }); toast("Saved");
  }
  return card;
}

/* ---------------------------------------------------------------- Gate 1: style picker */
function stylePanel(d) {
  const st = WF.styles || { rounds: [] };
  const wrap = h("div", {});
  const samples = st.rounds.flatMap((r) => r.samples.map((s) => ({ ...s, round: r })));
  const noteIn = h("input", { placeholder: "optional note, e.g. less saturated", style: "flex:1" });
  const combIn = h("input", { placeholder: "Combine: palette from #2, lighting from #4", style: "flex:1" });
  const idOf = (s) => s.id;
  const srefs = (state.project.assets || []).filter((x) => x.kind === "image" && x.role === "style"), ana = st.reference_analysis;
  const refIn = h("input", { type: "file", accept: "image/*", multiple: true, style: "display:none", onchange: async (e) => { await uploadFiles([...e.target.files], "style"); e.target.value = ""; toast("Style reference added: regenerate the styles to use it"); refreshProject(); renderTab(); } });
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Style reference"),
    srefs.length ? h("div", { class: "row", style: "align-items:flex-start;gap:12px;flex-wrap:wrap" },
      h("div", { style: "display:flex;gap:6px" }, srefs.map((x) => h("a", { href: pfile(x.path), target: "_blank" }, h("img", { src: pfile(x.path), style: "height:110px;border-radius:6px" })))),
      ana ? h("div", { class: "grow", style: "min-width:240px" }, h("b", {}, ana.name), h("div", { class: "muted" }, ana.description), h("div", { class: "muted", style: "margin-top:4px" }, "Rendering: " + ana.rendering), h("div", { class: "muted" }, "Palette: " + ana.palette + " · Lighting: " + ana.lighting),
        h("div", { class: "muted" }, "Distinctive: " + (ana.distinctive || []).join("; ")), h("div", { class: "muted", style: "margin-top:4px" }, "Words worked out from it: " + ana.prefix + " … " + ana.suffix),
        ana.source ? h("details", { style: "margin-top:6px", open: true }, h("summary", { class: "muted" }, "ℹ The picture's own recipe was found in the file"),
          h("div", { class: "muted", style: "font-size:12px;white-space:pre-wrap" }, ana.source.recipe),
          ana.source.matched && ana.source.matched.model_id ? h("div", { class: "st done", style: "margin-top:4px", title: "The faithful sample is drawn with this very model, LoRAs and sampler settings" }, `✓ installed here: ${ana.source.matched.model_id}` + (ana.source.matched.loras.length ? " + " + ana.source.matched.loras.map((l) => l.id).join(", ") : "") + " → style 1 uses them") : null,
          ana.source.matched && ana.source.matched.missing.length ? h("div", { class: "st failed", style: "margin-top:4px" }, "not installed here: " + ana.source.matched.missing.join(", ")) : null) : null)
        : h("div", { class: "muted grow" }, "Qwen studies this picture when the styles are generated: style 1 reproduces it as closely as it can, the others are close variations, and every take is compared with it."))
      : h("div", { class: "muted" }, "Optional: upload an image in the style you want the film to be in. Qwen reverse-engineers its look and tries to reproduce it (you can also mark any uploaded image as a style reference in the Assets tab)."),
    h("div", { class: "row", style: "margin-top:6px" }, h("button", { onclick: () => refIn.click() }, srefs.length ? "Add another style reference" : "🎨 Upload a style reference"), refIn)));
  const rmode = st.mode || (srefs.length ? "?" : "none");
  const modeText = { recipe: "Your reference's own recipe was read from the file and the model is installed here, so there is ONE sample: a new scene drawn with that same workflow (model, LoRAs, settings).",
    attempts: "No usable recipe could be read from your reference (none in the file, or its model is not installed here), so these are DIFFERENT ATTEMPTS at recreating its look, each with a different image model. Choose the one closest to what you want." }[rmode];
  if (srefs.length && modeText) wrap.append(h("div", { class: "banner" }, h("div", { class: "grow" }, "🎨 " + modeText),
    h("button", { class: "small", title: "Ignore the reference and propose several clearly different styles instead", onclick: async () => { await post("/styles/regenerate", { n: 4, note: "", free: true }); toast("Generating other styles"); renderTab(); } }, "Show me other styles instead")));
  if (!srefs.length && (state.project.assets || []).some((x) => x.kind === "image" && x.role !== "style") && !samples.length) wrap.append(h("div", { class: "muted", style: "margin-bottom:6px" }, "If one of your uploaded pictures is a style reference, mark it in the Assets tab or tell Qwen in the chat; the styles are then made from it."));
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Style exploration"),
    st.scene ? h("div", { class: "muted" }, "Every sample shows the same scene: " + st.scene) : null,
    h("div", { class: "row", style: "margin-top:6px" }, noteIn,
      samples.length ? h("button", { onclick: async () => { await post("/styles/regenerate", { n: 4, note: noteIn.value }); toast(`Regenerating all styles (${fmtEta(4 * 45)})`); renderTab(); } }, "Regenerate all")
        : h("button", { class: "primary", onclick: async () => { await post("/styles/start", { n: 4, note: noteIn.value }); toast("Generating 4 styles"); renderTab(); } }, srefs.length && st.mode !== "none" ? "Generate from my reference" : "Generate 4 styles")),
    samples.length >= 2 ? h("div", { class: "row", style: "margin-top:6px" }, combIn,
      h("button", { disabled: WF.combine.size < 2, title: "Tick two or more cards first", onclick: async () => { await post("/styles/combine", { sample_ids: [...WF.combine], instruction: combIn.value }); WF.combine.clear(); renderTab(); } }, "Combine ticked")) : null));
  const grid = h("div", { style: "display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px" });
  for (const s of samples.slice().reverse()) {
    const a = bestAttempt(s.attempts, s.best);
    const fb = h("input", { placeholder: "Like this, but change…", style: "width:100%" });
    const route = h("select", {}, h("option", { value: "edit" }, "Edit (small change)"), h("option", { value: "regenerate" }, "Regenerate from revised prompt"));
    grid.append(h("div", { class: "card" },
      h("label", { class: "row" }, h("input", { type: "checkbox", checked: WF.combine.has(idOf(s)), onchange: (e) => { e.target.checked ? WF.combine.add(idOf(s)) : WF.combine.delete(idOf(s)); } }), h("b", {}, `#${idOf(s)} ${s.name}`), st.chosen === idOf(s) ? h("span", { class: "st done", style: "margin-left:6px" }, "✓ chosen") : null),
      a ? h("a", { href: pfile(a.file), target: "_blank" }, h("img", { src: pfile(a.thumb || a.file), style: "width:100%;border-radius:6px", title: criticTip(a) })) : h("div", { class: "muted" }, "rendering…"),
      a && !a.review ? h("div", { class: "st pending" }, "⏳ rendered, being checked…") : null,
      (s.refs || []).length ? h("div", { class: "muted", title: "Your uploaded picture(s) are swapped into this sample so the item looks like the real one" }, "📎 uses your picture: " + s.refs.map((r) => r.label).join(", ")
        + (a && a.swapped && a.swapped.length ? " ✓ swapped in" : a && a.swap_skipped ? " — " + a.swap_skipped : a && a.swap_rejected ? " — " + a.swap_rejected : a && a.swap_error ? " — swap failed, plain picture kept" : " — not swapped in"),
        a && a.swap_candidate ? h("span", {}, " ", h("a", { href: pfile(a.swap_candidate), target: "_blank" }, "view the swap anyway")) : null) : null,
      a && a.review && (a.review.issues || []).some((x) => /^\[scene\]/.test(x)) ? h("div", { class: "st failed", title: "The picture does not show everything in the scene, so it is not a fair sample of this style" }, "⚠ " + a.review.issues.filter((x) => /^\[scene\]/.test(x)).map((x) => x.replace("[scene] ", "")).join("; ")) : null,
      a && a.compare && a.compare.style_match ? h("div", { class: "muted", title: "Qwen's rating of how closely this look matches your style reference" }, `🎨 match to your reference: ${a.compare.style_match}/10`) : null,
      s.from_reference ? h("div", { class: "st done", title: "This sample reproduces your style reference as faithfully as it can" }, "= your reference") : null,
      (s.takes || 0) > 1 ? h("div", { class: "muted", title: "The same prompt was drawn several times with different seeds; Qwen compared the takes and picked this one" }, `🎯 best of ${s.takes} takes` + (s.pick_reason ? ": " + s.pick_reason : "")) : null,
      (s.takes || 0) > 1 ? h("div", { class: "row", style: "gap:4px;margin:2px 0" }, s.attempts.map((x, i) => x.file && i !== (s.best ?? -1) ? h("a", { href: pfile(x.file), target: "_blank", title: "Another take (click to open). Qwen judged it worse" + ((x.compare && (x.compare.missing || []).length) ? ": missing " + x.compare.missing.join(", ") : "") + ((x.compare && (x.compare.defects || []).length) ? ". Flaws: " + x.compare.defects.join("; ") : "") },
        h("img", { src: pfile(x.thumb || x.file), style: "height:44px;border-radius:4px;opacity:.85" })) : null)) : null,
      h("div", { class: "muted" }, s.description), h("div", { class: "muted" }, s.model, s.loras && s.loras.length ? " + " + s.loras.map((l) => l.name).join(", ") : ""),
      s.flagged || s.status === "needs_review" ? h("div", { class: "st failed" }, "⚑ critic flagged — check closely") : null,
      h("div", { class: "row", style: "margin-top:6px" }, h("button", { class: "primary small", disabled: !a || state.busy, onclick: async () => {
        await post(`/styles/${idOf(s)}/choose`, {}); toast("Style approved — look locked, drafting the storyboard"); refreshProject(); } }, "Choose this one")),
      fb, route, h("button", { class: "small", onclick: async () => { if (!fb.value.trim()) return toast("Say what to change", true);
        await post(`/styles/${idOf(s)}/revise`, { feedback: fb.value, route: route.value, n: 3 }); toast("Making 3 variations"); renderTab(); } }, "Make variations")));
  }
  wrap.append(grid);
  return wrap;
}
function criticTip(a) {
  const r = a.review; if (!r) return "";
  return `${r.verdict || ""}: ` + (r.issues || []).map((i) => (typeof i === "string" ? i : `${i.problem || i.issue || JSON.stringify(i)}${i.location ? " @ " + i.location : ""}`)).join("; ");
}

/* ---------------------------------------------------------------- Gate 2: storyboard text + reference board */
function referencesPanel(d) {
  if (d.references_mode === "uploaded") return uploadedReferencesPanel(d);
  const wrap = h("div", {});
  const refs = WF.refs;
  const sbBox = h("div", { class: "card" }, h("h3", {}, "Storyboard and references (text first)"));
  api(API("/storyboard")).then((sb) => {
    if (!sb.shots.length) sbBox.append(h("div", { class: "muted" }, "The planner is drafting the storyboard…"), h("button", { onclick: async () => { await post("/storyboard/draft"); renderTab(); } }, "Draft storyboard"));
    sb.shots.forEach((s, i) => sbBox.append(h("div", { class: "muted" }, `${i + 1}. ${s.keyframe_prompt}`, s.entities && s.entities.length ? `  [${s.entities.join(", ")}]` : "")));
    sbBox.append(h("div", { class: "muted", style: "margin-top:6px" }, "Edit shots or references in the Storyboard tab or by asking in the chat. A reference is anything appearing in more than one shot."));
  });
  wrap.append(sbBox);
  styleWordsCard(wrap);
  const startBtn = h("button", { class: "primary", disabled: state.busy, onclick: async () => { await post("/references/start"); toast("Generating 3 options per reference"); renderTab(); } }, "Generate references");
  wrap.append(h("div", { class: "row", style: "margin-bottom:8px" }, startBtn,
    h("button", { class: "primary", disabled: !(refs && refs.can_approve), title: refs && refs.can_approve ? "" : "Choose an image for every reference first",
      onclick: async () => { await api(API("/gate/references/approve"), { method: "POST" }); toast("References approved — generating keyframes"); refreshProject(); } }, "Approve all references")));
  if (!refs) return wrap;
  for (const r of refs.rows) {
    const fb = h("input", { placeholder: "Feedback for new options…", style: "flex:1" });
    wrap.append(h("div", { class: "card" },
      h("div", { class: "row" }, h("b", { class: "grow" }, `${r.name} (${r.type})`), r.chosen ? h("span", { class: "st done" }, "chosen ✓") : h("span", { class: "st pending" }, "choose one")),
      h("div", { style: "display:flex;gap:8px;overflow-x:auto;margin:6px 0" }, r.candidate_list.map((c) => h("div", { style: `min-width:170px;${c.id === r.chosen_id ? "outline:3px solid var(--good,#4a4);border-radius:6px" : ""}` },
        h("a", { href: pfile(c.file), target: "_blank" }, h("img", { src: pfile(c.thumb || c.file), style: "width:170px;border-radius:6px", title: criticTip(c) })),
        c.pending ? h("div", { class: "st pending", title: "All the pictures are rendered first; the critic then checks them one by one. This one may still be redrawn." }, "⏳ rendered, being checked…") : null,
        c.flagged ? h("div", { class: "st failed" }, "⚑ needs review") : null,
        h("div", { class: "row" },
          h("button", { class: "small", disabled: !!c.pending, onclick: async () => { await post(`/references/${r.id}/choose`, { candidate_id: c.id }); renderTab(); } }, "Choose"),
          h("button", { class: "small", title: "3 small variations of this one", onclick: async () => { await post(`/references/${r.id}/vary`, { candidate_id: c.id }); toast("Making 3 variations"); renderTab(); } }, "Vary"),
          h("button", { class: "small", title: "Change one specific thing (edit model)", onclick: async () => { const t = prompt("What should change?"); if (!t) return; await post(`/references/${r.id}/edit`, { candidate_id: c.id, text: t }); renderTab(); } }, "Edit"))))),
      r.user_asset ? (() => { const a = (state.project.assets || []).find((x) => x.id === r.user_asset); return a ? h("div", { style: "margin:6px 0" }, h("a", { href: pfile(a.path), target: "_blank" }, h("img", { src: pfile(a.path), style: "height:150px;border-radius:6px" })),
        h("div", { class: "muted" }, "Your own picture is this reference: nothing is generated for it.")) : null; })() : null,
      !r.candidate_list.length && !r.user_asset ? h("div", { class: "muted" }, "No options yet") : null,
      r.feedback.length ? h("div", { class: "muted" }, "Feedback so far: " + r.feedback.join(" · ")) : null,
      h("div", { class: "row" }, fb, h("button", { class: "small", onclick: async () => { if (!fb.value.trim()) return; await post(`/references/${r.id}/regenerate`, { feedback: fb.value }); toast("Regenerating with your feedback"); renderTab(); } }, "Regenerate with feedback"),
        r.user_asset ? null : ownImageButton("📤 Replace with my image", `/references/${r.id}/upload`, {}, "Use a picture of your own for this reference: it becomes one more option and is chosen at once. Anything already drawn from the old one is redone after you confirm."))));
  }
  return wrap;
}

/* ---------------------------------------------------------------- stages 3 and 4: filmstrip */
function keyframesPanel(d) {
  const p = state.project;
  const wrap = h("div", {});
  wrap.append(h("div", { class: "card" }, h("h3", {}, d.stage === "keyframes" ? "Keyframes" : "Video clips"),
    h("div", { class: "muted" }, "The critic checks every image and clip; failures are regenerated automatically (up to 4 tries) and anything it could not fix is flagged ⚑."),
    h("label", { class: "row", style: "margin-top:6px" }, h("input", { type: "checkbox", checked: d.auto_continue, onchange: async (e) => { await post("/auto_continue", { value: e.target.checked }); renderTab(); } }), "Continue to video automatically (no pause after keyframes)"),
    d.awaiting === "keyframe_checkpoint" ? h("div", { class: "banner warn", style: "margin-top:8px" }, h("div", { class: "grow" }, "Keyframes are done. Look them over, then continue to video."),
      h("button", { class: "primary", onclick: async () => { await post("/keyframes/continue"); toast("Rendering clips"); renderTab(); } }, "Continue to video")) : null,
    d.stage === "keyframes" && !d.awaiting && p.shots.some((s) => s.kind === "video" && s.continuity !== "ingredients" && !s.stages.keyframe.attempts.length) && !WF.jobs.some((j) => ["queued", "running"].includes(j.status))
      ? h("button", { style: "margin-top:8px;margin-left:8px", title: "Skip the keyframes: each video shot is made straight from its reference pictures laid out on one sheet (Ingredients LoRA, up to about 6 s per shot). Shots that are longer, or stills, are left as they are.",
          onclick: async () => { const ids = p.shots.filter((s) => s.kind === "video" && s.duration <= 6 && (s.entities || []).length).map((s) => s.id); if (!ids.length) return toast("No shot is eligible: it needs a video shot of at most 6 s that lists its references", true);
            if (!confirm(`Make ${ids.length} shot(s) straight from their references (no keyframe): ${ids.join(", ")}?`)) return;
            for (const id of ids) await api(`/api/projects/${state.pid}/shots/${id}`, { method: "PATCH", json: { continuity: "ingredients" } });
            await post("/keyframes/start"); toast("Done: those shots skip their keyframes"); await refreshProject(); renderTab(); } }, "🧩 Make clips straight from the references") : null,
    d.stage === "keyframes" && !d.awaiting && !WF.jobs.some((j) => ["queued", "running"].includes(j.status)) ? h("button", { class: "primary", style: "margin-top:8px", onclick: async () => { await post("/keyframes/start"); renderTab(); } }, "Generate keyframes") : null));
  if (d.reconcile && d.reconcile.length) wrap.append(h("div", { class: "card" }, h("b", {}, "Prompts adjusted to match the approved references"),
    d.reconcile.map((r) => h("div", { class: "muted", style: "margin-top:4px" }, `${r.shot}: ${r.conflicts.join("; ")}`))));
  const strip = h("div", { style: "display:flex;gap:8px;overflow-x:auto" });
  for (const s of p.shots) {
    strip.append(h("div", { class: "card", style: "min-width:200px" }, h("div", { class: "row" }, h("b", { class: "grow" }, s.title || s.id), focusButton(s)), mediaSlot(s, "keyframe", p, ""), s.kind !== "image" && d.stage !== "keyframes" ? mediaSlot(s, "video", p, "") : null, shotBadge(s), keyframeTakes(s), keyframePrompts(s),
      h("div", { style: "margin-top:4px" }, ownImageButton("📤 Use my image", `/shots/${s.id}/keyframe/upload`, {}, "Use a picture of your own as this shot's keyframe (cropped to the project's frame). The clip made from the old keyframe is redone after you confirm."))));
  }
  wrap.append(strip);
  return wrap;
}
/* The prompts behind a shot's keyframe: the one it will be drawn from, and for every attempt what was asked and what was actually sent to the model. */
function keyframePrompts(s) {
  const atts = s.stages.keyframe.attempts, cur = s.stages.keyframe.selected ?? atts.length - 1;
  const block = (label, text) => text ? h("div", { style: "margin-top:4px" }, h("span", { class: "muted" }, label), h("div", { style: "white-space:pre-wrap;user-select:text;font-size:12px" }, text)) : null;
  return h("details", { style: "margin-top:6px" }, h("summary", { class: "muted" }, "Prompts"),
    block("Keyframe prompt (next render)", s.keyframe_prompt),
    atts.map((a, i) => h("div", { style: "margin-top:8px;padding-top:6px;border-top:1px solid var(--line)" },
      h("b", {}, `#${a.n}${i === cur ? " (in use)" : ""}${a.file ? "" : " — no picture"}`),
      block("Asked", a.prompt),
      a.sent_prompt && a.sent_prompt !== a.prompt ? block("Sent to the model", a.sent_prompt) : null,
      block("Negative", a.negative), block("Error", a.error),
      a.review && (a.review.issues || []).length ? block("Critic", a.review.issues.join("\n")) : null)));
}
/* Every keyframe attempt of a shot, including the ones the critic rejected: click one to use it instead (the clip made from the old one is redone). */
function keyframeTakes(s) {
  const st = s.stages.keyframe, atts = st.attempts;
  if (!atts.some((a) => a.file) || atts.length < 2 && st.selected != null) return null;
  const cur = st.selected ?? atts.length - 1, busy = ["running", "generated"].includes(st.status);
  return h("details", { style: "margin-top:6px" }, h("summary", { class: "muted" }, `${atts.filter((a) => a.file).length} take(s) — pick another`),
    h("div", { class: "attempts" }, atts.map((a, i) => a.file ? h("div", { class: "attempt" + (i === cur ? " sel" : ""), style: busy ? "opacity:.5;cursor:not-allowed" : "",
      title: (busy ? "This keyframe is being rendered or reviewed right now. " : "Use this take. ") + ((a.review && a.review.issues) || []).join("\n"),
      onclick: async () => { if (busy) return toast("This keyframe is being rendered right now: pick a take when it has finished", true);
        await post(`/shots/${s.id}/revert`, { stage: "keyframe", attempt: a.n }); await refreshProject(); renderTab(); } },
      h("a", { href: pfile(a.file), target: "_blank", onclick: (e) => e.stopPropagation() }, h("img", { src: pfile(a.thumb || a.file), loading: "lazy" })),
      h("div", { class: "m" }, `#${a.n} ${a.review ? (a.review.verdict === "pass" ? "✓" : "✗ " + (a.review.failed_check || "")) : "unreviewed"}`)) : null)));
}
function shotBadge(s) {
  const flag = ["keyframe", "video"].filter((k) => s.stages[k].unresolved);
  const ok = s.stages.keyframe.status === "done" && (s.kind === "image" || s.stages.video.status === "done");
  return h("span", { class: "st " + (flag.length ? "failed" : ok ? "done" : s.stages.keyframe.status), title: flag.length ? "The critic could not fully fix: " + flag.join(", ") : "" },
    flag.length ? "⚑ needs review" : ok ? "passed" : s.stages.keyframe.status);
}

/* ---------------------------------------------------------------- stage 5: review timeline */
function reviewPanel(d) {
  const p = state.project;
  const wrap = h("div", {});
  if (p.final) wrap.append(h("div", { class: "card" }, h("h3", {}, "Final cut"), h("video", { class: "final", controls: true, src: pfile(p.final, p.final_t) })));
  const flagged = p.shots.filter((s) => s.stages.keyframe.unresolved || s.stages.video.unresolved).length;
  wrap.append(h("div", { class: "banner" + (flagged ? " warn" : "") }, h("div", { class: "grow" }, flagged ? `${flagged} shot(s) flagged ⚑ — approve them as they are, or ask for changes.` : "Review each shot, then approve to assemble."),
    h("button", { onclick: async () => { const t = prompt("Describe the new shot (keyframe prompt):"); if (!t) return; await post("/shots", { after: p.shots[p.shots.length - 1]?.id, keyframe_prompt: t, motion_prompt: t }); renderTab(); } }, "Add shot"),
    h("button", { title: "Write the whole film as a NEW project folder for the Velorn editor: every shot in order, dialogue / effects / music on their own tracks, a marker per shot. Nothing is overwritten.", onclick: async () => {
      toast("Exporting to Velorn…"); try { const r = await post("/export/velorn", {}); alert(`Exported to Velorn:\n${r.path}\n\n${r.shots} shots, ${r.seconds}s, ${r.clips} clips.\nIn Velorn use "Open project" and pick that folder.\n\n${(r.notes || []).join("\n")}`); } catch (e) { toast(String(e.message || e), true); } } }, "Export to Velorn"),
    h("button", { class: "primary", disabled: d.stage !== "review" || state.busy, onclick: async () => { await post("/review/approve"); toast("Assembling"); renderTab(); } }, "Approve and assemble")));
  const audioBox = h("div", {});
  audioPanel(audioBox);
  wrap.append(audioBox);
  const line = h("div", { style: "display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px" });
  p.shots.forEach((s, i) => {
    const kvs = s.stages.keyframe.attempts, vs = s.stages.video.attempts;
    const hist = (stage, atts) => atts.length > 1 ? h("select", { title: "Earlier versions", onchange: async (e) => { if (!e.target.value) return; await post(`/shots/${s.id}/revert`, { stage, attempt: +e.target.value }); renderTab(); } },
      h("option", { value: "" }, `${stage}: ${atts.length} versions`), atts.filter((a) => a.file).map((a) => h("option", { value: a.n }, `v${a.n} ${a.review ? a.review.verdict : ""}${a.stale ? " (stale)" : ""}`))) : null;
    line.append(h("div", { class: "card" },
      h("div", { class: "row" }, h("b", { class: "grow" }, `${i + 1}. ${s.title || s.id}`), shotBadge(s), focusButton(s)),
      mediaSlot(s, "keyframe", p, ""), s.kind !== "image" ? mediaSlot(s, "video", p, "") : null, hist("keyframe", kvs), hist("video", vs),
      s.trim ? h("div", { class: "muted" }, `trimmed ${s.trim[0]}–${s.trim[1]}s (original kept)`) : null,
      h("div", { class: "row", style: "flex-wrap:wrap;margin-top:6px" },
        h("button", { class: "small", onclick: async () => { await post(`/shots/${s.id}/approve`); toast("Approved"); renderTab(); } }, "Approve"),
        h("button", { class: "small", onclick: async () => { await post(`/shots/${s.id}/reject`); renderTab(); } }, "Reject"),
        h("button", { class: "small", onclick: () => requestChange(s) }, "Request change"),
        h("button", { class: "small", onclick: () => regenerateShot(s) }, "New seed"),
        ownImageButton("📤 Use my image", `/shots/${s.id}/keyframe/upload`),
        h("button", { class: "small", disabled: i === 0, onclick: () => move(p, i, -1) }, "↑"),
        h("button", { class: "small", disabled: i === p.shots.length - 1, onclick: () => move(p, i, 1) }, "↓"),
        s.kind !== "image" ? h("button", { class: "small", onclick: async () => { const a = prompt("Trim start (s)", s.trim ? s.trim[0] : 0); if (a == null) return; const b = prompt("Trim end (s)", s.trim ? s.trim[1] : s.duration); if (b == null) return; await post(`/shots/${s.id}/trim`, { start: +a, end: +b }); renderTab(); } }, "Trim") : null,
        h("button", { class: "small danger", onclick: async () => { if (confirm(`Delete ${s.title || s.id}? Nothing is regenerated.`)) { await api(API(`/shots/${s.id}`), { method: "DELETE" }); renderTab(); } } }, "Delete"))));
  });
  wrap.append(line);
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Project-level changes"), h("div", { class: "row" },
    h("button", { onclick: () => changeLook() }, "Change the look…"),
    h("button", { onclick: async () => { const ents = p.entities || []; const id = prompt("Which reference to redo? " + ents.map((e) => e.id + "=" + e.name).join(", ")); if (!id) return; await confirmPlan({ type: "swap_reference", entity_id: id }, "Swap reference"); } }, "Swap a reference…"))));
  return wrap;
}
async function move(p, i, dir) {
  const order = p.shots.map((s) => s.id); [order[i], order[i + dir]] = [order[i + dir], order[i]];
  await post("/shots/reorder", { order }); renderTab();
}
async function requestChange(s) {
  const text = prompt("What should change in this shot?"); if (!text) return;
  toast("Working out what to redo…");
  const prop = await post(`/shots/${s.id}/request_change`, { text });
  const verb = { edit_keyframe: "edit the keyframe", regenerate_keyframe: "regenerate the keyframe (and then the clip)", regenerate_clip: "regenerate only the clip" }[prop.action];
  const pl = prop.plan;
  if (confirm(`I will ${verb}.\n${prop.why}\n\n${pl.count} asset(s) will be redone, ${fmtEta(pl.eta_s)}.\nOlder versions are kept.\n\nGo ahead?`)) { await post(`/shots/${s.id}/confirm_change`); toast("Started"); renderTab(); }
}
async function regenerateShot(s) {
  const stage = s.kind === "image" ? "keyframe" : "clip";
  const r = await post(`/shots/${s.id}/regenerate`, { stage });
  if (confirm(`Regenerate the ${stage} with a new seed? ${fmtEta(r.plan.eta_s)}. The current version stays in the history.`)) { await post(`/shots/${s.id}/regenerate`, { stage, confirm: true }); renderTab(); }
}
async function confirmPlan(change, label) {
  const pl = await api(API("/change/plan"), { json: change });
  if (confirm(`${label}: ${pl.images} image(s) and ${pl.clips} clip(s) will be redone, ${fmtEta(pl.eta_s)}.\n${pl.notes.join("; ")}\n\nProceed?`)) { await post("/change/apply", { ...change, confirm: true }); refreshProject(); }
}
async function changeLook() { await confirmPlan({ type: "change_look" }, "Change the look (references, keyframes AND clips)"); }


/* ---------------------------------------------------------------- script stage (writing pipeline) */
function scriptPanel(d) {
  const sc = WF.script;
  const wrap = h("div", {});
  if (!sc) return h("div", { class: "card muted" }, "Loading the script…");
  const running = WF.jobs.some((j) => j.kind === "script_write" && ["queued", "running"].includes(j.status));
  const r = sc.route;
  const WRITER = { cydonia: "Cydonia (specialist writer)", qwen: "Qwen alone" };
  const status = h("div", { class: "card" }, h("h3", {}, "Script"),
    r ? h("div", {}, h("div", {}, `Writer: ${WRITER[r.writer] || r.writer} · story bible: ${r.bible} · ${r.review_rounds} review round(s) · kind: ${r.kind.replace("_", " ")}${r.overridden ? " · you chose this" : ""}`),
      h("div", { class: "muted" }, r.reason + (r.note ? " — " + r.note : ""))) : h("div", { class: "muted" }, "The app decides how this script is written (a specialist writer for dialogue-heavy stories, Qwen alone for structure-only work like ads and explainers) and records the decision here."),
    sc.estimate ? h("div", { class: "muted" }, `Estimated writing time: ~${Math.round(sc.estimate.seconds / 60)} min for about ${sc.estimate.scenes} scenes`) : null,
    sc.notices.map((n) => h("div", { class: "banner warn", style: "margin-top:6px" }, h("div", { class: "grow" }, "⚠ " + n.msg))),
    running ? h("div", { class: "banner", style: "margin-top:6px" }, h("div", { class: "grow" }, `Working: ${sc.status}…`)) : null);
  if (sc.has_audio) {                                   // supplied audio: what is it, and what is done with it? (decided before anything is transcribed or written)
    wrap.append(status, audioChoiceCard(sc, running));
    const ap = sc.audio_plan;
    if (ap && ap.mode === "as_is") { instrumentalPanel(sc, wrap, running); return wrap; }
    if (ap && ap.mode === "script") { /* the audio is set aside: the normal script screen below */ }
    else if (sc.transcript || (ap && ap.mode === "transcribe") || sc.status === "audio") { transcriptPanel(sc, wrap, running); return wrap; }
    else if (!sc.scenes.length && !running) { wrap.append(h("div", { class: "card muted" }, "Press “Write the script / decide” once the brief is approved: the app first decides what to do with your audio.")); }
  }
  if (!sc.scenes.length && !running && !(sc.feature && sc.feature.treatment)) {
    const wsel = h("select", {}, [["auto", "Writer: let the app choose"], ["cydonia", "Use Cydonia"], ["qwen", "Qwen only"]].map(([v, l]) => h("option", { value: v, selected: ((sc.override || {}).writer || "auto") === v }, l)));
    const skip = h("input", { type: "checkbox", checked: (sc.override || {}).skip });
    status.append(h("div", { class: "row", style: "margin-top:8px" }, wsel, h("label", {}, skip, " no script needed (music video cut to supplied audio)"),
      h("button", { class: "primary", disabled: state.busy, onclick: async () => { await post("/script/route", { writer: wsel.value, skip: skip.checked }); await post("/script/start"); toast("Writing the script"); renderTab(); } }, "Write the script")));
  }
  wrap.append(status);
  const f = sc.feature;
  if (f && f.treatment) {
    const ta = h("textarea", { rows: 12, style: "width:100%" }, f.treatment);
    wrap.append(h("div", { class: "card" }, h("h3", {}, "Treatment"), h("div", { class: "muted" }, f.stage === "treatment_review" ? "Feature-length: approve the treatment before the outline, scene list and scenes are written. This is the cheapest place to fix the story." : "Approved."),
      ta, f.stage === "treatment_review" ? h("div", { class: "row", style: "margin-top:6px" }, h("button", { onclick: async () => { await api(API("/script/treatment"), { method: "PUT", json: { text: ta.value } }); toast("Saved"); } }, "Save edits"),
        h("button", { class: "primary", onclick: async () => { await api(API("/script/treatment"), { method: "PUT", json: { text: ta.value } }); await post("/script/approve_treatment"); toast("Writing the rest of the script"); renderTab(); } }, "Approve treatment")) : null));
  }
  if (!sc.scenes.length) return wrap;
  const flagged = sc.flags.length;
  wrap.append(h("div", { class: "banner" + (flagged ? " warn" : "") }, h("div", { class: "grow" }, flagged ? `${flagged} flag(s) from the critic need your eye (⚑). Approve as is, edit a scene, or ask for a rewrite.` : "The critic has no open flags."),
    h("button", { class: "primary", disabled: state.busy || running, onclick: async () => { await api(API("/gate/script/approve"), { method: "POST" }); toast("Script approved — exploring styles"); refreshProject(); } }, "Approve script")));
  const fb = h("textarea", { rows: 2, style: "width:100%", placeholder: "Ask for a rewrite: what should change? (scene numbers optional, e.g. 'scene 3: make Tom warmer')" });
  wrap.append(h("div", { class: "card" }, fb, h("div", { class: "row", style: "margin-top:6px" },
    h("button", { disabled: state.busy || running, onclick: async () => { if (!fb.value.trim()) return toast("Say what to change", true); const ids = [...fb.value.matchAll(/scene\s+(\d+)/gi)].map((m) => +m[1]); await post("/script/rewrite", { feedback: fb.value, scene_ids: ids.length ? ids : null }); toast("Rewriting (two review rounds at most)"); renderTab(); } }, "Rewrite with feedback"))));
  for (const s of sc.scenes) {
    const pre = h("pre", { style: "white-space:pre-wrap;font-family:inherit;margin:6px 0" }, s.text);
    const edit = h("textarea", { rows: 12, style: "width:100%;display:none" }, s.text);
    const prev = h("pre", { style: "white-space:pre-wrap;display:none;opacity:.7" }, s.previous || "");
    const saveBtn = h("button", { class: "small primary", style: "display:none", onclick: async () => {
      try { await api(API(`/script/scenes/${s.scene_id}`), { method: "PUT", json: { text: edit.value } }); toast("Saved"); renderTab(); } catch { /* toasted (a 409 means: confirm the stale-asset plan first) */ } } }, "Save scene");
    wrap.append(h("div", { class: "card" }, h("div", { class: "row" }, h("b", { class: "grow" }, `Scene ${s.scene_id}`), s.edited_by_user ? h("span", { class: "st done" }, "edited by you") : null,
      s.flags.length ? h("span", { class: "st failed", title: s.flags.map((x) => x.note).join("\n") }, "⚑ needs review") : null),
      s.flags.map((x) => h("div", { class: "muted" }, "⚑ " + x.note)), pre, edit, prev,
      h("div", { class: "row" },
        h("button", { class: "small", onclick: () => { const on = edit.style.display === "none"; edit.style.display = on ? "" : "none"; pre.style.display = on ? "none" : ""; saveBtn.style.display = on ? "" : "none"; } }, "Edit"),
        s.previous ? h("button", { class: "small", onclick: () => { prev.style.display = prev.style.display === "none" ? "" : "none"; } }, "Show previous version") : null, saveBtn)));
  }
  const rounds = h("div", { class: "card" }, h("h3", {}, "What changed between rounds"));
  for (const x of sc.rounds) {
    rounds.append(h("div", { class: "muted" }, x.kind === "review" ? `Review ${x.round} (${x.level}): ` + (x.findings ? `${x.findings.length} finding(s) — ${x.findings.filter((f) => f.severity !== "minor").length} blocker/major` : Object.entries(x.statuses || {}).map(([k, v]) => `${k}: ${v}`).join(", ") + (x.new && x.new.length ? `; ${x.new.length} new` : ""))
      : `Revision ${x.n} (${x.level}): fixed ${x.findings.join(", ")}; rewrote scene(s) ${(x.changed_scenes || []).join(", ") || "none"}`));
  }
  if (sc.final_note) rounds.append(h("div", { class: "muted" }, "Final check: " + sc.final_note));
  wrap.append(rounds);
  if (sc.bible) {
    const b = sc.bible;
    wrap.append(h("div", { class: "card" }, h("h3", {}, `Story bible (${b.level}, ${b.entries.length} entries${sc.ledger ? `, ${sc.ledger} ledger entries` : ""})`),
      b.entries.map((e) => h("div", { class: "muted" }, `${e.type}: ${e.name}${e.human_edited ? " ✎" : ""} — ${Object.entries(e.fields || {}).map(([k, v]) => `${k}: ${v}`).join("; ").slice(0, 200)}`)),
      h("div", { class: "row", style: "margin-top:6px" },
        h("button", { class: "small", title: "Writes a SillyTavern lorebook; open it there to browse or edit, then import the edits back", onclick: async () => { const o = await post("/bible/export_sillytavern"); toast(o.sillytavern_file ? "Exported to SillyTavern: " + o.sillytavern_file : "Saved " + o.project_file + " (SillyTavern folder not found)"); } }, "Export to SillyTavern"),
        h("button", { class: "small", onclick: async () => { const o = await post("/bible/import_sillytavern"); toast(o.changed.length ? "Imported edits to: " + o.changed.join(", ") : "No changes found"); renderTab(); } }, "Import edits back"))));
  }
  return wrap;
}


/* ---------------------------------------------------------------- audio and assembly: preview, mix, music */
async function audioPanel(box) {
  let a;
  try { a = await api(API("/audio")); } catch { return; }
  WF.audio = a;
  const st = a.settings, pv = a.preview;
  const card = h("div", { class: "card" }, h("h3", {}, "Sound and preview"));
  const save = async (patch) => { await api(API("/audio/settings"), { method: "PUT", json: patch }); toast("Saved — Rebuild preview re-runs only the final mix"); };
  const rows = ["dialogue", "sfx", "music"].map((t) => {
    const val = h("span", { class: "muted", style: "width:52px;text-align:right" }, `${st.gains_db[t]} dB`);
    return h("div", { class: "row", style: "gap:8px" }, h("span", { style: "width:70px" }, t),
      h("input", { type: "range", min: -40, max: 6, step: 1, value: st.gains_db[t], class: "grow", oninput: (e) => { val.textContent = e.target.value + " dB"; }, onchange: (e) => save({ gains_db: { [t]: +e.target.value } }) }), val,
      h("label", { title: "mute in the preview" }, h("input", { type: "checkbox", checked: st.mute.includes(t), onchange: (e) => save({ mute: e.target.checked ? [...new Set([...st.mute, t])] : st.mute.filter((x) => x !== t) }) }), " mute"),
      h("label", { title: "hear only this track" }, h("input", { type: "radio", name: "solo", checked: st.solo === t, onclick: (e) => { const on = st.solo !== t; st.solo = on ? t : null; e.target.checked = on; save({ solo: on ? t : null }); } }), " solo"));
  });
  card.append(...rows,
    h("div", { class: "row", style: "margin-top:6px" }, h("label", {}, "Loudness target ", h("input", { type: "number", value: st.loudness_lufs, step: 1, style: "width:64px", onchange: (e) => save({ loudness_lufs: +e.target.value }) }), " LUFS"),
      h("label", { title: "By default the picture is cut with the approved speech and generated effects only; the video model's own sound is muted" }, h("input", { type: "checkbox", checked: st.keep_model_audio, onchange: (e) => save({ keep_model_audio: e.target.checked }) }), " keep the video model's own audio"),
      h("button", { class: "primary", disabled: !a.can_preview || a.building || state.busy, onclick: async () => { await api(API("/audio/preview"), { method: "POST" }); toast("Building the preview…"); renderTab(); } }, pv ? "Rebuild preview" : "Build preview")));
  if (a.building) card.append(h("div", { class: "banner" }, h("div", { class: "grow" }, "Building the preview…")));
  if (pv) {
    card.append(h("video", { class: "final", controls: true, src: pfile(pv.preview, pv.built) }),
      h("div", { class: "muted" }, `${pv.length}s · ${pv.loudness.silent ? "silent mix" : pv.loudness.output_i.toFixed(1) + " LUFS, peak " + pv.loudness.output_tp.toFixed(1) + " dBTP"}`),
      pv.checks.map((c) => h("div", { class: c.ok ? "muted" : "", style: c.ok ? "" : "color:var(--bad,#c33)" }, `${c.ok ? "✓" : "✗"} ${c.check.replace(/_/g, " ")} — ${c.detail}`)),
      h("div", { class: "row", style: "margin-top:6px" }, h("button", { class: "small", onclick: async () => { const r = await api(API("/audio/export_stems"), { method: "POST" }); toast("Stems ready"); window.open(pfile(r.file), "_blank"); } },
        "Export stems (dialogue, effects, picture, mixed preview)")));
  }
  // music: supplied by the user, never generated
  const f = h("input", { type: "file", accept: "audio/*" }), t0 = h("input", { type: "number", value: 0, step: 0.5, style: "width:64px" }), t1 = h("input", { type: "number", placeholder: "end", step: 0.5, style: "width:64px" });
  card.append(h("h3", { style: "margin-top:10px" }, "Music (yours: the app never makes music)"),
    a.music.length ? a.music.map((m) => h("div", { class: "row" }, h("span", { class: "grow" }, `${m.name} · ${m.length_s}s${m.tempo_bpm ? " · " + m.tempo_bpm + " bpm" : ""} · starts ${m.start}s${m.end != null ? ", ends " + m.end + "s" : ""} · ${m.gain_db} dB`,
      m.collisions.length ? h("div", { style: "color:var(--warn,#b80)" }, "loud parts overlap dialogue: " + m.collisions.map((c) => `${c.loud[0]}–${c.loud[1]}s (${c.dialogue_overlap_s}s)`).join(", ")) : null),
      h("button", { class: "small danger", onclick: async () => { await api(API(`/audio/music/${m.id}`), { method: "DELETE" }); renderTab(); } }, "Remove"))) : h("div", { class: "muted" }, "No music attached. That is a valid result; the preview works without it."),
    h("div", { class: "row", style: "margin-top:6px" }, f, h("label", {}, "from ", t0, " s"), h("label", {}, "to ", t1, " s"),
      h("button", { class: "small", onclick: async () => {
        if (!f.files[0]) return toast("Choose an audio file first", true);
        const fd = new FormData(); fd.append("file", f.files[0]); fd.append("start", t0.value || 0); fd.append("end", t1.value || "");
        const r = await fetch(API("/audio/music"), { method: "POST", body: fd });
        if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { /* */ } return toast(m, true); }
        toast("Music added"); renderTab(); } }, "Add music")));
  box.append(card);
}


/* ---------------------------------------------------------------- transcript of supplied audio (the listener) */
function transcriptPanel(sc, wrap, running) {
  const t = sc.transcript;
  const kindSel = h("select", {}, [["", "let the app decide"], ["speech", "speech"], ["singing", "singing / song"], ["mixed", "speech over music"]].map(([v, l]) => h("option", { value: v, selected: t && t.classification && t.classification.by_user && t.kind === v }, l)));
  const lyr = h("textarea", { rows: 6, style: "width:100%", placeholder: "Optional: paste the lyrics or the dialogue if you have them. The app then aligns your words to the audio instead of guessing them (far more accurate)." }, "");
  const go = (known) => async () => {
    await post("/transcript/start", { kind: kindSel.value || null, known_text: known ? (lyr.value.trim() || null) : undefined, use_conversation_lyrics: true });
    toast("Listening to the audio…"); renderTab();
  };
  if (!t) {
    wrap.append(h("div", { class: "card" }, h("h3", {}, "Transcript of your audio"), h("div", { class: "muted" }, "The app transcribes what you supplied with specialist tools (Whisper, plus a vocal separator for songs) and shows it here for you to fix before anything uses it. The language model cannot hear audio."),
      h("div", { class: "row", style: "margin-top:6px" }, h("label", {}, "This audio is: ", kindSel)), lyr,
      h("div", { class: "row", style: "margin-top:6px" }, h("button", { class: "primary", disabled: state.busy || running, onclick: go(true) }, "Transcribe the audio"))));
    return;
  }
  songCard(sc, wrap, t);
  const unsure = t.lines.reduce((n, l) => n + l.words.filter((w) => w.unsure).length, 0);
  wrap.append(h("div", { class: "card" }, h("h3", {}, `Transcript (${t.kind}${t.model ? ", " + t.model : ""})`),
    h("div", { class: "muted" }, `${t.how}. ${t.lines.length} lines. ${unsure ? unsure + " word(s) the model was unsure of are underlined: check them." : "No low-confidence words."}`),
    (t.notes || []).map((n) => h("div", { class: "banner warn", style: "margin-top:4px" }, h("div", { class: "grow" }, "⚠ " + n))),
    h("div", { class: "row", style: "margin-top:6px" }, h("label", {}, "Wrong label? Re-run as ", kindSel), h("button", { class: "small", disabled: state.busy || running, onclick: go(false) }, "Re-transcribe"),
      h("button", { class: "primary", disabled: state.busy || running, onclick: async () => { await api(API("/gate/script/approve"), { method: "POST" }); toast("Transcript approved — exploring styles"); refreshProject(); } }, "Approve transcript"))));
  for (const l of t.lines) {
    const words = h("div", { style: `line-height:1.7;${l.unwanted ? "opacity:.45;text-decoration:line-through" : ""}` }, l.words.map((w, i) => h("span", { title: `word ${i + 1} · ${w.start}s · confidence ${w.conf}`,
      style: `margin-right:5px;${w.unsure ? "text-decoration:underline wavy #d90;" : ""}` }, w.w)));
    const edit = h("textarea", { rows: 2, style: "width:100%;display:none" }, l.text);
    const spk = h("input", { value: l.speaker || "", placeholder: "speaker", style: "width:110px", onchange: async (e) => { await api(API(`/transcript/lines/${l.id}`), { method: "PUT", json: { speaker: e.target.value } }); } });
    const saveBtn = h("button", { class: "small primary", style: "display:none", onclick: async () => { if (await sendConfirm(`/transcript/lines/${l.id}`, "PUT", { text: edit.value })) renderTab(); } }, "Save");
    wrap.append(h("div", { class: "card", style: "padding:6px 10px" }, h("div", { class: "row" }, timeEditor(l, pfile(t.source), async (times) => { const r = await sendConfirm(`/transcript/lines/${l.id}`, "PUT", times); if (r) { toast(r._warn ? "Saved, but it " + r._warn : "Times saved"); renderTab(); } return r; }),
      l.section ? h("span", { class: "muted" }, `[${l.section}]`) : null, l.edited_by_user ? h("span", { class: "st done" }, "edited") : null,
      l.diverges ? h("span", { class: "st failed", title: "the audio does not say what your text says here" }, "⚑ differs from audio") : null),
      words, l.audio_says && l.audio_says.length ? h("div", { class: "muted" }, "audio also says: " + l.audio_says.join(" ")) : null, edit,
      h("div", { class: "row" }, spk,
        h("button", { class: "small", onclick: () => { const on = edit.style.display === "none"; edit.style.display = on ? "" : "none"; words.style.display = on ? "none" : ""; saveBtn.style.display = on ? "" : "none"; } }, "Edit"), saveBtn,
        h("button", { class: "small", onclick: async () => { const n = prompt(`Split before which word? (2–${l.words.length})`); if (!n) return; await post(`/transcript/lines/${l.id}/split`, { at_word: +n - 1 }); renderTab(); } }, "Split"),
        h("button", { class: "small", onclick: async () => { await post(`/transcript/lines/${l.id}/merge`); renderTab(); } }, "Merge with next"),
        h("label", {}, h("input", { type: "checkbox", checked: l.unwanted, onchange: async (e) => { await sendConfirm(`/transcript/lines/${l.id}`, "PUT", { unwanted: e.target.checked }); renderTab(); } }), " not wanted"))));
  }
}


/* ---------------------------------------------------------------- voices and speech */
const vfile = (rel) => `/api/voice_files/${rel}`;
function voicesPanel(d) {
  const v = WF.voices;
  const wrap = h("div", {});
  if (!v) return h("div", { class: "card muted" }, "Loading the voices…");
  const running = WF.jobs.some((j) => ["voices_candidates", "voice_create", "voice_resample", "speech_generate"].includes(j.kind) && ["queued", "running"].includes(j.status));
  const missing = Object.entries(v.tts).filter(([k, ok]) => !ok).map(([k]) => k);
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Voices and speech"),
    h("div", { class: "muted" }, "Every character gets one saved voice, used for all their lines, so they sound the same in every scene. You approve a sample line per voice before any speech is made; every line is then listened to and checked automatically."),
    missing.length ? h("div", { class: "banner warn", style: "margin-top:6px" }, h("div", { class: "grow" }, "Missing for text-to-speech: " + missing.join(", "))) : null,
    running ? h("div", { class: "banner", style: "margin-top:6px" }, h("div", { class: "grow" }, "Working…")) : null));
  for (const sp of v.speakers) {
    const rec = sp.record;
    const sel = h("select", {}, h("option", { value: "" }, "choose a saved voice…"), v.library.map((x) => h("option", { value: x.voice_id, selected: x.voice_id === sp.voice }, `${x.name} (${x.voice_id})${x.approved ? " ✓" : ""}${(v.suggest[sp.speaker] || []).includes(x.voice_id) ? " — fits this character" : ""}`)));
    const desc = h("input", { placeholder: "Describe the voice: e.g. low, dry, tired; speaks slowly", style: "width:100%" });
    const refFile = h("input", { type: "file", accept: "audio/*" }), rights = h("input", { type: "checkbox" }), refText = h("input", { placeholder: "what the clip says (optional; the app listens if blank)", style: "width:100%" });
    const cands = v.candidates[sp.speaker] || [];
    wrap.append(h("div", { class: "card" }, h("div", { class: "row" }, h("b", { class: "grow" }, `${sp.speaker} · ${sp.lines} line(s)`), rec ? h("span", { class: "st " + (rec.approved ? "done" : "pending") }, rec.approved ? "voice approved ✓" : "approve the sample") : h("span", { class: "st failed" }, "no voice")),
      h("div", { class: "row" }, sel, h("button", { class: "small", onclick: async () => { if (!sel.value) return; await post("/voices/cast", { speaker: sp.speaker, voice_id: sel.value }); renderTab(); } }, "Use this voice")),
      rec ? h("div", {}, h("div", { class: "muted" }, `${rec.description} · sample: “${rec.sample_text}”`), h("audio", { controls: true, src: vfile(rec.sample_audio) + "?t=" + rec.created }),
        h("div", { class: "row" }, h("button", { class: "small primary", disabled: rec.approved, onclick: async () => { await api(`/api/voices/${rec.voice_id}/approve`, { method: "POST", json: {} }); renderTab(); } }, "Approve this voice"),
          h("button", { class: "small", disabled: running, onclick: async () => { const t = prompt("Sample line to hear (try a real line from the script):", (v.lines.find((l) => l.speaker === sp.speaker) || {}).text || ""); if (!t) return; await post(`/voices/${rec.voice_id}/sample`, { text: t }); renderTab(); } }, "Hear a different line"))) : null,
      h("details", {}, h("summary", {}, rec ? "Make a different voice" : "Make a voice"), desc,
        h("div", { class: "row", style: "margin-top:4px" }, h("button", { class: "small", disabled: running, onclick: async () => { if (!desc.value.trim()) return toast("Describe the voice first", true); await post("/voices/candidates", { speaker: sp.speaker, description: desc.value, n: 3 }); toast("Making 3 candidate voices…"); renderTab(); } }, "Hear 3 candidates")),
        cands.map((c, i) => h("div", { class: "row" }, h("span", { style: "width:90px" }, `Candidate ${i + 1}`), h("audio", { controls: true, src: vfile(c.file) }), h("button", { class: "small primary", disabled: running, onclick: async () => { await post("/voices/create", { speaker: sp.speaker, candidate_id: c.id, name: sp.speaker }); toast("Saving the voice…"); renderTab(); } }, "Use this one"))),
        h("div", { class: "muted", style: "margin-top:8px" }, "…or supply a reference clip:"), refFile, refText,
        h("label", { style: "display:block;margin-top:4px" }, rights, " I have the right to use this recording"),
        h("button", { class: "small", style: "margin-top:4px", disabled: running, onclick: async () => {
          if (!refFile.files[0]) return toast("Choose an audio file", true); if (!rights.checked) return toast("Confirm you have the right to use this recording", true);
          const fd = new FormData(); fd.append("file", refFile.files[0]); fd.append("speaker", sp.speaker); fd.append("name", sp.speaker); fd.append("ref_text", refText.value); fd.append("rights_confirmed", "true");
          const r = await fetch(API("/voices/reference"), { method: "POST", body: fd }); if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { /* */ } return toast(m, true); }
          toast("Saving the voice…"); renderTab(); } }, "Use this clip"))));
  }
  const done = v.lines.filter((l) => l.file).length;
  wrap.append(h("div", { class: "banner" + (v.problems.length ? "" : " ") }, h("div", { class: "grow" }, v.problems.length ? "Before speech can be made: " + v.problems.join("; ") : `${done}/${v.lines.length} lines have speech.`),
    h("button", { class: "primary", disabled: running || state.busy || v.problems.length > 0, onclick: async () => { await post("/speech/generate"); toast("Speaking the lines, then listening to each one…"); renderTab(); } }, done ? "Generate the missing lines" : "Generate speech"),
    h("button", { class: "primary", disabled: running || done < v.lines.length || !v.lines.length, onclick: async () => { await api(API("/gate/voices/approve"), { method: "POST" }); toast("Voices approved — exploring styles"); refreshProject(); } }, "Approve voices and speech")));
  (v.flags || []).forEach((f) => wrap.append(h("div", { class: "banner warn" }, h("div", { class: "grow" }, `⚑ ${f.shot}: ${f.note}`))));
  for (const l of v.lines) {
    const spoken = h("input", { value: l.spoken || "", style: "width:100%", title: "How the TTS is told to say it (numbers, names respelled). The original text above is kept for subtitles." });
    const retry = async (patch) => { try { await api(API(`/speech/lines/${l.line}`), { method: "PUT", json: patch }); toast("Re-recording this line"); renderTab(); } catch { /* 409: shot clip would be redone: confirm */ } };
    wrap.append(h("div", { class: "card", style: "padding:6px 10px" }, h("div", { class: "row" }, h("b", {}, `${l.line}. ${l.speaker}`), h("span", { class: "grow" }, l.text),
      l.status === "needs_review" ? h("span", { class: "st failed", title: `${l.attempts.length} attempts; the best take is kept` }, "⚑ needs review") : l.status === "approved" ? h("span", { class: "st done" }, "approved") : l.file ? h("span", { class: "st done" }, `checked ✓ (${l.attempts.length} take${l.attempts.length > 1 ? "s" : ""})`) : h("span", { class: "st pending" }, l.status)),
      l.file ? h("audio", { controls: true, src: pfile(l.file, l.duration) }) : null, l.attempts.length && l.status === "needs_review" ? h("div", { class: "muted" }, "The listener heard: “" + (l.attempts[l.attempts.length - 1].heard || "") + "”") : null,
      h("div", { class: "row" }, spoken, h("button", { class: "small", title: "Re-record this line only", onclick: () => retry({ spoken: spoken.value }) }, "Re-record"),
        h("button", { class: "small", onclick: () => { const t = prompt("Change the line's text (the original is kept for subtitles otherwise):", l.text); if (t) retry({ text: t }); } }, "Edit text"),
        h("button", { class: "small", onclick: () => { const w = prompt("Which word is said wrongly?"); if (!w) return; const r = prompt(`How should “${w}” be spelled so it is said right? (e.g. Shmell-logs)`); if (r) retry({ respell: { [w]: r } }); } }, "Fix a pronunciation"),
        l.file && l.status !== "approved" ? h("button", { class: "small primary", onclick: async () => { await post(`/speech/lines/${l.line}/approve`); renderTab(); } }, "Approve") : null)));
  }
  return wrap;
}


/* ---------------------------------------------------------------- music-video mode: the song map */
/* The curves that drive the timing, drawn from the song map: energy (area), beats / bar lines (ticks), onsets (spikes, taller = stronger), the cut plan (orange) over the section colours. */
function songStrip(sm) {
  const W = 900, H = 110, cv = h("canvas", { width: W * 2, height: H * 2, style: `width:100%;max-width:${W}px;height:${H}px;display:block;border-radius:4px;background:#161616` });
  const g = cv.getContext("2d"); g.scale(2, 2);
  const X = (t) => (t / sm.duration) * W;
  const COL = { intro: "#6a8", verse: "#58a", "pre-chorus": "#a8a", chorus: "#d84", bridge: "#8a5", instrumental: "#888", outro: "#a66" };
  for (const x of sm.sections) { g.fillStyle = (COL[x.label] || "#888") + "33"; g.fillRect(X(x.start), 0, X(x.end) - X(x.start), H); }
  const e = sm.energy;
  if (e && e.v && e.v.length) {
    g.beginPath(); g.moveTo(0, H - 14);
    e.v.forEach((v, i) => g.lineTo(X(i / e.fps), H - 14 - Math.min(1.2, v) * (H - 34)));
    g.lineTo(W, H - 14); g.closePath(); g.fillStyle = "#4a9fd466"; g.fill(); g.strokeStyle = "#6ec1ff"; g.lineWidth = 1; g.stroke();
  }
  if (sm.onsets && sm.onsets.t) { g.strokeStyle = "#ffffff"; sm.onsets.t.forEach((t0, i) => { g.globalAlpha = 0.15 + 0.5 * sm.onsets.s[i]; g.beginPath(); g.moveTo(X(t0), H - 14); g.lineTo(X(t0), H - 14 - 6 - 22 * sm.onsets.s[i]); g.stroke(); }); g.globalAlpha = 1; }
  g.strokeStyle = "#ffffff22"; for (const b of sm.bars || []) { g.beginPath(); g.moveTo(X(b), 0); g.lineTo(X(b), H - 14); g.stroke(); }
  g.fillStyle = "#ffffff88"; for (const b of sm.beats || []) g.fillRect(X(b), H - 14, 1, 4);
  g.strokeStyle = "#ff9d3c"; g.lineWidth = 1.5; for (const s of sm.slots || []) { g.beginPath(); g.moveTo(X(s.start), 0); g.lineTo(X(s.start), H - 10); g.stroke(); }
  g.fillStyle = "#ddd"; g.font = "10px sans-serif"; for (let t0 = 0; t0 < sm.duration; t0 += Math.max(10, Math.round(sm.duration / 10 / 10) * 10)) g.fillText(`${Math.floor(t0 / 60)}:${String(Math.round(t0 % 60)).padStart(2, "0")}`, X(t0) + 2, H - 2);
  return h("div", { title: "blue: energy (how loud) · white spikes: onsets (taller = stronger hit) · faint lines: bars · orange: where the cuts are planned" }, cv,
    h("div", { class: "muted" }, sm.energy ? "blue = energy · white spikes = onsets · faint lines = bars · orange = planned cuts" : "Re-detect the structure to get the energy curve and onsets: this map was made before they existed, so its cuts follow the bar lines only."));
}
function songCard(sc, wrap, t) {
  const sm = sc.songmap;
  const on = sc.music_video;
  const card = h("div", { class: "card" }, h("h3", {}, "Song structure"),
    h("label", { class: "row" }, h("input", { type: "checkbox", checked: on, onchange: async (e) => { await api(API("/music_video"), { method: "PUT", json: { enabled: e.target.checked } }); renderTab(); } }),
      h("span", {}, "This is a music video: the song drives the edit (cuts follow the beat, repeated sections reuse a visual idea). The song stays the master audio; effects stay quiet and no speech is generated.")));
  if (!on) { wrap.append(card); return; }
  if (!sm) { card.append(h("div", { class: "muted" }, "The structure has not been analysed yet."), h("button", { class: "small", onclick: async () => { toast("Listening for beats and sections…"); await api(API("/songmap/analyze"), { method: "POST", json: {} }); renderTab(); } }, "Detect structure")); wrap.append(card); return; }
  const lens = (sm.slots || []).map((x) => x.length);
  card.append(h("div", { class: "muted" }, `${sm.tempo} bpm · ${sm.bars.length - 1} bars · ${sm.sections.length} sections · ${sm.slots.length} shots planned` + (lens.length ? ` (${Math.min(...lens).toFixed(1)}–${Math.max(...lens).toFixed(1)} s each, ${sm.energy ? "shorter where the music is louder, cut on bars and strong beats" : "cut on the bar lines"})` : "")),
    songStrip(sm),
    h("div", { class: "muted" }, "Found from: " + sm.method + (sm.sections.some((x) => x.source === "audio") ? ". Detected from the audio alone, so please check the labels: they are a first guess." : ".")),
    h("div", { style: "display:flex;height:22px;margin:6px 0;border-radius:4px;overflow:hidden" }, sm.sections.map((x) => h("div", { title: `${x.name} ${x.start}–${x.end}s`, style: `flex:${x.end - x.start};background:${{ intro: "#6a8", verse: "#58a", "pre-chorus": "#a8a", chorus: "#d84", bridge: "#8a5", instrumental: "#888", outro: "#6a8" }[x.label] || "#777"};font-size:10px;overflow:hidden;white-space:nowrap;padding:0 3px;color:#fff` }, x.name))));
  const LABELS = ["intro", "verse", "pre-chorus", "chorus", "bridge", "instrumental", "outro"];
  for (const x of sm.sections) {
    const slots = sm.slots.filter((y) => y.section === x.id).length;
    const start = h("input", { type: "number", step: 0.1, value: x.start, style: "width:70px" }), end = h("input", { type: "number", step: 0.1, value: x.end, style: "width:70px" });
    card.append(h("div", { class: "row", style: "gap:6px;flex-wrap:wrap" },
      h("select", { onchange: async (e) => { await sendConfirm(`/songmap/sections/${x.id}`, "PUT", { label: e.target.value, name: e.target.value[0].toUpperCase() + e.target.value.slice(1) }); renderTab(); } }, LABELS.map((l) => h("option", { value: l, selected: l === x.label }, l))),
      h("input", { value: x.name, style: "width:130px", onchange: async (e) => { await sendConfirm(`/songmap/sections/${x.id}`, "PUT", { name: e.target.value }); renderTab(); } }),
      h("span", { class: "muted" }, "from"), start, h("span", { class: "muted" }, "to"), end,
      h("button", { class: "small", onclick: async () => { if (await sendConfirm(`/songmap/sections/${x.id}`, "PUT", { start: +start.value, end: +end.value })) renderTab(); } }, "Move"),
      h("span", { class: "muted" }, `${slots} shot(s)` + (x.repeat_of ? ` · returns to ${sm.sections.find((y) => y.id === x.repeat_of)?.name}` : "")),
      h("button", { class: "small", onclick: async () => { const at = prompt("Split at (seconds)?", ((x.start + x.end) / 2).toFixed(1)); if (at && (await sendConfirm(`/songmap/sections/${x.id}/split`, "POST", { at: +at }))) renderTab(); } }, "Split"),
      h("button", { class: "small", onclick: async () => { if (await sendConfirm(`/songmap/sections/${x.id}/merge`, "POST", {})) renderTab(); } }, "Merge with next")));
  }
  card.append(h("div", { class: "row", style: "margin-top:6px" }, h("button", { class: "small", title: "Re-run the analysis (discards your section edits)", onclick: async () => { if (!confirm("Re-detect the structure? Your section edits will be replaced.")) return; await api(API("/songmap/analyze"), { method: "POST", json: { force: true } }); renderTab(); } }, "Re-detect")));
  wrap.append(card);
}


/* ---------------------------------------------------------------- supplied audio: the three plans */
function audioChoiceCard(sc, running) {
  const ap = sc.audio_plan;
  const plans = [["transcribe", "It has words", "transcribe it so you can fix the text"], ["as_is", "Instrumental", "no words: use the music as it is, nothing is transcribed and no script is written"],
                 ["script", "New script and audio", "set my audio aside, write a script and generate the speech"]];
  const card = h("div", { class: "card" }, h("h3", {}, "What is this audio?"),
    ap ? h("div", {}, h("b", {}, { transcribe: "It has words: transcribe it", as_is: "Instrumental: use it as is", script: "Write a script and make new audio" }[ap.mode]), h("span", { class: "muted" }, ` — ${ap.by === "user" ? "you decided" : "the app decided"}: ${ap.reason}`))
       : h("div", { class: "muted" }, "Not decided yet. When the brief is approved the app decides from what you wrote and from the audio itself (is there a voice in it?). You can say it now:"),
    h("div", { class: "row", style: "margin-top:6px;flex-wrap:wrap" }, plans.map(([m, label, tip]) => h("button", { class: "small" + (ap && ap.mode === m ? " primary" : ""), title: tip, disabled: running || !!(ap && ap.mode === m),
      onclick: async () => { if (m !== "transcribe" && ap && ap.mode === "transcribe" && sc.transcript && !confirm("This discards the transcript you have so far. Continue?")) return;
        const r = await api(API("/audio_plan"), { method: "PUT", json: { mode: m } }); toast(r.queued ? "Updating the plan for your audio…" : "Saved: it will be used when the brief is approved"); renderTab(); } }, label))));
  return card;
}
function instrumentalPanel(sc, wrap, running) {
  wrap.append(h("div", { class: "card" }, h("h3", {}, "Instrumental music, used as it is"),
    h("div", { class: "muted" }, "Nothing is transcribed and no script is written. The music is the film's sound; its tempo, bars and sections decide where the cuts fall. Check the structure below (rename, move, split or merge sections), then continue."),
    running ? h("div", { class: "banner", style: "margin-top:6px" }, h("div", { class: "grow" }, "Listening for beats and sections…")) : null));
  songCard(sc, wrap, null);
  wrap.append(h("div", { class: "banner" }, h("div", { class: "grow" }, "Ready to explore visual styles with the music as it is."),
    h("button", { class: "primary", disabled: state.busy || running, onclick: async () => { await api(API("/gate/script/approve"), { method: "POST" }); toast("Using the music as it is — exploring styles"); refreshProject(); } }, "Use the music as it is")));
}


/* ---------------------------------------------------------------- the style words added to every image */
function styleWordsCard(wrap) {
  const box = h("details", { class: "card" }, h("summary", {}, "Style words added to every image"));
  wrap.append(box);
  api(API("/look/words")).then((w) => {
    const pre = h("textarea", { rows: 2, style: "width:100%" }, w.prefix), suf = h("textarea", { rows: 1, style: "width:100%" }, w.suffix), neg = h("textarea", { rows: 1, style: "width:100%" }, w.negative);
    box.append(h("div", { class: "muted" }, "These words are put in front of and after the description of EVERY image (characters, locations, props, keyframes), so they should say how things look, never what is in the picture. If a place keeps getting things from another place (trees and deer underwater), look here."),
      w.removed && w.removed.length ? h("div", { class: "muted" }, "Taken out automatically because they described the sample scene: " + w.removed.join("; ")) : null,
      h("label", {}, "Before the description"), pre, h("label", {}, "After the description"), suf, h("label", {}, "Never (negative)"), neg,
      h("div", { class: "row", style: "margin-top:6px" },
        h("button", { class: "small primary", onclick: async () => { await api(API("/look/words"), { method: "PUT", json: { prefix: pre.value, suffix: suf.value, negative: neg.value } }); toast("Saved: images made from now on use these words"); } }, "Save"),
        h("button", { class: "small", title: "Let Qwen remove anything that describes the sample scene", onclick: async () => { await post("/look/clean"); toast("Cleaning the style words…"); renderTab(); } }, "Clean again"),
        w.prefix_raw && w.prefix_raw !== w.prefix ? h("button", { class: "small", onclick: async () => { await api(API("/look/words"), { method: "PUT", json: { restore: true } }); renderTab(); } }, "Restore the original") : null),
      h("div", { class: "muted" }, "Images already made are not changed; use Regenerate on the ones you want redone."));
  }).catch(() => box.remove());
}
