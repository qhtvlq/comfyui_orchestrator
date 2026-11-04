/* Scene focus: one shot fills the whole right-hand pane — the current keyframe and clip big, EVERY keyframe and clip take (also the ones the critic
   rejected) with its prompt / critic notes / model, and the full shot editor underneath. "Back to all scenes" (or Esc) returns to the list. */

function openFocus(id) { state.focus = id; renderTab(); const b = $("#tabBody"); if (b) b.scrollTop = 0; }
function closeFocus() { state.focus = null; document.body.classList.remove("focus-wide"); renderTab(); }
function focusStep(d) {
  const shots = (state.project && state.project.shots) || [], i = shots.findIndex((s) => s.id === state.focus);
  if (i < 0 || !shots[i + d]) return;
  state.focus = shots[i + d].id; renderTab(); const b = $("#tabBody"); if (b) b.scrollTop = 0;
}
const focusButton = (s) => h("button", { class: "small", title: "Open this scene full size: all its keyframes, clips and prompts", onclick: (e) => { e.stopPropagation(); openFocus(s.id); } }, "⤢ Open");

function takeCard(shot, stage, a, i, sel) {
  const isVideo = stage === "video", rv = a.review || {}, issues = rv.issues || [];
  const verdict = rv.verdict ? (rv.verdict === "pass" ? "✓ passed" : "✗ failed" + (rv.failed_check ? " · " + rv.failed_check : "")) : (a.file ? "not reviewed" : "no picture");
  const card = h("div", { class: "take" + (i === sel ? " sel" : "") + (rv.verdict === "fail" ? " bad" : "") });
  if (a.file) {
    card.append(isVideo
      ? h("video", { src: pfile(a.file), poster: a.thumb ? pfile(a.thumb) : undefined, controls: true, preload: "none", loop: true })
      : h("a", { href: pfile(a.file), target: "_blank", title: "Open the full-size image" }, h("img", { src: pfile(a.thumb || a.file), loading: "lazy" })));
  } else card.append(h("div", { class: "nopic" }, "✗ no picture"));
  let src = null;
  if (isVideo) {                                       // which keyframe take this clip was made from (older clips: the newest keyframe that existed when it was rendered)
    const ks = shot.stages.keyframe.attempts, kcur = shot.stages.keyframe;
    let n = a.from_keyframe, guess = false;
    if (n == null) { const k = ks.filter((x) => x.file && x.t <= a.t).pop(); n = k && k.n; guess = true; }
    const curN = kcur.attempts.length ? kcur.attempts[kcur.selected ?? kcur.attempts.length - 1].n : null;
    if (n != null) src = h("div", { class: "tk-src" + (curN != null && n !== curN ? " stale" : "") }, `made from keyframe #${n}${guess ? " (worked out from the time)" : ""}` + (curN != null && n !== curN ? ` — the keyframe in use is now #${curN}` : ""));
  }
  const meta = [a.model_id || a.workflow, a.strategy, a.seed != null && "seed " + a.seed, a.resolution, a.render_s && a.render_s + " s"].filter(Boolean).join(" · ");
  card.append(h("div", { class: "tk-head" }, h("b", {}, `#${a.n}`), i === sel && h("span", { class: "st done" }, "in use"), h("span", { class: rv.verdict === "pass" ? "ok" : rv.verdict === "fail" ? "bad" : "muted" }, verdict)),
    src, h("div", { class: "muted tk-meta" }, meta));
  if (issues.length) card.append(h("ul", { class: "issues" }, issues.map((x) => h("li", {}, x))));
  if (a.error) card.append(h("div", { class: "issues" }, "Error: " + a.error));
  const sent = a.sent_prompt && a.sent_prompt !== a.prompt ? a.sent_prompt : null;
  if (a.prompt || sent || a.negative) card.append(h("details", {}, h("summary", { class: "muted" }, "Prompt"),
    a.prompt && h("div", { class: "pr" }, h("span", { class: "muted" }, "Asked"), h("div", {}, a.prompt)),
    sent && h("div", { class: "pr" }, h("span", { class: "muted" }, "Sent to the model"), h("div", {}, sent)),
    a.negative && h("div", { class: "pr" }, h("span", { class: "muted" }, "Negative"), h("div", {}, a.negative))));
  const working = ["running", "generated"].includes(shot.stages[stage].status);        // only this shot's own render / review blocks the choice, not other jobs or a pause
  const failed = rv.verdict === "fail";
  if (a.file) card.append(h("button", { class: "small", disabled: i === sel || working, title: working ? "This " + stage + " is being rendered or reviewed right now" : "Use this take as the shot's " + (isVideo ? "clip" : "keyframe") + (failed ? ", even though the critic failed it: the scene is marked done and is not judged or regenerated again" : "") + (isVideo ? "" : " (its clip is redone)"),
    onclick: async () => { try { await api(`/api/projects/${state.pid}/shots/${shot.id}/select`, { json: { stage, index: i } }); toast("Using take #" + a.n); await refreshProject(); } catch { /* toasted */ } } },
    i === sel ? "In use" : failed ? "Use anyway — mark done" : "Use this take"));
  return card;
}

function takesSection(shot, stage) {
  const st = shot.stages[stage], atts = st.attempts;
  if (!atts.length) return null;
  const sel = st.selected ?? (st.status === "done" ? atts.length - 1 : -1);          // nothing is "in use" while the newest take still waits to be judged
  return h("section", { class: "fsec" }, h("h3", {}, `${stage === "keyframe" ? "Keyframe" : "Clip"} takes (${atts.filter((a) => a.file).length} with a picture, ${atts.length} tried)`),
    h("div", { class: "takes" }, atts.map((a, i) => takeCard(shot, stage, a, i, sel))));
}

function renderFocus(body) {
  const p = state.project, shots = p.shots, i = shots.findIndex((s) => s.id === state.focus), s = shots[i];
  const kst = s.stages.keyframe, vst = s.stages.video, cur = (st) => (st.attempts.length ? st.attempts[st.selected ?? st.attempts.length - 1] : null);
  const gated = p.workflow === "gated", wide = document.body.classList.contains("focus-wide");
  const bar = h("div", { class: "fbar" },
    h("button", { onclick: closeFocus, title: "Back to all scenes (Esc)" }, "▣ Back to all scenes"),
    h("button", { disabled: i === 0, onclick: () => focusStep(-1), title: "Previous scene (←)" }, "◀"),
    h("b", { class: "grow" }, `${i + 1} / ${shots.length} · ${s.title || s.id}`),
    shotBadge(s),
    h("button", { onclick: () => { document.body.classList.toggle("focus-wide"); renderTab(); }, title: "Hide the chat and project list to give this scene the whole window" }, wide ? "⇲ Normal width" : "⇱ Full width"),
    h("button", { disabled: i === shots.length - 1, onclick: () => focusStep(1), title: "Next scene (→)" }, "▶"));
  body.append(bar);
  body.append(h("div", { class: "fbig" },
    h("div", {}, h("div", { class: "muted" }, "Current keyframe"), mediaSlot(s, "keyframe", p, "")),
    s.kind !== "image" && h("div", {}, h("div", { class: "muted" }, "Current clip"), mediaSlot(s, "video", p, ""))));
  if (gated) body.append(h("div", { class: "row", style: "flex-wrap:wrap;margin:8px 0" },
    h("button", { class: "small", onclick: async () => { await post(`/shots/${s.id}/approve`); toast("Approved"); refreshProject(); } }, "Approve"),
    h("button", { class: "small", onclick: async () => { await post(`/shots/${s.id}/reject`); refreshProject(); } }, "Reject"),
    h("button", { class: "small", onclick: () => requestChange(s) }, "Request change"),
    h("button", { class: "small", onclick: () => regenerateShot(s) }, "New seed"),
    ownImageButton("📤 Use my image", `/shots/${s.id}/keyframe/upload`)));
  const ak = cur(kst), av = cur(vst);
  body.append(h("section", { class: "fsec" }, h("h3", {}, "Prompts in use"),
    h("div", { class: "pr" }, h("span", { class: "muted" }, "Keyframe prompt (next render)"), h("div", {}, s.keyframe_prompt || "—")),
    ak && ak.sent_prompt && ak.sent_prompt !== s.keyframe_prompt ? h("div", { class: "pr" }, h("span", { class: "muted" }, "Last sent to the image model"), h("div", {}, ak.sent_prompt)) : null,
    h("div", { class: "pr" }, h("span", { class: "muted" }, "Motion prompt"), h("div", {}, s.motion_prompt || "—")),
    av && av.prompt && av.prompt !== s.motion_prompt ? h("div", { class: "pr" }, h("span", { class: "muted" }, "Last sent to the video model"), h("div", {}, av.prompt)) : null));
  body.append(takesSection(s, "keyframe"), s.kind !== "image" ? takesSection(s, "video") : null);
  const ed = shotCard(s, p); ed.classList.add("open");
  body.append(h("section", { class: "fsec focus-editor" }, h("h3", {}, "Edit this scene (prompts, references, continuity)"), ed));
}

document.addEventListener("keydown", (e) => {
  if (!state.focus || e.target.closest("input, textarea, select")) return;
  if (e.key === "Escape") closeFocus(); else if (e.key === "ArrowLeft") focusStep(-1); else if (e.key === "ArrowRight") focusStep(1);
});
