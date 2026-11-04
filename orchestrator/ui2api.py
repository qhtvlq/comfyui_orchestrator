"""Convert a ComfyUI *UI-format* workflow (what "Save" writes) into the *API-format*
prompt graph that POST /prompt accepts.

Handles: subgraphs (flattened, nested ok), Reroute / PrimitiveNode / bypassed / muted nodes,
widget ordering from /object_info (including `control_after_generate` slots and the newer
V3 dynamic-combo inputs), and pruning of preview/note nodes that don't contribute to a Save node.
"""
from __future__ import annotations

import copy
from typing import Any

SKIP_TYPES = {"MarkdownNote", "Note", "NoteNode", "Label (rgthree)"}
PREVIEW_TYPES = {"PreviewAny", "PreviewImage", "PreviewAudio", "RecordAudio", "PreviewVideo"}
PASSTHROUGH = {"Reroute"}
SIMPLE_WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
CONTROL_VALUES = {"fixed", "increment", "decrement", "randomize"}


class ConvertError(Exception):
    pass


def _is_uuid(t: str) -> bool:
    return isinstance(t, str) and t.count("-") == 4 and len(t) == 36


def _norm_links(links) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for l in links or []:
        if isinstance(l, (list, tuple)):
            out[l[0]] = dict(id=l[0], origin_id=l[1], origin_slot=l[2], target_id=l[3], target_slot=l[4], type=l[5] if len(l) > 5 else None)
        else:
            out[l["id"]] = dict(l)
    return out


class _Ctx:
    """One graph level (root or a subgraph instance)."""

    def __init__(self, graph: dict, prefix: str, parent: "_Ctx | None", instance: dict | None, sg_def: dict | None):
        self.nodes = {n["id"]: n for n in graph.get("nodes", [])}
        self.links = _norm_links(graph.get("links"))
        self.prefix = prefix
        self.parent = parent
        self.instance = instance  # the node in parent that instantiates this subgraph
        self.sg_def = sg_def
        self.inst_values: dict[str, Any] = {}
        if instance is not None and sg_def is not None:
            self._bind_instance_values()

    def _bind_instance_values(self):
        """The instance's widgets_values line up with the subgraph's widget-typed inputs, in order."""
        vals = list(self.instance.get("widgets_values") or [])
        if (self.instance.get("properties") or {}).get("proxyWidgets") or not vals:
            return
        i = 0
        for sin in self.sg_def.get("inputs", []):
            if sin.get("type") in SIMPLE_WIDGET_TYPES and i < len(vals):
                self.inst_values[sin["name"]] = vals[i]
                i += 1
                if sin["type"] == "INT" and i < len(vals) and vals[i] in CONTROL_VALUES:
                    i += 1


class Converter:
    def __init__(self, ui: dict, object_info: dict):
        self.ui = ui
        self.oi = object_info
        self.sgs = {s["id"]: s for s in ui.get("definitions", {}).get("subgraphs", [])}
        self.flat: dict[str, dict] = {}  # key -> {ctx,node}
        self.api: dict[str, dict] = {}
        self._ctxs: dict[str, _Ctx] = {}

    # ---------------------------------------------------------------- flattening
    def run(self) -> dict:
        root = _Ctx(self.ui, "", None, None, None)
        self._ctxs[""] = root
        self._collect(root)
        for key, rec in list(self.flat.items()):
            self._emit(key, rec)
        self._prune()
        return self.api

    def _collect(self, ctx: _Ctx):
        for node in ctx.nodes.values():
            t = node["type"]
            if _is_uuid(t) and t in self.sgs:
                sg = self.sgs[t]
                sub = _Ctx(sg, f"{ctx.prefix}{node['id']}:", ctx, node, sg)
                self._ctxs[sub.prefix] = sub
                self._apply_proxy_widgets(node, sub)
                self._collect(sub)
            else:
                self.flat[f"{ctx.prefix}{node['id']}"] = {"ctx": ctx, "node": node}

    def _apply_proxy_widgets(self, inst: dict, sub: _Ctx):
        """Instance-level widget values override the inner nodes' widget values."""
        proxies = (inst.get("properties") or {}).get("proxyWidgets") or []
        vals = inst.get("widgets_values") or []
        if not proxies or not vals:
            return
        for (nid, wname), v in zip(proxies, vals):
            if str(nid) == "-1":
                continue
            inner = sub.nodes.get(int(nid))
            if inner is None:
                continue
            inner.setdefault("_overrides", {})[wname] = v

    # ---------------------------------------------------------------- link resolution
    def _resolve(self, ctx: _Ctx, link_id: int, depth=0):
        """Follow a link backwards to a concrete (flat_key, slot) or ('const', value) or None."""
        if depth > 200:
            raise ConvertError("link resolution loop")
        link = ctx.links.get(link_id)
        if link is None:
            return None
        return self._resolve_origin(ctx, link["origin_id"], link["origin_slot"], depth + 1)

    def _resolve_origin(self, ctx: _Ctx, oid: int, oslot: int, depth=0):
        if oid == -10:  # subgraph input pseudo-node -> parent's link / instance widget value
            inst = ctx.instance
            if inst is None or ctx.sg_def is None:
                return None
            name = ctx.sg_def["inputs"][oslot]["name"]
            inp = next((i for i in inst.get("inputs", []) if i.get("name") == name), None)
            if inp is not None and inp.get("link") is not None:
                return self._resolve(ctx.parent, inp["link"], depth + 1)
            if name in ctx.inst_values:
                return ("const", ctx.inst_values[name])
            return None
        node = ctx.nodes.get(oid)
        if node is None:
            return None
        t = node["type"]
        if _is_uuid(t) and t in self.sgs:  # enter subgraph through its output pseudo-node
            sub_prefix = f"{ctx.prefix}{node['id']}:"
            sub = self._find_ctx(sub_prefix)
            for l in sub.links.values():
                if l["target_id"] == -20 and l["target_slot"] == oslot:
                    return self._resolve_origin(sub, l["origin_id"], l["origin_slot"], depth + 1)
            return None
        mode = node.get("mode", 0)
        if mode == 4:  # bypass: pass first input of matching type through
            out_type = (node.get("outputs") or [{}])[oslot].get("type")
            for i in node.get("inputs", []):
                if i.get("link") is not None and (i.get("type") == out_type or out_type in (None, "*")):
                    return self._resolve(ctx, i["link"], depth + 1)
            return None
        if t in PASSTHROUGH:
            for i in node.get("inputs", []):
                if i.get("link") is not None:
                    return self._resolve(ctx, i["link"], depth + 1)
            return None
        if t == "PrimitiveNode":
            vals = node.get("widgets_values") or [None]
            return ("const", vals[0])
        return (f"{ctx.prefix}{oid}", oslot)

    def _find_ctx(self, prefix: str) -> _Ctx:
        return self._ctxs[prefix]

    # ---------------------------------------------------------------- emit API nodes
    def _emit(self, key: str, rec: dict):
        node, ctx = rec["node"], rec["ctx"]
        t = node["type"]
        if t in SKIP_TYPES or t in PASSTHROUGH or t == "PrimitiveNode":
            return
        if node.get("mode") in (2, 4):  # muted / bypassed
            return
        info = self.oi.get(t)
        if info is None and not any(o.get("links") for o in node.get("outputs", [])):
            return  # UI-only helper (e.g. rgthree "Fast Groups Muter"): nothing downstream depends on it
        if info is None:
            raise ConvertError(f"node type '{t}' is not installed on this ComfyUI (node {key})")
        # ctx must be the *indexed* one so subgraph lookups work consistently
        inputs: dict[str, Any] = {}
        linked: dict[str, Any] = {}
        for i in node.get("inputs", []):
            if i.get("link") is None:
                continue
            src = self._resolve(ctx, i["link"])
            if src is None:
                continue
            linked[i["name"]] = src
        # widgets
        widget_vals = list(node.get("widgets_values") or [])
        if isinstance(node.get("widgets_values"), dict):  # some nodes store dicts
            widget_vals = []
        overrides = node.get("_overrides", {})
        self._assign_widgets(info, widget_vals, inputs, linked)
        for k, v in overrides.items():
            if k in inputs:
                inputs[k] = v
        for name, src in linked.items():
            if src[0] == "const":
                inputs[name] = src[1]
            else:
                inputs[name] = [src[0], src[1]]
        # inputs that were linked via widget-socket but not resolvable -> keep widget value
        self.api[key] = {"class_type": t, "inputs": inputs, "_meta": {"title": node.get("title") or t}}

    def _spec_inputs(self, info: dict):
        order = info.get("input_order") or {}
        inp = info.get("input", {})
        for section in ("required", "optional"):
            names = order.get(section) or list(inp.get(section, {}).keys())
            for n in names:
                spec = inp.get(section, {}).get(n)
                if spec is not None:
                    yield n, spec

    def _is_widget(self, spec) -> bool:
        t = spec[0]
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if opts.get("forceInput"):
            return False
        if isinstance(t, list):
            return True
        if opts.get("widgetType"):  # e.g. "FLOAT,INT" inputs that still render as a number widget
            return True
        return t in SIMPLE_WIDGET_TYPES or t == "COMFY_DYNAMICCOMBO_V3"

    def _assign_widgets(self, info: dict, vals: list, out: dict, linked: dict):
        pos = [0]

        def take():
            if pos[0] >= len(vals):
                return None, False
            v = vals[pos[0]]
            pos[0] += 1
            return v, True

        def walk(specs, prefix=""):
            for name, spec in specs:
                full = prefix + name
                if not self._is_widget(spec):
                    continue
                t = spec[0]
                opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                v, ok = take()
                if not ok:
                    continue
                if full not in linked:
                    out[full] = v
                if t == "COMFY_DYNAMICCOMBO_V3":
                    for o in opts.get("options", []):
                        if o.get("key") == v:
                            sub = o.get("inputs", {})
                            subspecs = []
                            for section in ("required", "optional"):
                                subspecs += list(sub.get(section, {}).items())
                            walk(subspecs, full + ".")
                            break
                elif opts.get("control_after_generate") and pos[0] < len(vals) and vals[pos[0]] in CONTROL_VALUES:
                    take()

        walk(list(self._spec_inputs(info)))

    # ---------------------------------------------------------------- pruning
    def _prune(self):
        for k in [k for k, n in self.api.items() if n["class_type"] in PREVIEW_TYPES]:
            del self.api[k]
        outputs = [k for k, n in self.api.items() if self.oi.get(n["class_type"], {}).get("output_node")]
        keep: set[str] = set()
        stack = list(outputs)
        while stack:
            k = stack.pop()
            if k in keep or k not in self.api:
                continue
            keep.add(k)
            for v in self.api[k]["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    stack.append(v[0])
        for k in list(self.api):
            if k not in keep:
                del self.api[k]
        # drop dangling links to removed nodes
        for n in self.api.values():
            for name, v in list(n["inputs"].items()):
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in self.api:
                    del n["inputs"][name]


def prune_unreachable(api: dict, object_info: dict) -> dict:
    """Drop everything that does not feed an output node (SaveImage/SaveVideo/...)."""
    outputs = [k for k, n in api.items() if object_info.get(n["class_type"], {}).get("output_node")]
    keep: set[str] = set()
    stack = list(outputs)
    while stack:
        k = stack.pop()
        if k in keep or k not in api:
            continue
        keep.add(k)
        for v in api[k]["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                stack.append(v[0])
    return {k: v for k, v in api.items() if k in keep}


def ui_to_api(ui: dict, object_info: dict) -> dict:
    ui = copy.deepcopy(ui)
    if "nodes" not in ui:
        raise ConvertError("not a UI-format workflow (no 'nodes')")
    return Converter(ui, object_info).run()


def is_api_format(d: dict) -> bool:
    return isinstance(d, dict) and d and all(isinstance(v, dict) and "class_type" in v for v in d.values())
