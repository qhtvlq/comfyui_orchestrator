# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Shannon Barrera
# This file runs inside Blender and uses its `bpy` API, so it is licensed under the GPL (full text in
# LICENSES/GPL-3.0.txt). The rest of the project is MIT (see LICENSE); the Orchestrator only launches this
# script as a separate Blender process.
"""Blender side of the choreographed-motion control video. Run headless by orchestrator/motiongfx.py:

  blender -b --factory-startup -P scripts/blender_control.py -- --plan plan.json --out frames_dir --style silhouette|depth --width W --height H --frames N --seconds S

Builds a small 3D scene from the motion plan (the plan is in picture coordinates, see motiongfx.py): a level pinhole camera whose horizon sits where the keyframe's does, a ground plane, and one proxy per
subject (a walking mannequin for a person, an ellipsoid for anything else) placed by unprojecting the subject's feet from the keyframe onto the ground. The mannequin's gait is procedural: the plan's `pace`
(still / walk / run) sets the amplitude and the cadence, the track sets where the body goes. Renders PNG frames with Cycles on the CPU (flat emission, a few samples),
so nothing here touches the GPU.
"""
import argparse
import json
import math
import sys

import bpy
from mathutils import Vector

FOV_DEG = 40.0        # horizontal field of view assumed for the keyframe (a normal lens)
RUN_SPEED = 3.0   # m/s; only used to tell a run from a walk when the plan gives no pace


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", default="silhouette", choices=["silhouette", "depth", "detailed"])
    ap.add_argument("--palette", help="JSON: sRGB colours (0..1) per body part of the first subject, sampled from the keyframe (detailed style)")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    return ap.parse_args(a)


def interp(keys, t, fields):
    """Smoothstep interpolation between the surrounding keyframes (same as motiongfx._interp)."""
    if t <= keys[0]["t"]:
        return {f: keys[0][f] for f in fields}
    for a, b in zip(keys, keys[1:]):
        if t <= b["t"]:
            u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
            u = u * u * (3 - 2 * u)
            return {f: a[f] + (b[f] - a[f]) * u for f in fields}
    return {f: keys[-1][f] for f in fields}


# ---------------------------------------------------------------------------------------------- materials
def lin(c):
    """sRGB value (0..1) -> the linear value Blender wants, so the picture comes out the gray it says."""
    return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92


def emission_material(name, color=None, depth_range=None, peak=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    if depth_range:          # near = white, far = black, by distance along the view direction
        cam = nt.nodes.new("ShaderNodeCameraData")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = depth_range[0]
        mr.inputs["From Max"].default_value = depth_range[1]
        mr.inputs["To Min"].default_value = peak
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (*[lin(c) for c in color], 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


# ---------------------------------------------------------------------------------------------- proxies
def _limb(name, parent, length, radius, mat, at=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=length, vertices=12, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.parent = parent
    o.location = (at[0], at[1], at[2] - length / 2)
    o.data.materials.append(mat)
    return o


def _pivot(name, parent, loc):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.parent = parent
    e.location = loc
    return e


def make_person(H, mat):
    """Mannequin of height H (m), facing +Y, origin between the feet. Returns the parts the gait drives."""
    root = _pivot("person", None, (0, 0, 0))
    leg = 0.49 * H
    pelvis = _pivot("pelvis", root, (0, 0, leg))
    # torso + head
    bpy.ops.mesh.primitive_cylinder_add(radius=0.095 * H, depth=0.30 * H, vertices=14, location=(0, 0, 0))
    torso = bpy.context.active_object
    torso.parent, torso.location = pelvis, (0, 0, 0.15 * H)
    torso.scale = (1.0, 0.62, 1.0)
    torso.data.materials.append(mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.065 * H, segments=16, ring_count=10, location=(0, 0, 0))
    head = bpy.context.active_object
    head.parent, head.location = pelvis, (0, 0.01 * H, 0.38 * H)
    head.data.materials.append(mat)
    parts = {"root": root, "pelvis": pelvis, "legs": [], "arms": []}
    for side in (-1, 1):
        hip = _pivot("hip", pelvis, (side * 0.055 * H, 0, 0))
        _limb("thigh", hip, 0.245 * H, 0.04 * H, mat)
        knee = _pivot("knee", hip, (0, 0, -0.245 * H))
        _limb("shin", knee, 0.245 * H, 0.032 * H, mat)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
        foot = bpy.context.active_object
        foot.parent, foot.location, foot.scale = knee, (0, 0.04 * H, -0.245 * H), (0.05 * H, 0.14 * H, 0.04 * H)
        foot.data.materials.append(mat)
        sh = _pivot("shoulder", pelvis, (side * 0.125 * H, 0, 0.29 * H))
        _limb("upperarm", sh, 0.17 * H, 0.03 * H, mat)
        el = _pivot("elbow", sh, (0, 0, -0.17 * H))
        _limb("forearm", el, 0.15 * H, 0.025 * H, mat)
        parts["legs"].append((hip, knee))
        parts["arms"].append((sh, el))
    parts["leg_len"], parts["H"] = leg, H
    return parts


def lit_material(name, srgb, rough=0.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*[lin(c) for c in srgb], 1.0)
    b.inputs["Roughness"].default_value = rough
    return m


def _prim(kind, parent, loc, scale=(1, 1, 1), mat=None, **kw):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kw)
    o = bpy.context.active_object
    o.parent, o.location, o.scale = parent, loc, scale
    if mat:
        o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def make_person_detailed(H, pal):
    """A figure that can stand in for the keyframe's person: skin, hair, a nose to show which way it faces, a coat (sleeves + a skirt down to the hem the keyframe shows), trousers, shoes, hands."""
    mats = {k: lit_material(k, pal[k]) for k in ("skin", "hair", "coat", "legs", "shoes")}
    root = _pivot("person", None, (0, 0, 0))
    leg = 0.49 * H
    pelvis = _pivot("pelvis", root, (0, 0, leg))
    _prim("cylinder", pelvis, (0, 0, 0.155 * H), (1, 0.66, 1), mats["coat"], radius=0.1 * H, depth=0.31 * H, vertices=24)             # torso (coat)
    _prim("uv_sphere", pelvis, (0, 0, 0.31 * H), (1.25, 0.7, 0.45), mats["coat"], radius=0.1 * H, segments=20, ring_count=12)           # shoulders
    _prim("cylinder", pelvis, (0, 0.005 * H, 0.345 * H), mat=mats["skin"], radius=0.028 * H, depth=0.06 * H, vertices=14)               # neck
    _prim("uv_sphere", pelvis, (0, 0.012 * H, 0.405 * H), (0.82, 0.95, 1.08), mats["skin"], radius=0.062 * H, segments=24, ring_count=16)  # head
    _prim("uv_sphere", pelvis, (0, -0.006 * H, 0.425 * H), (0.88, 1.0, 0.95), mats["hair"], radius=0.066 * H, segments=24, ring_count=16)  # hair, a touch up and back
    _prim("cone", pelvis, (0, 0.074 * H, 0.402 * H), (1, 1, 1), mats["skin"], radius1=0.013 * H, radius2=0.002 * H, depth=0.03 * H, vertices=10).rotation_euler = (math.radians(-90), 0, 0)  # nose
    parts = {"root": root, "pelvis": pelvis, "legs": [], "arms": [], "skirt": None}
    hem = pal.get("hem", 0.0)                                   # height of the coat's hem above the ground, as a fraction of H (0 = no long coat)
    if hem > 0.2:
        top = leg + 0.03 * H
        depth = max(0.05 * H, top - hem * H)
        sk = _prim("cone", pelvis, (0, 0, 0.03 * H - depth / 2), (1, 0.8, 1), mats["coat"], radius1=0.155 * H, radius2=0.105 * H, depth=depth, vertices=28)
        parts["skirt"] = sk
    for side in (-1, 1):
        hip = _pivot("hip", pelvis, (side * 0.055 * H, 0, 0))
        _prim("cylinder", hip, (0, 0, -0.1225 * H), mat=mats["legs"], radius=0.045 * H, depth=0.245 * H, vertices=14)
        knee = _pivot("knee", hip, (0, 0, -0.245 * H))
        _prim("cylinder", knee, (0, 0, -0.1225 * H), mat=mats["legs"], radius=0.036 * H, depth=0.245 * H, vertices=14)
        _prim("uv_sphere", knee, (0, 0.045 * H, -0.248 * H), (0.55, 1.5, 0.55), mats["shoes"], radius=0.06 * H, segments=14, ring_count=10)    # shoe
        sh = _pivot("shoulder", pelvis, (side * 0.13 * H, 0, 0.29 * H))
        _prim("cylinder", sh, (0, 0, -0.085 * H), mat=mats["coat"], radius=0.034 * H, depth=0.17 * H, vertices=12)
        el = _pivot("elbow", sh, (0, 0, -0.17 * H))
        _prim("cylinder", el, (0, 0, -0.075 * H), mat=mats["coat"], radius=0.029 * H, depth=0.15 * H, vertices=12)
        _prim("uv_sphere", el, (0, 0, -0.165 * H), (0.8, 1, 1.2), mats["skin"], radius=0.03 * H, segments=12, ring_count=8)                    # hand
        parts["legs"].append((hip, knee))
        parts["arms"].append((sh, el))
    parts["leg_len"], parts["H"] = leg, H
    return parts


def make_blob(w, d, H, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=24, ring_count=14, location=(0, 0, 0))
    o = bpy.context.active_object
    o.scale = (w / 2, d / 2, H / 2)
    o.data.materials.append(mat)
    root = _pivot("blob", None, (0, 0, 0))
    o.parent, o.location = root, (0, 0, H / 2)
    return {"root": root, "H": H, "body": o}


def pose_person(parts, phase, amp, run):
    """Gait pose: hips swing, knees flex in the swing phase, arms counter-swing. amp 0 = standing."""
    H = parts["H"]
    knee_max = 1.1 if run else 0.9
    for i, (hip, knee) in enumerate(parts["legs"]):
        ph = phase + (math.pi if i else 0.0)
        hip.rotation_euler = (amp * math.sin(ph), 0, 0)
        knee.rotation_euler = (-knee_max * amp / (0.8 if run else 0.45) * (0.15 + 0.85 * max(0.0, math.cos(ph))) * 0.55, 0, 0)
    for i, (sh, el) in enumerate(parts["arms"]):
        ph = phase + (0.0 if i else math.pi)         # an arm swings against the leg on its own side
        sh.rotation_euler = (-0.8 * amp * math.sin(ph), 0, 0)
        el.rotation_euler = (-(0.15 + (0.9 if run else 0.35) * amp / 0.45 * 0.5 * (1 + math.sin(ph))), 0, 0)
    if parts.get("skirt") is not None:                           # the coat skirt lags and flares with the stride
        parts["skirt"].rotation_euler = (0.18 * amp * math.sin(2 * phase + 0.6), 0, 0)
        parts["skirt"].scale = (1 + 0.1 * amp, 0.8 + 0.25 * amp * (1 + math.sin(phase)) / 2, 1)
    parts["pelvis"].location.z = parts["leg_len"] * (1 - 0.04 * min(1.0, amp / 0.45)) + 0.012 * H * min(1.0, amp / 0.45) * math.cos(2 * phase)


# ---------------------------------------------------------------------------------------------- main
def main():
    a = args()
    plan = json.load(open(a.plan))
    W, Hpx, N = a.width, a.height, a.frames
    fpx = (W / 2) / math.tan(math.radians(FOV_DEG) / 2)
    v_h = plan.get("horizon_y", 0.45)

    # clean scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 6
    sc.cycles.use_denoising = False
    sc.cycles.filter_width = 1.0
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, Hpx, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"

    # camera: level, at height Hc, horizon at picture row v_h. Hc comes from the first subject: its feet row and its height in pixels fix the distance and so the eye height.
    s0 = plan["subjects"][0]
    bb = s0["bbox"]
    hb_px = max(2.0, (bb[3] - bb[1]) * Hpx)
    foot_dv = max(0.03, bb[3] - v_h) * Hpx
    Hc = s0["height_m"] * foot_dv / hb_px
    d_ref = fpx * s0["height_m"] / hb_px

    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 18.0 / math.tan(math.radians(FOV_DEG) / 2)
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_euler = (math.radians(90), 0, 0)             # looks along +Y, level

    def ground_point(u, v):
        """Picture point (0..1) on the ground plane -> world (x, y) in metres."""
        dv = max(0.02, v - v_h) * Hpx
        d = Hc * fpx / dv
        return ((u - 0.5) * W * d / fpx, d)

    # materials + ground
    pal = None
    if a.style == "detailed":
        pal = json.load(open(a.palette)) if a.palette else None
        if not pal:
            pal = {"skin": (0.8, 0.62, 0.5), "hair": (0.25, 0.2, 0.17), "coat": (0.4, 0.4, 0.42), "legs": (0.15, 0.15, 0.17), "shoes": (0.1, 0.07, 0.05), "hem": 0.4}
        sc.render.film_transparent = True
        sc.render.image_settings.color_mode = "RGBA"
        sc.cycles.samples = 24
        sc.cycles.use_denoising = True
        bg = (0.78, 0.78, 0.8)
        body_mat = lit_material("body", (0.5, 0.5, 0.5))
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy, sun.data.angle = 3.0, math.radians(8)
        sun.rotation_euler = (math.radians(48), math.radians(8), math.radians(-35))
        sc.collection.objects.link(sun)
    elif a.style == "silhouette":
        bg = (0.5, 0.5, 0.5)
        body_mat = emission_material("body", color=(0.16, 0.16, 0.16))
    else:
        far = max(d_ref * 3.0, 20.0)
        bg = (0.0, 0.0, 0.0)
        body_mat = emission_material("body", depth_range=(d_ref * 0.5, far))
        ground_mat = emission_material("ground", depth_range=(d_ref * 0.5, far), peak=0.45)      # dimmer than the subjects, so feet and legs stay visible
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bgn = world.node_tree.nodes["Background"]
    bgn.inputs["Color"].default_value = (*[lin(c) for c in bg], 1.0)
    bgn.inputs["Strength"].default_value = 1.0
    sc.world = world
    bpy.ops.mesh.primitive_plane_add(size=2000, location=(0, 300, 0))
    ground = bpy.context.active_object
    if a.style == "detailed":
        ground.is_shadow_catcher = True
    else:
        ground.data.materials.append(ground_mat if a.style == "depth" else emission_material("ground", color=bg))

    # subjects
    subs = []
    for s in plan["subjects"]:
        H = s["height_m"]
        if s["kind"] == "person" and pal and s is plan["subjects"][0]:
            parts = make_person_detailed(H, pal)
        elif s["kind"] == "person":
            parts = make_person(H, body_mat)
        else:
            x0, y0, x1, y1 = s["bbox"]
            u_c, v_f = (x0 + x1) / 2, y1
            _, d = ground_point(u_c, v_f)
            w_world = max(0.3, (x1 - x0) * W * d / fpx)
            parts = make_blob(w_world, w_world * 0.7 if s["kind"] != "vehicle" else w_world * 0.4, H, body_mat)
        subs.append((s, parts))

    # ground track of every subject over the clip, then heading / speed / gait phase from it
    tracks = []
    for s, parts in subs:
        bb = s["bbox"]
        u0, v0 = (bb[0] + bb[2]) / 2, bb[3]
        pts = []
        for i in range(N):
            t = i / max(1, N - 1)
            d = interp(s["track"], t, ("x", "y"))
            pts.append(ground_point(min(1.2, max(-0.2, u0 + d["x"])), max(v_h + 0.02, min(1.3, v0 + d["y"]))))
        tracks.append(pts)
    dt = a.seconds / max(1, N - 1)
    sim = []
    for (s, parts), pts in zip(subs, tracks):
        sm = []
        for i in range(N):                                   # 5-frame moving average against jitter
            lo, hi = max(0, i - 2), min(N, i + 3)
            sm.append((sum(p[0] for p in pts[lo:hi]) / (hi - lo), sum(p[1] for p in pts[lo:hi]) / (hi - lo)))
        total = (sm[-1][0] - sm[0][0], sm[-1][1] - sm[0][1])
        yaw = math.atan2(-total[0], total[1]) if math.hypot(*total) > 0.2 else math.pi      # still: faces the camera
        rows, phase = [], 0.0
        pace = s.get("pace", "auto")
        if pace == "auto":                                   # no word from the plan: a subject that travels is walking (or running when fast), one that does not is standing
            avg = math.hypot(*total) / a.seconds
            pace = "still" if avg < 0.15 else ("run" if avg > RUN_SPEED * 0.8 else "walk")
        run = pace == "run"
        amp = 0.0 if pace == "still" else (0.8 if run else 0.45)
        cadence = (1.4 if run else 0.9) * (1.75 / s["height_m"]) ** 0.5            # gait cycles per second
        for i in range(N):
            j, k = min(N - 1, i + 1), max(0, i - 1)
            vx, vy = (sm[j][0] - sm[k][0]) / ((j - k) * dt or 1), (sm[j][1] - sm[k][1]) / ((j - k) * dt or 1)
            if math.hypot(vx, vy) > 0.25:
                target = math.atan2(-vx, vy)
                dy = (target - yaw + math.pi) % (2 * math.pi) - math.pi
                yaw += max(-0.25, min(0.25, dy))             # turn smoothly
            if i:
                phase += 2 * math.pi * cadence * dt           # the legs cycle at a natural cadence; the track decides where the body goes
            rows.append((sm[i], yaw, phase, amp, run))
        sim.append(rows)

    # render
    import os
    os.makedirs(a.out, exist_ok=True)
    for i in range(N):
        t = i / max(1, N - 1)
        c = interp(plan["camera"], t, ("zoom", "pan_x", "pan_y"))
        cam.location = (0, d_ref * (1 - 1 / max(0.3, c["zoom"])), Hc)       # a push-in is a dolly
        cam_data.shift_x = c["pan_x"]
        cam_data.shift_y = (v_h - 0.5) * Hpx / W - c["pan_y"] * Hpx / W
        for (s, parts), rows in zip(subs, sim):
            (x, y), yaw, phase, amp, run = rows[i]
            parts["root"].location = (x, y, 0)
            parts["root"].rotation_euler = (0, 0, yaw)
            if s["kind"] == "person":
                pose_person(parts, phase, amp, run)
            elif amp > 0:                                                       # a gentle bob so it does not slide rigidly
                parts["body"].location.z = parts["H"] / 2 + 0.03 * parts["H"] * abs(math.sin(phase))
        sc.render.filepath = os.path.join(a.out, f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)


main()
