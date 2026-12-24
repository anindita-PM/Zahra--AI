"""Dynamic modular CC0 .mhclo garment assembly, CPU fit-tension 3D fold sculpting, and fabric PBR synthesis.

Runs inside Blender's bundled Python alongside `blender_worker.py`, `anatomy_morphs.py`, and `skin_pbr.py`.
100% pure CPU (zero skin extrusion, zero heavy multi-frame cloth physics, zero GPU dependencies).
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

_FABRIC_TILE_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

_CANONICAL_DENIM_CUTS = {
    "skinny": "jeans_skinny",
    "slim": "jeans_slim",
    "straight": "jeans_straight",
    "relaxed": "jeans_relaxed",
    "bootcut": "jeans_bootcut",
    "wide": "jeans_wide_leg",
    "wide_leg": "jeans_wide_leg",
    "baggy": "jeans_wide_leg",
    "jeans_skinny": "jeans_skinny",
    "jeans_slim": "jeans_slim",
    "jeans_straight": "jeans_straight",
    "jeans_relaxed": "jeans_relaxed",
    "jeans_bootcut": "jeans_bootcut",
    "jeans_wide_leg": "jeans_wide_leg",
}

_TOP_ALIASES = {
    "tshirt_fitted": "tshirt_crew",
    "tshirt_relaxed": "tshirt_crew",
    "tank_top": "tank_sleeveless",
    "longsleeve_tee": "sweater_knit",
    "button_shirt": "shirt_button_long",
    "hoodie_sweater": "hoodie",
}

_OCCLUDING_TOPS_FOR_TRYON = {"kurta_tunic", "hoodie", "sweater_knit"}

_ARCHETYPE_DEFAULT_EASE_CM = {
    # Fitted / tight
    "jeans_skinny": 1.0,
    "leggings": 0.6,
    "dress_bodycon": 0.8,
    "crop_top": 1.4,
    "tank_sleeveless": 1.8,
    # Slim / tailored
    "jeans_slim": 2.4,
    "tshirt_crew": 2.8,
    "tshirt_vneck": 2.8,
    "polo_shirt": 3.0,
    "shirt_button_short": 3.2,
    "shirt_button_long": 3.4,
    # Regular / straight
    "jeans_straight": 4.0,
    "jeans_bootcut": 3.8,
    "chinos_trousers": 4.2,
    "shorts": 4.5,
    "blazer_jacket": 5.2,
    "denim_leather_jacket": 5.0,
    # Relaxed / loose / draped
    "jeans_relaxed": 6.2,
    "jeans_wide_leg": 7.8,
    "joggers": 6.0,
    "hoodie": 7.0,
    "sweater_knit": 5.8,
    "kurta_tunic": 7.5,
    "cardigan_open": 6.8,
    "coat_long": 8.0,
    "skirt_mini": 6.5,
    "skirt_midi_maxi": 8.5,
    "dress_mini": 5.5,
    "dress_midi_aline": 8.0,
    "dress_maxi": 8.5,
    "hijab": 3.0,
    "cap_hat": 1.5,
}

_FABRIC_DEFAULT_ROUGHNESS = {
    "denim_twill": 0.82,
    "cotton_jersey": 0.84,
    "oxford_poplin": 0.72,
    "hoodie_fleece": 0.88,
    "wool_blazer": 0.78,
    "chiffon_dress": 0.68,
    "pleated_skirt": 0.66,
    "chino_cotton": 0.76,
    "leather_shoe": 0.38,
    "canvas_sneaker": 0.84,
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _norm_token(val: str | None) -> str:
    return str(val or "").lower().strip().replace("-", "_").replace(" ", "_")


def _fnum(data: dict | None, key: str, default: float = 0.0) -> float:
    try:
        val = (data or {}).get(key, default)
        return float(default if val is None else val)
    except (TypeError, ValueError):
        return float(default)


def _srgb_to_linear(c: float) -> float:
    c = _clamp(c, 0.0, 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex_to_rgb(hex_color: str | None, fallback: tuple[float, float, float] = (0.55, 0.45, 0.38)) -> tuple[float, float, float]:
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return fallback
    try:
        return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return fallback


def _ensure_object_mode() -> None:
    try:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass


def _mpfb_symbol(suffix: str, key: str):
    import addon_utils

    names = []
    for mod in addon_utils.modules():
        name = mod.__name__
        if name == "mpfb" or name.endswith(".mpfb"):
            names.append(name)
    if not names:
        names = [
            "mpfb",
            "bl_ext.user_default.mpfb",
            "bl_ext.blender_org.mpfb",
            "bl_ext.local.mpfb",
        ]
    for name in names:
        try:
            addon_utils.enable(name, default_set=False, persistent=False)
        except Exception:
            pass
        try:
            importlib.import_module(name)
        except Exception:
            pass
    for module_name, module in list(sys.modules.items()):
        if module_name.endswith(suffix) and hasattr(module, key):
            return getattr(module, key)
    raise ImportError(f"MPFB2 symbol not found: {suffix}.{key}")


def _pack_jpeg(name: str, arr: np.ndarray, colorspace: str = "sRGB"):
    try:
        import skin_pbr  # noqa: PLC0415

        if hasattr(skin_pbr, "pack_numpy_jpeg"):
            return skin_pbr.pack_numpy_jpeg(name, arr, colorspace=colorspace)
    except Exception:
        pass

    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
    tmp_img = bpy.data.images.new(f"__tmp_{name}", w, h, alpha=False)
    try:
        tmp_img.colorspace_settings.name = colorspace
    except Exception:
        pass
    tmp_img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    with tempfile.TemporaryDirectory() as tmp_dir:
        jpg_path = Path(tmp_dir) / f"{name}.jpg"
        tmp_img.filepath_raw = str(jpg_path)
        tmp_img.file_format = "JPEG"
        try:
            bpy.context.scene.render.image_settings.quality = 86
        except Exception:
            pass
        tmp_img.save()
        bpy.data.images.remove(tmp_img)
        packed = bpy.data.images.load(str(jpg_path))
        packed.name = name
        try:
            packed.colorspace_settings.name = colorspace
        except Exception:
            pass
        packed.pack()
        return packed


def _connect_gltf_occlusion(nt, occ_socket) -> None:
    try:
        import skin_pbr  # noqa: PLC0415

        if hasattr(skin_pbr, "_connect_gltf_occlusion"):
            skin_pbr._connect_gltf_occlusion(nt, occ_socket)
            return
    except Exception:
        pass
    try:
        ng = bpy.data.node_groups.get("glTF Material Output")
        if ng is None:
            ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        grp = nt.nodes.new("ShaderNodeGroup")
        grp.node_tree = ng
        if "Occlusion" in grp.inputs:
            nt.links.new(occ_socket, grp.inputs["Occlusion"])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Legacy geometric polish helpers (kept for backward compatibility)
# ---------------------------------------------------------------------------

def _boundary_loops_local(bm) -> list[list]:
    bm.edges.ensure_lookup_table()
    adj: dict = {}
    for edge in bm.edges:
        if edge.is_boundary:
            for vert in edge.verts:
                adj.setdefault(vert, []).append(edge)
    seen = set()
    loops = []
    for edge in bm.edges:
        if not edge.is_boundary or edge in seen:
            continue
        start = edge.verts[0]
        vert = edge.verts[1]
        loop = [start]
        prev = edge
        seen.add(edge)
        guard = 0
        while vert != start and guard < 100000:
            guard += 1
            loop.append(vert)
            nxt = None
            for other in adj.get(vert, []):
                if other is prev or other in seen or not other.is_boundary:
                    continue
                nxt = other
                break
            if nxt is None:
                break
            seen.add(nxt)
            prev = nxt
            vert = nxt.other_vert(vert)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _smooth_loop_verts(verts_set: set, passes: int = 4, alpha: float = 0.5) -> None:
    for _ in range(passes):
        updates = {}
        for v in verts_set:
            if not v.is_boundary:
                continue
            nbrs = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nbrs) != 2:
                continue
            updates[v] = Vector((
                _lerp(v.co.x, 0.5 * (nbrs[0].co.x + nbrs[1].co.x), alpha),
                _lerp(v.co.y, 0.5 * (nbrs[0].co.y + nbrs[1].co.y), alpha),
                _lerp(v.co.z, 0.5 * (nbrs[0].co.z + nbrs[1].co.z), alpha),
            ))
        for v, nco in updates.items():
            v.co = nco


def bridge_chest_drape(bm, z_lo: float, z_hi: float, torso_x_max: float, blend: float = 0.88) -> None:
    """Smoothly bridge front chest across bust apexes in X-slices so tops drape cleanly without vacuum-wrapping."""
    chest_lo = z_lo + 0.42 * (z_hi - z_lo)
    chest_hi = z_hi + 0.04
    slices: dict[int, list] = {}
    for v in bm.verts:
        if chest_lo <= v.co.z <= chest_hi and v.co.y < 0.0 and abs(v.co.x) <= torso_x_max * 0.96:
            slices.setdefault(int((v.co.z - chest_lo) / 0.012), []).append(v)
    for svs in slices.values():
        if len(svs) < 6:
            continue
        svs_sorted = sorted(svs, key=lambda v: v.co.x)
        hull = []
        for v in svs_sorted:
            p = (v.co.x, v.co.y)
            while len(hull) >= 2:
                ox, oy = hull[-2]
                ax, ay = hull[-1]
                if (ax - ox) * (p[1] - oy) - (ay - oy) * (p[0] - ox) <= 0.0:
                    hull.pop()
                else:
                    break
            hull.append(p)
        if len(hull) < 2:
            continue
        for v in svs:
            x = v.co.x
            target_y = v.co.y
            for i in range(len(hull) - 1):
                x0, y0 = hull[i]
                x1, y1 = hull[i + 1]
                if x0 <= x <= x1 and abs(x1 - x0) > 1e-6:
                    target_y = _lerp(y0, y1, (x - x0) / (x1 - x0))
                    break
            if target_y < v.co.y:
                v.co.y = _lerp(v.co.y, target_y, blend)


def cut_curved_neckline_and_collar(
    bm,
    neck_cx: float,
    neck_cy: float,
    neck_cut_r: float,
    neck_z_min: float,
    neck_z_max: float,
    add_collar: bool = True,
) -> None:
    """Cut a smooth anatomical front-dipped crewneck contour along the collarbone."""
    del add_collar
    bm.faces.ensure_lookup_table()
    z_base = neck_z_min + 0.36 * (neck_z_max - neck_z_min)
    r_x = neck_cut_r * 0.68
    r_y = neck_cut_r * 0.74

    def cut_z_at(x: float, y: float) -> float:
        del x
        dy_norm = _clamp((y - neck_cy) / max(0.02, r_y), -1.0, 1.0)
        return z_base + 0.022 * dy_norm

    dead = []
    for face in bm.faces:
        c = face.calc_center_median()
        if c.z > neck_z_max:
            dead.append(face)
            continue
        ell = math.hypot((c.x - neck_cx) / max(0.02, r_x), (c.y - neck_cy) / max(0.02, r_y))
        if c.z >= cut_z_at(c.x, c.y) and ell < 1.06:
            dead.append(face)
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")

    for _ in range(2):
        bm.faces.ensure_lookup_table()
        ear_faces = [
            f
            for f in bm.faces
            if f.calc_center_median().z >= neck_z_min - 0.02
            and sum(1 for v in f.verts if len(v.link_faces) <= 1) >= 1
            and math.hypot(f.calc_center_median().x - neck_cx, f.calc_center_median().y - neck_cy) < r_x * 1.25
        ]
        if not ear_faces:
            break
        bmesh.ops.delete(bm, geom=ear_faces, context="FACES")

    bm.verts.ensure_lookup_table()
    stray = [v for v in bm.verts if not v.link_faces]
    if stray:
        bmesh.ops.delete(bm, geom=stray, context="VERTS")

    loops = _boundary_loops_local(bm)
    neck_loops = [
        lp
        for lp in loops
        if sum(v.co.z for v in lp) / len(lp) >= neck_z_min - 0.03
        and max(math.hypot(v.co.x - neck_cx, v.co.y - neck_cy) for v in lp) < r_x * 1.95
    ]
    if not neck_loops:
        return
    neck_loop = max(neck_loops, key=lambda lp: sum(v.co.z for v in lp) / len(lp))
    neck_set = set(neck_loop)
    ring1 = {
        e.other_vert(v)
        for v in neck_set
        for e in v.link_edges
        if e.other_vert(v) not in neck_set and not e.other_vert(v).is_boundary
    }
    for v in neck_loop:
        v.co.z = _lerp(v.co.z, cut_z_at(v.co.x, v.co.y), 0.72)
    _smooth_loop_verts(neck_set, passes=8, alpha=0.55)
    for _ in range(3):
        updates = {}
        for v in ring1:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if len(nbrs) >= 3:
                avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                updates[v] = Vector((v.co.x, v.co.y, _lerp(v.co.z, avg.z, 0.45)))
        for v, nco in updates.items():
            v.co = nco


def _clean_boundary_ear_faces(bm) -> int:
    """Delete dangling ear triangles/quads on open boundaries to prevent sawtooth spikes."""
    removed = 0
    for _ in range(3):
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        ear_faces = [
            f
            for f in bm.faces
            if sum(1 for e in f.edges if e.is_boundary) >= 2
            or any(len(v.link_faces) <= 1 for v in f.verts)
        ]
        if not ear_faces:
            break
        removed += len(ear_faces)
        bmesh.ops.delete(bm, geom=ear_faces, context="FACES")
    bm.verts.ensure_lookup_table()
    stray = [v for v in bm.verts if not v.link_faces]
    if stray:
        bmesh.ops.delete(bm, geom=stray, context="VERTS")
    return removed


def polish_arm_sleeves(bm, arms: dict, sleeve: str, torso_x_max: float) -> None:
    """Flatten sleeve cuff boundary loops perpendicular to the natural arm axis."""
    if sleeve == "none" or not arms:
        return
    for side, (shoulder, elbow, wrist) in arms.items():
        seg_a = Vector(shoulder if sleeve == "short" else elbow)
        seg_b = Vector(elbow if sleeve == "short" else wrist)
        axis = seg_b - seg_a
        if axis.length_squared < 1e-6:
            continue
        axis_n = axis.normalized()
        for lp in _boundary_loops_local(bm):
            if len(lp) > 84:
                continue
            avg_x = sum(v.co.x for v in lp) / len(lp)
            if avg_x * side <= torso_x_max * 0.85:
                continue
            avg_p = sum((v.co for v in lp), Vector((0.0, 0.0, 0.0))) / len(lp)
            plane_d = avg_p.dot(axis_n)
            for v in lp:
                dv = v.co.dot(axis_n) - plane_d
                v.co -= axis_n * dv
            lp_set = set(lp)
            _smooth_loop_verts(lp_set, passes=6, alpha=0.55)
            ring1 = {
                e.other_vert(v)
                for v in lp_set
                for e in v.link_edges
                if e.other_vert(v) not in lp_set and not e.other_vert(v).is_boundary
            }
            for _ in range(3):
                updates = {}
                for v in ring1:
                    nbrs = [e.other_vert(v).co for e in v.link_edges]
                    if len(nbrs) >= 3:
                        avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                        updates[v] = v.co.lerp(avg, 0.35)
                for v, nco in updates.items():
                    v.co = nco


def relax_sleeve_armhole(bm, arms: dict, sleeve: str, torso_x_max: float) -> None:
    """Pull bat-wing armhole webs onto the arm so sleeves drape instead of flaring."""
    if sleeve == "none" or not arms:
        return
    for side, (shoulder, elbow, wrist) in arms.items():
        seg_a = Vector(shoulder)
        seg_b = Vector(elbow if sleeve == "short" else wrist)
        axis = seg_b - seg_a
        if axis.length < 1e-4:
            continue
        axis_n = axis.normalized()
        length = axis.length
        sleeve_verts = []
        for v in bm.verts:
            if v.co.x * side < torso_x_max * 0.72:
                continue
            rel = v.co - seg_a
            t = rel.dot(axis_n) / length
            if t < -0.02 or t > 1.02:
                continue
            radial = rel - axis_n * (rel.dot(axis_n))
            r = radial.length
            max_r = 0.048 + 0.010 * (1.0 - min(1.0, abs(t - 0.35) * 1.6))
            if r > max_r and r < 0.18:
                v.co -= radial.normalized() * (r - max_r)
            if r < 0.16:
                sleeve_verts.append(v)
        for _ in range(3):
            updates = {}
            for v in sleeve_verts:
                nbrs = [e.other_vert(v).co for e in v.link_edges]
                if len(nbrs) >= 3:
                    avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                    updates[v] = v.co.lerp(avg, 0.35)
            for v, nco in updates.items():
                v.co = nco


def _sleeve_ease(archetype: str):
    """(ease_lo, ease_hi, min_clearance) in meters. None means sleeveless."""
    a = str(archetype or "").lower().strip()
    if a in ("tank_sleeveless", "tank_top", "crop_top"):
        return None
    if a in ("tshirt_crew", "tshirt_vneck", "polo_shirt", "tshirt_fitted", "tshirt_relaxed"):
        return (0.008, 0.012, 0.007)
    if a.startswith("shirt_button") or a == "button_shirt":
        return (0.012, 0.018, 0.007)
    if a in (
        "hoodie",
        "sweater_knit",
        "blazer_jacket",
        "hoodie_sweater",
        "longsleeve_tee",
        "denim_leather_jacket",
        "cardigan_open",
        "coat_long",
    ):
        return (0.018, 0.026, 0.018)
    if a.startswith("dress_"):
        return (0.012, 0.018, 0.007)
    return None


def _posed_upper_arms(human, rig) -> dict:
    """sign -> (shoulder, elbow, wrist) in world space."""
    arms: dict = {}
    if rig is not None and getattr(rig, "type", None) == "ARMATURE":
        rmw = rig.matrix_world
        for side in ("L", "R"):
            ua = rig.pose.bones.get(f"upperarm01.{side}")
            if ua is None:
                continue
            la = rig.pose.bones.get(f"lowerarm01.{side}")
            wrist_b = rig.pose.bones.get(f"wrist.{side}") or rig.pose.bones.get(f"hand.{side}")
            shoulder = rmw @ ua.head
            elbow = rmw @ (la.head if la is not None else ua.tail)
            wrist = rmw @ wrist_b.head if wrist_b is not None else (elbow + (elbow - shoulder))
            sign = 1.0 if shoulder.x >= 0.0 else -1.0
            arms[sign] = (Vector(shoulder), Vector(elbow), Vector(wrist))
        if len(arms) >= 2:
            return arms
    if human is None:
        return arms
    mw = human.matrix_world
    pts = [mw @ v.co for v in human.data.vertices]
    if len(pts) < 32:
        return arms
    z0 = min(p.z for p in pts)
    height = max(1e-4, max(p.z for p in pts) - z0)
    scale = height / 1.70
    for sign in (1.0, -1.0):
        if sign in arms:
            continue

        def _band(zfrac, xmin, sign=sign):
            zc = z0 + zfrac * height
            return [p for p in pts if abs(p.z - zc) < 0.025 * height and p.x * sign > xmin * scale]

        sh, el, wr = _band(0.78, 0.12), _band(0.63, 0.14), _band(0.50, 0.12)
        if len(sh) < 4 or len(el) < 4:
            continue
        shoulder = sum(sh, Vector((0.0, 0.0, 0.0))) / len(sh)
        elbow = sum(el, Vector((0.0, 0.0, 0.0))) / len(el)
        wrist = sum(wr, Vector((0.0, 0.0, 0.0))) / len(wr) if len(wr) >= 4 else elbow + (elbow - shoulder)
        arms[sign] = (shoulder, elbow, wrist)
    return arms


def _bake_armature_modifier(obj) -> None:
    """Bake the relaxed standing pose into `obj` vertex coordinates."""
    if obj is None or obj.type != "MESH":
        return
    arm_mods = [m for m in list(obj.modifiers) if m.type == "ARMATURE"]
    if not arm_mods:
        return
    _ensure_object_mode()
    if obj.data.shape_keys is not None:
        try:
            baked = obj.shape_key_add(name="__pose_bake", from_mix=True)
            coords = [baked.data[i].co.copy() for i in range(len(obj.data.vertices))]
            while obj.data.shape_keys:
                obj.shape_key_remove(obj.data.shape_keys.key_blocks[0])
            for vert, co in zip(obj.data.vertices, coords):
                vert.co = co
            obj.data.update()
        except Exception:
            pass
    mat_world = obj.matrix_world.copy()
    if obj.parent is not None:
        obj.parent = None
        obj.matrix_world = mat_world
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for mod in arm_mods:
        try:
            with bpy.context.temp_override(
                active_object=obj,
                object=obj,
                selected_objects=[obj],
                selected_editable_objects=[obj],
            ):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass
    obj.select_set(False)
    obj.data.update()


def _smooth_neckline_loop(obj) -> None:
    """Smooth the highest central open boundary (collar) before rim solidify."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) < 12:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    loops = [lp for lp in _boundary_loops_local(bm) if len(lp) >= 6]
    if not loops:
        bm.free()
        return
    zmax = max(v.co.z for v in bm.verts)
    neck = None
    best_z = -1e9
    for lp in loops:
        avg = sum((v.co for v in lp), Vector((0.0, 0.0, 0.0))) / len(lp)
        if avg.z < zmax - 0.14 or abs(avg.x) > 0.09 or len(lp) > 96:
            continue
        if avg.z > best_z:
            best_z = avg.z
            neck = lp
    if neck is not None:
        _smooth_loop_verts(set(neck), passes=8, alpha=0.62)
        bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _polish_vneck_loop(obj) -> None:
    """Cleanly smooth a V-neck opening while keeping its front-center V apex sharp."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) < 12:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    loops = [lp for lp in _boundary_loops_local(bm) if len(lp) >= 6]
    if not loops:
        bm.free()
        return
    zmax = max(v.co.z for v in bm.verts)
    neck = None
    best_z = -1e9
    for lp in loops:
        avg = sum((v.co for v in lp), Vector((0.0, 0.0, 0.0))) / len(lp)
        if avg.z < zmax - 0.16 or abs(avg.x) > 0.09 or len(lp) > 96:
            continue
        if avg.z > best_z:
            best_z = avg.z
            neck = lp
    if neck is not None:
        front_center = [v for v in neck if abs(v.co.x) < 0.035 and v.co.y < 0.0]
        apex = min(front_center, key=lambda v: v.co.z) if front_center else None
        smooth_set = set(neck) - ({apex} if apex is not None else set())
        _smooth_loop_verts(smooth_set, passes=2, alpha=0.25)
        bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _fit_sleeves_to_posed_arms(top_obj, human, rig, archetype) -> None:
    """Clamp posed sleeve vertices onto the upper arm and forearm at the archetype ease."""
    spec = _sleeve_ease(archetype)
    if spec is None or top_obj is None or human is None or not top_obj.data.vertices:
        return
    ease_lo, ease_hi, min_clear = spec
    target = max(min_clear, 0.5 * (ease_lo + ease_hi))
    arms = _posed_upper_arms(human, rig)
    if len(arms) < 1:
        return
    sleeve_kind = "short" if str(archetype or "") in (
        "tshirt_crew", "tshirt_vneck", "polo_shirt", "tshirt_fitted", "tshirt_relaxed", "shirt_button_short",
    ) else "long"
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    try:
        body_bvh = BVHTree.FromObject(human, deps)
    except Exception:
        return
    mw = top_obj.matrix_world
    inv = mw.inverted()
    mesh = top_obj.data
    shoulder_xs = [abs(seg[0].x) for seg in arms.values()]
    inner_x = (min(shoulder_xs) * 0.62) if shoulder_xs else 0.12
    sleeve_idx = []
    sleeve_elbows: dict[int, Vector] = {}
    for v in mesh.vertices:
        p = mw @ v.co
        if abs(p.x) <= inner_x:
            continue
        sign = 1.0 if p.x >= 0.0 else -1.0
        seg = arms.get(sign)
        if seg is None:
            continue
        shoulder, elbow, wrist = seg
        segments = [(shoulder, elbow)]
        if sleeve_kind == "long":
            segments.append((elbow, wrist))
        in_sleeve = False
        for seg_a, seg_b in segments:
            axis = seg_b - seg_a
            if axis.length < 1e-4:
                continue
            axis_n = axis.normalized()
            rel = p - seg_a
            along = rel.dot(axis_n)
            t = along / axis.length
            if -0.06 <= t <= 1.05:
                radial = (rel - axis_n * along).length
                if radial <= 0.22:
                    in_sleeve = True
                    break
        if not in_sleeve:
            continue
        loc, _normal, _idx, _dist = body_bvh.find_nearest(p, 0.22)
        if loc is None or abs(loc.x) < inner_x * 0.85:
            continue
        sleeve_idx.append(v.index)
        sleeve_elbows[v.index] = elbow
    if len(sleeve_idx) < 8:
        return
    elbow_idx_set = {i for i in sleeve_idx if (mw @ mesh.vertices[i].co - sleeve_elbows[i]).length < 0.085}
    for i in sleeve_idx:
        v = mesh.vertices[i]
        p = mw @ v.co
        loc, normal, _idx, _dist = body_bvh.find_nearest(p, 0.22)
        if loc is None or normal is None:
            continue
        n = Vector(normal)
        if n.length < 1e-8:
            continue
        n.normalize()
        if (p - loc).dot(n) < 0.0:
            n = -n
        signed = (p - loc).dot(n)
        in_elbow_zone = (p - sleeve_elbows[i]).length < 0.068
        if signed > ease_hi and not in_elbow_zone:
            desired = max(min_clear, min(ease_hi, target))
        elif signed < max(min_clear, ease_lo):
            desired = max(min_clear, ease_lo)
        else:
            continue
        v.co = inv @ p.lerp(loc + n * desired, 0.80)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    sel = [bm.verts[i] for i in sleeve_idx if i < len(bm.verts)]
    for _ in range(4):
        updates = {}
        for v in sel:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if len(nbrs) < 2:
                continue
            avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
            delta = avg - v.co
            nrm = v.normal
            if nrm.length > 1e-8:
                delta = delta - nrm * delta.dot(nrm)
            updates[v] = v.co + delta * 0.45
        for v, co in updates.items():
            v.co = co
    elbow_sel = [bm.verts[i] for i in elbow_idx_set if i < len(bm.verts) and not bm.verts[i].is_boundary]
    for _ in range(6):
        updates = {}
        for v in elbow_sel:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if len(nbrs) < 3:
                continue
            avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
            delta = avg - v.co
            nrm = v.normal
            if nrm.length > 1e-8:
                delta = delta - nrm * delta.dot(nrm)
            updates[v] = v.co + delta * 0.55
        for v, co in updates.items():
            v.co = co
    _clean_boundary_ear_faces(bm)
    arms_local = {sign: (inv @ sh, inv @ el, inv @ wr) for sign, (sh, el, wr) in arms.items()}
    polish_arm_sleeves(bm, arms_local, sleeve_kind, inner_x)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _pose_fit_sleeves(slots_built, human, rig) -> None:
    for slot_name in ("top", "outerwear", "fullbody"):
        info = slots_built.get(slot_name) or {}
        obj = info.get("object")
        if obj is None:
            continue
        arch = str(info.get("archetype") or "")
        preserve_neck = (arch in _COLLARED_ARCHETYPES) or (arch == "tshirt_vneck")
        _bake_armature_modifier(obj)
        _fit_sleeves_to_posed_arms(obj, human, rig, arch)
        _smooth_open_boundary_rims(obj, passes=4, alpha=0.45, skip_neckline=preserve_neck)
        if not preserve_neck:
            _smooth_neckline_loop(obj)
        elif arch == "tshirt_vneck":
            _polish_vneck_loop(obj)


def polish_pants_trims(bm, hem: float, rise_z: float) -> None:
    """Keep top waistband horizontal and smooth ankle hems cleanly."""
    for lp in _boundary_loops_local(bm):
        avg_z = sum(v.co.z for v in lp) / len(lp)
        if avg_z >= rise_z - 0.055:
            for v in lp:
                v.co.z = _lerp(v.co.z, rise_z, 0.85)
            _smooth_loop_verts(set(lp), passes=4, alpha=0.50)
        elif avg_z <= hem + 0.065:
            for v in lp:
                v.co.z = _lerp(v.co.z, hem, 0.85)
            _smooth_loop_verts(set(lp), passes=4, alpha=0.50)


def add_wrinkles_and_orm(
    size: int,
    is_pants: bool,
    h_map: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    seam_mask: np.ndarray | None = None,
    fabric_roughness: np.ndarray | None = None,
    base_roughness: float = 0.84,
    has_metal_hardware: bool | None = None,
    is_button_front: bool = False,
    is_skirt: bool = False,
    is_zip_front: bool = False,
) -> np.ndarray:
    """Inject cloth crease relief into h_map and synthesize packed ORM (R=AO, G=Roughness, B=Metallic)."""
    u = xx / float(size)
    v = yy / float(size)
    ao = np.ones((size, size), dtype=np.float32)

    if fabric_roughness is not None and fabric_roughness.shape == (size, size):
        rough = fabric_roughness.astype(np.float32).copy()
    else:
        rng = np.random.default_rng(99 if is_pants else 77)
        rough = np.full((size, size), float(base_roughness), dtype=np.float32)
        rough += rng.uniform(-0.025, 0.025, (size, size)).astype(np.float32)
    metal = np.zeros((size, size), dtype=np.float32)

    if is_pants and not is_skirt:
        front_whisker = (
            np.exp(-(((v - 0.76) / 0.055) ** 2))
            * np.exp(-(((u - 0.25) / 0.16) ** 2))
            * np.sin(v * 95.0 + 3.0 * np.cos(u * 22.0))
        )
        knee_back = (
            np.exp(-(((v - 0.42) / 0.05) ** 2))
            * ((u >= 0.54) & (u <= 0.96)).astype(np.float32)
            * np.sin(v * 115.0)
        )
        ankle_stack = np.exp(-(((v - 0.06) / 0.04) ** 2)) * np.sin(v * 130.0)
        h_map += 0.18 * front_whisker + 0.20 * knee_back + 0.12 * ankle_stack

        # Hardware: realistic scale top waistband button, front scoop-pocket rivets, and fly zipper track
        if has_metal_hardware is None or has_metal_hardware:
            btn_d = np.hypot((xx - 0.25 * size) / 0.85, yy - 0.915 * size)
            btn = btn_d <= (0.0052 * size)
            rivets = np.zeros((size, size), dtype=bool)
            for rx, ry in ((0.125, 0.880), (0.195, 0.872), (0.305, 0.872), (0.375, 0.880)):
                rivets |= np.hypot((xx - rx * size) / 0.85, yy - ry * size) <= (0.0024 * size)
            zip_track = (np.abs(xx - 0.256 * size) <= 0.0018 * size) & (yy >= 0.77 * size) & (yy <= 0.895 * size)
            hw = btn | rivets | zip_track
            rough[hw] = 0.28
            metal[hw] = 0.85
            h_map[btn] += 0.45
            h_map[rivets] += 0.32
            h_map[zip_track] += 0.24
            hw_ao = np.exp(-((btn_d / max(1.0, 0.009 * size)) ** 2)) * 0.22
            ao = np.clip(ao - hw_ao, 0.60, 1.0)

        if seam_mask is not None:
            ao = np.clip(ao - 0.24 * seam_mask, 0.58, 1.0)
        ao = np.clip(ao - 0.06 * np.abs(knee_back) - 0.05 * np.abs(front_whisker), 0.58, 1.0)
    elif is_skirt:
        pleat_wave = np.sin(u * 2.0 * math.pi * 12.0) * np.clip(1.0 - v, 0.0, 1.0)
        wb_ao = np.exp(-(((v - 0.93) / 0.025) ** 2))
        h_map += 0.14 * pleat_wave
        if seam_mask is not None:
            ao = np.clip(ao - 0.20 * seam_mask, 0.62, 1.0)
        ao = np.clip(ao - 0.14 * wb_ao - 0.10 * np.maximum(0.0, -pleat_wave), 0.62, 1.0)
    else:
        waist_drape = np.exp(-(((v - 0.22) / 0.16) ** 2)) * np.sin(u * 42.0 + v * 12.0) * 0.08
        collar_ao = np.exp(-(((v - 0.90) / 0.025) ** 2))
        h_map += waist_drape
        if is_zip_front:
            zip_teeth = (np.abs(xx - 0.25 * size) <= 2.2) & (yy >= 0.14 * size) & (yy <= 0.90 * size)
            zip_slider = (np.abs(xx - 0.25 * size) <= 4.0) & (yy >= 0.835 * size) & (yy <= 0.865 * size)
            hw_z = zip_teeth | zip_slider
            rough[hw_z] = 0.26
            metal[hw_z] = 0.85
            h_map[zip_teeth] += 0.42
            h_map[zip_slider] += 0.55
            ao = np.clip(
                ao - 0.18 * np.exp(-(((xx - 0.25 * size) / 4.5) ** 2)) * (yy >= 0.14 * size).astype(np.float32),
                0.62,
                1.0,
            )
        elif is_button_front:
            # Vertical placket buttons along front center u ~ 0.25
            for by in (0.34, 0.46, 0.58, 0.70, 0.82):
                bd = np.hypot(xx - 0.25 * size, yy - by * size)
                bmask = bd <= (0.0065 * size)
                rough[bmask] = 0.28
                metal[bmask] = 0.85
                h_map[bmask] += 0.48
                ao = np.clip(ao - 0.22 * np.exp(-((bd / max(1.0, 0.010 * size)) ** 2)), 0.62, 1.0)
        if seam_mask is not None:
            ao = np.clip(ao - 0.20 * seam_mask, 0.62, 1.0)
        ao = np.clip(ao - 0.12 * collar_ao - 0.05 * np.abs(waist_drape), 0.64, 1.0)

    rough = np.clip(rough, 0.22, 0.96)
    return np.stack([ao, rough, metal], axis=-1)


# ---------------------------------------------------------------------------
# Step 32: Modular .mhclo Outfit Assembly & Bone-Weight Binding
# ---------------------------------------------------------------------------

def _load_catalog(assets_dir: Path) -> dict:
    cat_path = assets_dir / "catalog.json"
    if not cat_path.is_file():
        return {}
    return json.loads(cat_path.read_text(encoding="utf-8"))


def _resolve_catalog_entry(
    catalog: dict,
    slot: str,
    archetype_or_id: str | None,
    assets_dir: Path,
) -> dict | None:
    if not archetype_or_id:
        return None
    key = str(archetype_or_id).lower().strip()
    if key in ("", "none", "null"):
        return None

    garments_meta = catalog.get("garments") or {}
    aliases = catalog.get("aliases") or {}

    if slot == "top":
        key = _TOP_ALIASES.get(key, key)
    elif slot == "bottom":
        b_aliases = aliases.get("bottoms") or {}
        key = b_aliases.get(key, key)
        key = _CANONICAL_DENIM_CUTS.get(key, key)

    if key in garments_meta:
        meta = dict(garments_meta[key])
        path = assets_dir / meta["path"]
        if path.is_file():
            meta["abs_path"] = path
            return meta

    section_map = {
        "top": "tops",
        "outerwear": "outerwear",
        "bottom": "bottoms",
        "fullbody": "dresses",
        "headwear": "headwear",
    }
    section = section_map.get(slot, slot)
    rel = (catalog.get(section) or {}).get(key)
    if rel:
        path = assets_dir / rel
        if path.is_file():
            stem = path.stem
            if stem in garments_meta:
                meta = dict(garments_meta[stem])
                meta["abs_path"] = path
                return meta
            return {
                "path": rel,
                "abs_path": path,
                "slot": slot,
                "archetype": stem,
                "gender_fit": "unisex",
                "layer_order": 2 if slot == "outerwear" else (3 if slot == "headwear" else 1),
                "fabric_preset": "denim_twill" if slot == "bottom" else "cotton_jersey",
                "supports_custom_cut": slot == "bottom",
                "open_boundary_margin_mm": 12,
            }
    return None


def _human_vertical_metrics(human) -> tuple[float, float, float]:
    """Return (z0, height, crotch_z) from the human mesh vertices."""
    body_vg = human.vertex_groups.get("body")
    if body_vg is not None:
        gidx = body_vg.index
        pts = [
            v.co
            for v in human.data.vertices
            if any(g.group == gidx and g.weight > 0.4 for g in v.groups)
        ]
    else:
        pts = [v.co for v in human.data.vertices]
    if not pts:
        pts = [v.co for v in human.data.vertices]
    z0 = min(p.z for p in pts)
    z1 = max(p.z for p in pts)
    height = max(1e-4, z1 - z0)
    scale = height / 1.70

    # Locate crotch Z where left/right leg cross-sections split
    z = z0 + 0.53 * height
    limit = z0 + 0.40 * height
    crotch_z = z0 + 0.465 * height
    while z >= limit:
        band = [p for p in pts if abs(p.z - z) < 0.010 * height and abs(p.x) < 0.24 * scale]
        mid = [p for p in band if abs(p.x) < 0.014 * scale]
        left = [p for p in band if p.x < -0.020 * scale]
        right = [p for p in band if p.x > 0.020 * scale]
        if left and right and len(mid) <= 1:
            crotch_z = min(z0 + 0.50 * height, z + 0.012 * height)
            break
        z -= 0.008 * height
    return z0, height, crotch_z


def _load_and_bind_mhclo(
    human,
    rig,
    mhclo_path: Path,
    obj_name: str,
    human_service,
    clothes_service,
    rig_service,
    mhclo_cls,
):
    """Load an .mhclo garment, fit it via barycentric weights to `human`, and bind weights to `rig`."""
    _ensure_object_mode()
    had_shape_keys = human.data.shape_keys is not None
    if not had_shape_keys:
        human.shape_key_add(name="Basis", from_mix=False)

    mhclo = mhclo_cls()
    mhclo.load(str(mhclo_path))
    clothes = mhclo.load_mesh(bpy.context)
    if clothes is None:
        raise RuntimeError(f"Failed to load garment mesh from {mhclo_path}")
    clothes.name = obj_name
    clothes.location = (0.0, 0.0, 0.0)
    clothes.rotation_euler = (0.0, 0.0, 0.0)
    clothes.scale = (1.0, 1.0, 1.0)
    for poly in clothes.data.polygons:
        poly.use_smooth = True

    clothes_service.fit_clothes_to_human(clothes, human, mhclo, set_parent=False)
    mhclo.set_scalings(bpy.context, human)
    _shade_smooth_mesh(clothes)

    if not had_shape_keys and human.data.shape_keys is not None:
        # Remove temporary Basis key if human previously had baked geometry
        try:
            while human.data.shape_keys and len(human.data.shape_keys.key_blocks) <= 1:
                human.shape_key_remove(human.data.shape_keys.key_blocks[0])
        except Exception:
            pass

    if rig is not None and rig.type == "ARMATURE":
        clothes.parent = rig
        clothes.matrix_parent_inverse = Matrix.Identity(4)
        try:
            clothes_service.interpolate_weights(human, clothes, rig, mhclo)
        except Exception:
            # Fallback to DataTransfer-like nearest vertex weight copy if mhclo vert map hits bounds
            _copy_nearest_bone_weights(human, clothes, rig)
        if rig_service is not None and hasattr(rig_service, "ensure_armature_modifier"):
            rig_service.ensure_armature_modifier(clothes, rig)
        else:
            arm_mod = clothes.modifiers.new(name="Armature", type="ARMATURE")
            arm_mod.object = rig
        for mod in clothes.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = True
    else:
        clothes.parent = human
        clothes.matrix_parent_inverse = Matrix.Identity(4)

    # glTF exports the mesh datablock name. Slot tests look up MPFBBottom / MPFBTop.
    clothes.data.name = obj_name
    clothes.data.materials.clear()
    clothes.data.update()
    return clothes


def _copy_nearest_bone_weights(human, clothes, rig) -> None:
    """Fallback barycentric-free nearest-vertex bone weight copy from human to garment."""
    bone_names = {b.name for b in rig.data.bones}
    idx_to_name = {g.index: g.name for g in human.vertex_groups if g.name in bone_names}
    if not idx_to_name:
        return
    from mathutils.kdtree import KDTree  # noqa: PLC0415

    kd = KDTree(len(human.data.vertices))
    for i, v in enumerate(human.data.vertices):
        kd.insert(v.co, i)
    kd.balance()

    vg_map: dict[str, Any] = {}
    for bname in idx_to_name.values():
        vg_map[bname] = clothes.vertex_groups.get(bname) or clothes.vertex_groups.new(name=bname)
    for cv in clothes.data.vertices:
        _co, h_idx, _dist = kd.find(cv.co)
        for gref in human.data.vertices[h_idx].groups:
            bname = idx_to_name.get(gref.group)
            if bname and gref.weight > 0.001:
                vg_map[bname].add([cv.index], gref.weight, "REPLACE")


def _apply_outerwear_clearance(outer_obj, inner_objs: list, clearance_m: float = 0.007) -> None:
    """Push outerwear vertices cleanly outward (+6-8 mm) relative to inner garment(s) in rest space."""
    valid_inners = [o for o in inner_objs if o is not None and len(o.data.vertices) > 0]
    if not valid_inners:
        return
    trees = []
    for inner in valid_inners:
        try:
            bm = bmesh.new()
            bm.from_mesh(inner.data)
            bm.normal_update()
            trees.append(BVHTree.FromBMesh(bm))
            bm.free()
        except Exception:
            pass
    if not trees:
        return

    outer_obj.data.update()
    for v in outer_obj.data.vertices:
        co = v.co
        no = v.normal
        if no.length < 1e-6:
            continue
        no_n = no.normalized()
        max_push = 0.0
        for tree in trees:
            loc, _t_no, _idx, dist = tree.find_nearest(co, clearance_m * 3.0)
            if loc is None:
                continue
            # Check if vertex is inside or within clearance_m of inner garment surface
            delta = co - loc
            signed = delta.dot(no_n)
            if dist < clearance_m or signed < clearance_m:
                need = clearance_m - max(0.0, signed)
                if need > max_push:
                    max_push = min(need, clearance_m * 1.45)
        if max_push > 1e-5:
            v.co = co + no_n * max_push
    outer_obj.data.update()


def _customize_bottom_cut_rise_length(
    obj,
    human,
    archetype: str,
    rise: str,
    length: str,
    product_fit: dict | None,
    measurements: dict | None,
    folded_hem: bool,
    top_obj=None,
    top_archetype: str = "",
    preferred_look: str = "perfect_fit",
    stretch_preference: str = "",
    is_tucked_top: bool = False,
) -> tuple[float, float, float]:
    """Adjust rise, hem length, product ease, look/stretch radial fit, and optional folded hem cuff on pants/jeans.

    Returns (hem_z, rise_z, crotch_z).
    """
    z0, height, crotch_z = _human_vertical_metrics(human)
    scale = height / 1.70
    verts = obj.data.vertices
    zs = [v.co.z for v in verts]
    z_hem = min(zs)
    z_top = max(zs)

    is_skirt = archetype.startswith("skirt_")
    is_shorts = archetype == "shorts"
    if is_skirt:
        return z_hem, z_top, crotch_z

    # 1. Rise adjustment above crotch (low_rise / mid_rise / high_rise)
    rise_key = str(rise or "mid_rise").lower().strip()
    rise_delta = 0.0
    if rise_key == "low_rise":
        rise_delta = -0.032 * scale
    elif rise_key == "high_rise":
        rise_delta = 0.042 * scale
    if abs(rise_delta) > 1e-4 and z_top > crotch_z + 0.03:
        span_top = max(1e-4, z_top - crotch_z)
        for v in verts:
            if v.co.z > crotch_z:
                t = _clamp((v.co.z - crotch_z) / span_top, 0.0, 1.0)
                v.co.z += rise_delta * (t ** 1.15)
                if rise_delta > 0.0 and t > 0.65:
                    # Gently taper high-rise waistband inward toward natural waist without clipping
                    shrink = 1.0 - 0.018 * ((t - 0.65) / 0.35)
                    v.co.x *= shrink
                    v.co.y *= shrink
        z_top = max(v.co.z for v in verts)

    # 2. Length & product_inseam_cm adjustment below crotch (skip shorts)
    if not is_shorts:
        len_key = str(length or "full_length").lower().strip()
        leg_span = max(0.20, crotch_z - z_hem)
        hem_delta = 0.0
        if len_key == "cropped":
            hem_delta = 0.11 * leg_span
        elif len_key == "ankle":
            hem_delta = 0.065 * leg_span
        elif len_key == "extra_long":
            hem_delta = -0.028 * scale

        pfit = product_fit or {}
        meas = measurements or {}
        body_inseam_cm = _fnum(meas, "inseam_cm", height * 100.0 * 0.45)
        prod_inseam_cm = _fnum(pfit, "product_inseam_cm", 0.0)
        prod_length_cm = _fnum(pfit, "product_length_cm", 0.0)
        if prod_inseam_cm > 0.0 and body_inseam_cm > 0.0:
            inseam_diff_m = _clamp((prod_inseam_cm - body_inseam_cm) / 100.0, -0.14, 0.08)
            hem_delta -= inseam_diff_m
        elif prod_length_cm > 0.0:
            hem_delta = z_top - z_hem - prod_length_cm / 100.0

        if folded_hem:
            hem_delta += 0.015 * scale

        # Clamp lowest hem cleanly above floor (z0 + 0.008 m)
        min_allowed_hem = z0 + 0.008
        if z_hem + hem_delta < min_allowed_hem:
            hem_delta = min_allowed_hem - z_hem
        if z_hem + hem_delta > crotch_z - 0.14 * height:
            hem_delta = (crotch_z - 0.14 * height) - z_hem

        if abs(hem_delta) > 1e-4:
            for v in verts:
                if v.co.z < crotch_z:
                    t = _clamp((crotch_z - v.co.z) / leg_span, 0.0, 1.0)
                    v.co.z = max(min_allowed_hem, v.co.z + hem_delta * (t ** 1.1))
            z_hem = min(v.co.z for v in verts)

        # Folded cuff radial flare along bottom 3.5 cm ring
        if folded_hem:
            cuff_h = 0.036 * scale
            for v in verts:
                if v.co.z <= z_hem + cuff_h:
                    t = 1.0 - _clamp((v.co.z - z_hem) / cuff_h, 0.0, 1.0)
                    leg_cx = -0.09 * scale if v.co.x < 0.0 else 0.09 * scale
                    dx = v.co.x - leg_cx
                    dy = v.co.y
                    r = math.hypot(dx, dy)
                    if r > 1e-4:
                        flare = 0.0032 * scale * math.sin(math.pi * _clamp(t * 1.15, 0.0, 1.0))
                        v.co.x += (dx / r) * flare
                        v.co.y += (dy / r) * flare

    # 3. Product waist/hip radial ease adjustment
    pfit = product_fit or {}
    meas = measurements or {}
    body_w = _fnum(meas, "waist_cm", 76.0)
    body_h = _fnum(meas, "hip_cm", 96.0)
    prod_w = _fnum(pfit, "product_waist_cm", 0.0)
    prod_h = _fnum(pfit, "product_hip_cm", 0.0)
    stretch_pct = _clamp(_fnum(pfit, "fabric_stretch_percentage", 2.0), 0.0, 40.0)
    w_ease_r = _clamp((prod_w - body_w) / 100.0 / (2.0 * math.pi), 0.0, 0.022) if prod_w > 0.0 else 0.0
    h_ease_r = _clamp((prod_h - body_h) / 100.0 / (2.0 * math.pi), 0.0, 0.022) if prod_h > 0.0 else 0.0
    if stretch_pct >= 5.0:
        w_ease_r = max(0.0, w_ease_r - 0.0015)
        h_ease_r = max(0.0, h_ease_r - 0.0015)
    if abs(w_ease_r) > 1e-4 or abs(h_ease_r) > 1e-4:
        obj.data.update()
        span_pelvis = max(1e-4, z_top - (crotch_z - 0.04 * height))
        for v in verts:
            if v.co.z >= crotch_z - 0.04 * height:
                t = _clamp((v.co.z - (crotch_z - 0.04 * height)) / span_pelvis, 0.0, 1.0)
                delta_r = _lerp(h_ease_r, w_ease_r, t)
                no = v.normal
                if no.length > 1e-6:
                    n2 = Vector((no.x, no.y, 0.0))
                    if n2.length > 1e-5:
                        n2.normalize()
                        v.co.x += n2.x * delta_r
                        v.co.y += n2.y * delta_r

    # 3b. Preferred look (tight / perfect_fit / relaxed) & stretch preference radial silhouette fit
    look_key = _norm_token(preferred_look)
    stretch_key = _norm_token(stretch_preference)
    look_r = -0.0030 if look_key == "tight" else (0.0055 if look_key == "relaxed" else 0.0)
    if stretch_key in ("high", "high_stretch", "stretch"):
        stretch_r = -0.0012
    elif stretch_key in ("non_stretch", "non", "rigid"):
        stretch_r = 0.0018
    else:
        stretch_r = 0.0
    pref_radial_m = look_r + stretch_r
    if abs(pref_radial_m) > 1e-4 and not is_shorts:
        obj.data.update()
        span_body = max(1e-4, z_top - z_hem)
        human_tree = None
        if pref_radial_m < 0.0 and human is not None:
            try:
                human_tree = BVHTree.FromObject(human, bpy.context.evaluated_depsgraph_get())
            except Exception:
                human_tree = None
        min_skin_clearance = 0.0028
        for v in verts:
            no = v.normal
            if no.length <= 1e-6:
                continue
            n2 = Vector((no.x, no.y, 0.0))
            if n2.length <= 1e-5:
                continue
            n2.normalize()
            t_up = _clamp((v.co.z - z_hem) / span_body, 0.0, 1.0)
            # Taper softly near waistband (0.45x) and full strength along hips/thighs/legs (1.0x)
            w_scale = 0.45 + 0.55 * (1.0 - max(0.0, (t_up - 0.72) / 0.28))
            step = pref_radial_m * w_scale
            if step < 0.0 and human_tree is not None:
                loc, h_no, _idx, _dist = human_tree.find_nearest(v.co, 0.04)
                if loc is not None and h_no is not None:
                    h_n2 = Vector((h_no.x, h_no.y, 0.0))
                    if h_n2.length > 1e-5:
                        h_n2.normalize()
                        cur_clear = (v.co - loc).dot(h_n2)
                        if cur_clear <= min_skin_clearance:
                            continue
                        step = max(step, -(cur_clear - min_skin_clearance))
            v.co.x += n2.x * step
            v.co.y += n2.y * step

    # 4. Ensure waistband clears tucked inner top cleanly (+2.5 mm)
    if top_obj is not None:
        _ensure_waistband_over_top(
            obj, top_obj, z_top, crotch_z, top_archetype=top_archetype, is_tucked_top=is_tucked_top
        )

    obj.data.update()
    return z_hem, z_top, crotch_z


_UNTUCKED_TOPS = ("tshirt_crew", "hoodie", "shirt_button_short", "shirt_button_long", "kurta_tunic", "sweater_knit")
_COLLARED_ARCHETYPES = ("shirt_button_short", "shirt_button_long", "polo_shirt", "blazer_jacket", "cardigan_open", "coat_long", "denim_leather_jacket")


def _ensure_waistband_over_top(
    bottom_obj,
    top_obj,
    rise_z: float,
    crotch_z: float,
    clearance: float = 0.006,
    top_archetype: str = "",
    is_tucked_top: bool = False,
) -> None:
    """Keep untucked hems 6 mm outside the waistband, and tuck fitted/tucked tops inside it without cutting vertices."""
    if top_obj is None or bottom_obj is None:
        return
    arch = str(top_archetype or "")
    untucked = (not is_tucked_top) and (arch in _UNTUCKED_TOPS or arch.startswith("shirt_button_"))
    if untucked:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        try:
            bot_tree = BVHTree.FromObject(bottom_obj, depsgraph)
        except Exception:
            return
        for v in top_obj.data.vertices:
            if v.co.z < rise_z - 0.09 or v.co.z > rise_z + 0.045:
                continue
            loc, _no, _idx, dist = bot_tree.find_nearest(v.co, 0.03)
            if loc is None:
                continue
            radial = Vector((v.co.x, v.co.y, 0.0))
            if radial.length < 1e-5:
                continue
            radial.normalize()
            signed = (v.co - loc).dot(radial)
            if signed < clearance:
                push = clearance - signed
                v.co.x += radial.x * push
                v.co.y += radial.y * push
        top_obj.data.update()
        return

    # Tucked top: keep lower hem loop unbroken (never delete vertices) and pull neatly inside waistband
    min_hem_z = rise_z - 0.022
    for v in top_obj.data.vertices:
        if v.co.z < min_hem_z:
            v.co.z = min_hem_z
        if v.co.z < rise_z + 0.020:
            t_in = _clamp((rise_z + 0.020 - v.co.z) / 0.042, 0.0, 1.0)
            r = math.hypot(v.co.x, v.co.y)
            if r > 0.04:
                pull = 0.005 * t_in
                v.co.x -= (v.co.x / r) * pull
                v.co.y -= (v.co.y / r) * pull
    top_obj.data.update()


def _tuck_top_at_waist(top_obj, rise_z: float) -> None:
    """Shorten/tuck torso hem cleanly to `rise_z` in tryon_catalog mode while leaving sleeves untouched."""
    verts = top_obj.data.vertices
    if not verts:
        return
    z_max = max(v.co.z for v in verts)
    tuck_top = min(z_max - 0.06, rise_z + 0.055)

    # Detect torso-to-sleeve X gap in the lower garment half so forearms/cuffs are never dragged up
    torso_x_lim = 0.21
    low_xs = sorted(abs(v.co.x) for v in verts if v.co.z < tuck_top + 0.08)
    for i in range(len(low_xs) - 1):
        if low_xs[i] >= 0.10 and (low_xs[i + 1] - low_xs[i]) > 0.025:
            torso_x_lim = 0.5 * (low_xs[i] + low_xs[i + 1])
            break

    torso_zs = [v.co.z for v in verts if abs(v.co.x) <= torso_x_lim]
    if not torso_zs:
        return
    z_min = min(torso_zs)
    target_hem = min(rise_z - 0.014, tuck_top - 0.025)
    if z_min >= target_hem:
        return
    # Strictly monotonic C0 remapping of torso [z_min, tuck_top] -> [target_hem, tuck_top]
    tuck_span = max(0.04, tuck_top - z_min)
    for v in verts:
        if abs(v.co.x) <= torso_x_lim and v.co.z < tuck_top:
            t = _clamp((v.co.z - z_min) / tuck_span, 0.0, 1.0)
            v.co.z = _lerp(target_hem, tuck_top, t)
            # Gently pull tucked hem inward 3 mm under waistband
            inward = 0.0035 * (1.0 - t)
            r = math.hypot(v.co.x, v.co.y)
            if r > 0.04:
                v.co.x -= (v.co.x / r) * inward
                v.co.y -= (v.co.y / r) * inward
    top_obj.data.update()


# ---------------------------------------------------------------------------
# Step 33: Pure-CPU Fit-Tension 3D Garment Fold Sculpting & Rim Thickness
# ---------------------------------------------------------------------------

def _shade_smooth_mesh(obj) -> None:
    """Force smooth shading across every polygon on a garment mesh."""
    if obj is None or obj.type != "MESH" or not obj.data.polygons:
        return
    try:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    except Exception:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    _ensure_object_mode()
    try:
        with bpy.context.temp_override(
            active_object=obj,
            object=obj,
            selected_objects=[obj],
            selected_editable_objects=[obj],
        ):
            bpy.ops.object.shade_smooth()
    except Exception:
        pass
    obj.data.update()


def _smooth_open_boundary_rims(obj, passes: int = 4, alpha: float = 0.45, skip_neckline: bool = False) -> None:
    """Relax open boundary rim loops (necklines, sleeve cuffs, ankle hems, waistbands) to prevent sawtooth edges."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) < 12:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _clean_boundary_ear_faces(bm)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    loops = [lp for lp in _boundary_loops_local(bm) if len(lp) >= 6]
    if skip_neckline and loops:
        zmax = max((v.co.z for v in bm.verts), default=0.0)
        kept = []
        for lp in loops:
            avg = sum((v.co for v in lp), Vector((0.0, 0.0, 0.0))) / len(lp)
            if avg.z >= zmax - 0.14 and abs(avg.x) <= 0.11:
                continue
            kept.append(lp)
        loops = kept
    if loops:
        all_b = {v for lp in loops for v in lp}
        _smooth_loop_verts(all_b, passes=passes, alpha=alpha)
        ring1 = {
            e.other_vert(v)
            for v in all_b
            for e in v.link_edges
            if e.other_vert(v) not in all_b and not e.other_vert(v).is_boundary
        }
        for _ in range(2):
            updates = {}
            for v in ring1:
                nbrs = [e.other_vert(v).co for e in v.link_edges]
                if len(nbrs) >= 3:
                    avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                    updates[v] = v.co.lerp(avg, 0.25)
            for v, nco in updates.items():
                v.co = nco
        bm.normal_update()
        bm.to_mesh(obj.data)
    bm.free()
    _shade_smooth_mesh(obj)


def _weld_close_verts(obj, dist: float = 0.0005) -> None:
    """Merge split seam vertices so an outward push cannot open a crotch hole."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) < 8:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def relax_straight_leg_drape(bottom_obj, human) -> None:
    """Even out the knee transition without changing the hem, inseam, or rise."""
    if bottom_obj is None:
        return
    ground, height, _crotch = _human_vertical_metrics(human)
    bm = bmesh.new()
    bm.from_mesh(bottom_obj.data)
    verts = [vert for vert in bm.verts if ground + 0.14 * height < vert.co.z < ground + 0.44 * height]
    for _ in range(6):
        bmesh.ops.smooth_vert(bm, verts=verts, factor=0.35, use_axis_x=True, use_axis_y=True)
    for side in (-1, 1):
        leg = [vert for vert in verts if side * vert.co.x > 0.0]
        if not leg:
            continue
        center = sum(vert.co.x for vert in leg) / len(leg)
        for vert in leg:
            # Straight denim hangs over the knee instead of tracing the joint.
            z = (vert.co.z - ground) / height
            ease = 0.012 * math.exp(-((z - 0.28) / 0.075) ** 2)
            vert.co.x += ease * math.tanh((vert.co.x - center) / 0.033)
    bm.to_mesh(bottom_obj.data)
    bm.free()
    bottom_obj.data.update()


def _ensure_pelvis_fly_clearance(
    bottom_obj,
    human,
    crotch_z: float,
    rise_z: float,
    fly_clearance_m: float = 0.0040,
    min_clearance_m: float = 0.0030,
) -> None:
    """Guarantee outward clearance over pelvis/fly, thighs, and cropped calves in matching rest space."""
    if bottom_obj is None or human is None or len(bottom_obj.data.vertices) < 16:
        return
    try:
        bm_h = bmesh.new()
        bm_h.from_mesh(human.data)
        bm_h.normal_update()
        human_tree = BVHTree.FromBMesh(bm_h)
        bm_h.free()
    except Exception:
        return

    _weld_close_verts(bottom_obj, 0.0005)
    bottom_obj.data.update()
    pelvis_lo = crotch_z - 0.065
    pelvis_hi = rise_z + 0.010
    for v in bottom_obj.data.vertices:
        co = v.co
        is_front_fly = (pelvis_lo <= co.z <= pelvis_hi) and (co.y < 0.03) and (abs(co.x) < 0.16)
        target = fly_clearance_m if is_front_fly else min_clearance_m
        loc, h_no, _idx, dist = human_tree.find_nearest(co, 0.045)
        if loc is None:
            continue
        out_no = h_no if h_no.length > 1e-6 else v.normal
        if out_no.length < 1e-6:
            continue
        out_n = out_no.normalized()
        signed = (co - loc).dot(out_n)
        if signed < target:
            push = min(0.032, target - signed)
            if push > 1e-5:
                if abs(co.x) < 0.010 and abs(co.z - crotch_z) < 0.045:
                    v.co = Vector((co.x, co.y - push, co.z))
                else:
                    v.co = loc + out_n * (signed + push)
    _weld_close_verts(bottom_obj, 0.0005)
    bottom_obj.data.update()


def _mark_rim_thickness_group(
    obj,
    slot: str,
    archetype: str,
    crotch_z: float | None = None,
    rise_z: float | None = None,
) -> str:
    """Populate `MF_RimThickness` vertex group along collars, cuffs, plackets, waistbands, pocket edges, and hems."""
    vg_name = "MF_RimThickness"
    vg = obj.vertex_groups.get(vg_name)
    if vg is not None:
        obj.vertex_groups.remove(vg)
    vg = obj.vertex_groups.new(name=vg_name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    zs = [v.co.z for v in bm.verts]
    z_min = min(zs) if zs else 0.0
    z_max = max(zs) if zs else 1.0
    z_span = max(1e-4, z_max - z_min)

    boundary_verts = {v for e in bm.edges if e.is_boundary for v in e.verts}
    ring1 = {
        e.other_vert(v)
        for v in boundary_verts
        for e in v.link_edges
        if e.other_vert(v) not in boundary_verts
    }
    ring2 = {
        e.other_vert(v)
        for v in ring1
        for e in v.link_edges
        if e.other_vert(v) not in boundary_verts and e.other_vert(v) not in ring1
    }

    # Targeted interior trims: waistband, pocket edges, front plackets
    is_skirt = archetype.startswith("skirt_")
    is_button = archetype in ("shirt_button_short", "shirt_button_long", "polo_shirt", "blazer_jacket", "cardigan_open", "coat_long")
    trim_ids: list[int] = []
    if slot == "bottom" and not is_skirt:
        wb_z = (rise_z if rise_z is not None else z_max) - 0.032
        cz = crotch_z if crotch_z is not None else (z_min + 0.65 * z_span)
        for v in bm.verts:
            if v.index in boundary_verts:
                continue
            # Waistband upper lip & front fly / back pocket rim emphasis
            if v.co.z >= wb_z:
                trim_ids.append(v.index)
            elif cz + 0.02 <= v.co.z <= wb_z - 0.01 and v.co.y > 0.03 and 0.04 <= abs(v.co.x) <= 0.14:
                trim_ids.append(v.index)
    elif is_button:
        for v in bm.verts:
            if v.co.y < -0.04 and abs(v.co.x) <= 0.022 and v.co.z >= z_min + 0.05 * z_span:
                trim_ids.append(v.index)

    full_set = {v.index for v in boundary_verts}
    half_set = {v.index for v in ring1} - full_set
    ring2_set = {v.index for v in ring2} - full_set - half_set
    trim_set = set(trim_ids) - full_set - half_set - ring2_set

    bm.free()

    if full_set:
        vg.add(list(full_set), 1.0, "REPLACE")
    if half_set:
        vg.add(list(half_set), 0.68, "REPLACE")
    if ring2_set:
        vg.add(list(ring2_set), 0.32, "REPLACE")
    if trim_set:
        vg.add(list(trim_set), 0.50, "REPLACE")
    return vg_name


def _resolve_ease_cm(archetype: str, fit_ease_cm: float | dict | None) -> float:
    if isinstance(fit_ease_cm, dict):
        vals = [
            float(fit_ease_cm[k])
            for k in ("ease_cm", "waist_ease_cm", "hip_ease_cm")
            if fit_ease_cm.get(k) is not None
        ]
        if vals:
            return sum(vals) / len(vals)
    elif fit_ease_cm is not None:
        try:
            return float(fit_ease_cm)
        except (TypeError, ValueError):
            pass
    return _ARCHETYPE_DEFAULT_EASE_CM.get(archetype, 3.8)


def _shape_neckline_collar(obj, human, archetype: str) -> None:
    """Shape tailored collar hug/V-placket on collared shirts and clear front V-dip on V-neck tees."""
    is_collared = archetype in ("shirt_button_short", "shirt_button_long", "polo_shirt")
    is_vneck = (archetype == "tshirt_vneck")
    if not (is_collared or is_vneck) or obj is None or obj.type != "MESH" or len(obj.data.vertices) < 16:
        return

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    loops = [lp for lp in _boundary_loops_local(bm) if len(lp) >= 6]
    if not loops:
        bm.free()
        return

    z_max = max(v.co.z for v in bm.verts)
    neck = None
    best_z = -1e9
    for lp in loops:
        avg = sum((v.co for v in lp), Vector((0.0, 0.0, 0.0))) / len(lp)
        if avg.z < z_max - 0.16 or abs(avg.x) > 0.10 or len(lp) > 96:
            continue
        if avg.z > best_z:
            best_z = avg.z
            neck = lp
    if neck is None:
        bm.free()
        return

    neck_z_mean = sum(v.co.z for v in neck) / len(neck)
    ncx = sum(v.co.x for v in neck) / len(neck)
    ncy = sum(v.co.y for v in neck) / len(neck)
    neck_r = 0.065
    if human is not None and human.data.vertices:
        h_neck = [
            hv.co for hv in human.data.vertices
            if (neck_z_mean + 0.005) <= hv.co.z <= (neck_z_mean + 0.045) and abs(hv.co.x) < 0.095
        ]
        if len(h_neck) >= 8:
            ncx = sum(p.x for p in h_neck) / len(h_neck)
            ncy = sum(p.y for p in h_neck) / len(h_neck)
            radii = sorted(math.hypot(p.x - ncx, p.y - ncy) for p in h_neck)
            neck_r = _clamp(radii[len(radii) // 2], 0.055, 0.082)

    deltas: dict = {}
    for v in neck:
        dx = v.co.x - ncx
        dy = v.co.y - ncy
        r = math.hypot(dx, dy)
        ux = dx / r if r > 1e-5 else 0.0
        uy = dy / r if r > 1e-5 else 0.0
        new_co = v.co.copy()
        if is_collared:
            target_r = neck_r + 0.012
            if r > target_r and (v.co.y >= ncy - 0.015 or abs(dx) > 0.045):
                blend_r = _lerp(r, target_r, 0.85)
                new_co.x = ncx + ux * blend_r
                new_co.y = ncy + uy * blend_r
            elif r < neck_r + 0.008:
                new_co.x = ncx + ux * (neck_r + 0.008)
                new_co.y = ncy + uy * (neck_r + 0.008)
            if v.co.y < ncy and abs(dx) < 0.052:
                v_t = 1.0 - abs(dx) / 0.052
                new_co.z -= 0.024 * v_t
            else:
                back_t = _clamp((v.co.y - (ncy - 0.02)) / 0.06, 0.0, 1.0)
                new_co.z += 0.010 * (0.4 + 0.6 * back_t)
        else:  # tshirt_vneck
            target_r = neck_r + 0.015
            if r > target_r and (v.co.y >= ncy - 0.010 or abs(dx) > 0.055):
                blend_r = _lerp(r, target_r, 0.75)
                new_co.x = ncx + ux * blend_r
                new_co.y = ncy + uy * blend_r
            elif r < neck_r + 0.008:
                new_co.x = ncx + ux * (neck_r + 0.008)
                new_co.y = ncy + uy * (neck_r + 0.008)
            if v.co.y < ncy and abs(dx) < 0.068:
                v_t = 1.0 - abs(dx) / 0.068
                new_co.z -= 0.036 * v_t
        deltas[v] = new_co - v.co
        v.co = new_co

    # Smoothly propagate collar/V-neck adjustments into 1-ring and 2-ring neighbors
    neck_set = set(neck)
    ring1_acc: dict = {}
    for v in neck_set:
        dv = deltas[v]
        for e in v.link_edges:
            nb = e.other_vert(v)
            if nb not in neck_set:
                ring1_acc.setdefault(nb, []).append(dv)
    ring1_deltas = {nb: sum(ds, Vector((0.0, 0.0, 0.0))) / len(ds) * 0.55 for nb, ds in ring1_acc.items()}
    for nb, dv in ring1_deltas.items():
        nb.co += dv

    ring1_set = set(ring1_deltas) | neck_set
    ring2_acc: dict = {}
    for v, dv in ring1_deltas.items():
        for e in v.link_edges:
            nb = e.other_vert(v)
            if nb not in ring1_set:
                ring2_acc.setdefault(nb, []).append(dv)
    for nb, ds in ring2_acc.items():
        nb.co += (sum(ds, Vector((0.0, 0.0, 0.0))) / len(ds)) * 0.45

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def apply_fit_tension_folds_and_thickness(
    obj,
    slot: str = "bottom",
    archetype: str = "jeans_straight",
    fit_ease_cm: float | dict | None = None,
    *,
    human=None,
    crotch_z: float | None = None,
    rise_z: float | None = None,
    thickness_mm: float = 2.0,
    corrective_iterations: int = 4,
    apply_modifiers: bool = False,
) -> dict[str, Any]:
    """Apply pure-CPU (< 0.8s) deterministic fit-tension 3D folds, CorrectiveSmooth, and targeted 1.5-2.5 mm Solidify."""
    t0 = time.perf_counter()
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) < 16:
        return {"applied": False, "reason": "invalid_mesh"}

    mesh = obj.data
    mesh.update()
    n_verts = len(mesh.vertices)
    ease = _resolve_ease_cm(archetype, fit_ease_cm)
    is_skirt = archetype.startswith("skirt_")

    coords = np.empty(n_verts * 3, dtype=np.float32)
    normals = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    mesh.vertices.foreach_get("normal", normals)
    co = coords.reshape(n_verts, 3)
    no = normals.reshape(n_verts, 3)

    x = co[:, 0]
    y = co[:, 1]
    z = co[:, 2]
    z_min = float(z.min())
    z_max = float(z.max())
    z_span = max(1e-4, z_max - z_min)
    zn = (z - z_min) / z_span

    if crotch_z is None and human is not None:
        _, _, crotch_z = _human_vertical_metrics(human)
    if crotch_z is None:
        crotch_z = z_min + (0.68 * z_span if slot == "bottom" else 0.10 * z_span)
    if rise_z is None:
        rise_z = z_max

    disp = np.zeros(n_verts, dtype=np.float32)

    # 1. Bust bridge smooth spline on upper garments / dresses (prevents cleavage vacuum-wrap)
    if slot in ("top", "outerwear", "fullbody"):
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        chest_z_lo = z_min + (0.56 * z_span if slot == "fullbody" else 0.15 * z_span)
        chest_z_hi = z_max - 0.04
        torso_x_max = float(np.percentile(np.abs(x[zn > 0.5]), 75)) if n_verts > 20 else 0.22
        bridge_blend = 0.45 if archetype == "dress_bodycon" else 0.86
        bridge_chest_drape(bm, chest_z_lo, chest_z_hi, min(0.24, torso_x_max), blend=bridge_blend)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        mesh.vertices.foreach_get("co", coords)
        mesh.vertices.foreach_get("normal", normals)
        co = coords.reshape(n_verts, 3)
        no = normals.reshape(n_verts, 3)
        x, y, z = co[:, 0], co[:, 1], co[:, 2]

    # 2. Deterministic ease-driven 3D anatomical fold displacement along vertex normals
    if slot == "bottom" and not is_skirt:
        leg_span = max(0.15, float(crotch_z) - z_min)
        knee_z = z_min + 0.44 * leg_span
        is_front = y < -0.01
        is_back = y > 0.01

        if ease <= 3.0:
            # Tight ease: subtle horizontal thigh/hip tension whiskers + back-of-knee creases
            tightness = _clamp((3.2 - ease) / 3.0, 0.35, 1.0)
            groin_env = np.exp(-(((z - (crotch_z + 0.02)) / 0.055) ** 2))
            whisker_wave = np.sin(z * 115.0 + 3.0 * np.abs(x))
            whisker = groin_env * is_front.astype(np.float32) * (0.5 + 0.5 * whisker_wave)
            knee_env = np.exp(-(((z - knee_z) / 0.045) ** 2))
            knee_crease = knee_env * is_back.astype(np.float32) * (0.5 + 0.5 * np.sin(z * 135.0))
            disp += (0.0022 * tightness) * whisker + (0.0020 * tightness) * knee_crease
        else:
            # Relaxed / wide ease: vertical gravity drape columns + soft ankle stacking break
            looseness = _clamp((ease - 3.0) / 5.0, 0.25, 1.0)
            leg_cx = np.where(x < 0.0, -0.095, 0.095)
            theta_leg = np.arctan2(y, x - leg_cx)
            below_hip = np.clip((crotch_z + 0.03 - z) / max(0.15, leg_span), 0.0, 1.0)
            drape_cols = np.sin(5.0 * theta_leg + 1.5 * z) * (below_hip ** 0.7)
            ankle_env = np.exp(-(((z - (z_min + 0.065)) / 0.045) ** 2))
            ankle_stack = ankle_env * (0.5 + 0.5 * np.sin(z * 125.0 + 0.8 * theta_leg))
            disp += (0.0036 * looseness) * np.maximum(-0.15, drape_cols) + (0.0028 * looseness) * ankle_stack

    elif is_skirt or (slot == "fullbody" and archetype != "dress_bodycon"):
        # Vertical gravity drape / pleat columns tapering smoothly from waist to hem
        waist_z = z_max - 0.04 if is_skirt else (z_min + 0.62 * z_span)
        skirt_t = np.clip((waist_z - z) / max(0.10, waist_z - z_min), 0.0, 1.0)
        theta = np.arctan2(y, x)
        n_folds = 14.0 if is_skirt else 9.0
        amp = 0.0065 if is_skirt else 0.0052
        pleat = np.cos(n_folds * theta) * (skirt_t ** 1.25)
        disp += amp * np.maximum(-0.12, pleat)

    else:
        # Tops / outerwear / bodycon: waist drape columns for loose fits or rib tension for fitted
        theta = np.arctan2(y, x)
        if ease >= 4.5:
            looseness = _clamp((ease - 4.0) / 4.5, 0.25, 1.0)
            waist_env = np.exp(-(((zn - 0.24) / 0.20) ** 2))
            drape = waist_env * np.sin(8.0 * theta + 4.0 * zn)
            disp += (0.0035 * looseness) * np.maximum(-0.15, drape)
        else:
            waist_env = np.exp(-(((zn - 0.38) / 0.16) ** 2))
            tension = waist_env * (0.5 + 0.5 * np.sin(z * 105.0))
            disp += 0.0014 * tension
        # Subtle elbow crease ripples on sleeves
        sleeve_mask = (np.abs(x) > 0.18) & (zn > 0.25) & (zn < 0.85)
        disp[sleeve_mask] += 0.0016 * np.sin(np.abs(x[sleeve_mask]) * 90.0)

    # Apply vertex normal displacement safely (clamp inward travel <= 0.4 mm, zero on open boundary rims)
    disp = np.clip(disp, -0.0004, 0.0090)
    bm_rim = bmesh.new()
    bm_rim.from_mesh(mesh)
    bm_rim.edges.ensure_lookup_table()
    b_verts = {v for e in bm_rim.edges if e.is_boundary for v in e.verts}
    r1_verts = {e.other_vert(v) for v in b_verts for e in v.link_edges if e.other_vert(v) not in b_verts}
    for v in b_verts:
        disp[v.index] = 0.0
    for v in r1_verts:
        disp[v.index] *= 0.25
    bm_rim.free()
    n_len = np.linalg.norm(no, axis=1, keepdims=True)
    safe_no = np.where(n_len > 1e-6, no / np.maximum(n_len, 1e-6), np.array([[0.0, -1.0, 0.0]], dtype=np.float32))
    co += safe_no * disp[:, None]
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.update()

    # Guarantee +3.5-4.0 mm outward pelvis/fly clearance on pants/jeans/shorts/joggers (zero skin poke-through)
    if slot == "bottom" and not is_skirt and human is not None:
        _ensure_pelvis_fly_clearance(obj, human, float(crotch_z), float(rise_z), fly_clearance_m=0.0040, min_clearance_m=0.0025)

    # Regularize open boundary rims while preserving folded tailored collars and V-neck openings
    is_collared = archetype in _COLLARED_ARCHETYPES
    is_vneck = (archetype == "tshirt_vneck")
    preserve_neck = is_collared or is_vneck
    if slot in ("top", "outerwear", "fullbody"):
        _shape_neckline_collar(obj, human, archetype)

    _smooth_open_boundary_rims(
        obj,
        passes=3 if preserve_neck else 5,
        alpha=0.35 if preserve_neck else 0.45,
        skip_neckline=preserve_neck,
    )
    neckline_slot = slot in ("top", "outerwear", "fullbody")
    if neckline_slot and not preserve_neck:
        _smooth_neckline_loop(obj)
    elif neckline_slot and is_vneck:
        _polish_vneck_loop(obj)

    # 3. Targeted Solidify vertex group + CorrectiveSmooth & Solidify modifiers
    rim_vg = _mark_rim_thickness_group(obj, slot=slot, archetype=archetype, crotch_z=crotch_z, rise_z=rise_z)

    for old_name in ("MF_CorrectiveSmooth", "MF_RimSolidify"):
        old_mod = obj.modifiers.get(old_name)
        if old_mod is not None:
            obj.modifiers.remove(old_mod)

    cs_mod = obj.modifiers.new(name="MF_CorrectiveSmooth", type="CORRECTIVE_SMOOTH")
    cs_mod.factor = 0.25 if preserve_neck else 0.45
    cs_mod.iterations = 1 if preserve_neck else int(max(1, corrective_iterations))
    try:
        cs_mod.smooth_type = "SIMPLE"
        cs_mod.rest_source = "ORCO"
    except Exception:
        pass

    thick_m = _clamp((thickness_mm if thickness_mm != 2.0 else 1.6) / 1000.0, 0.0015, 0.0025)
    sol_mod = obj.modifiers.new(name="MF_RimSolidify", type="SOLIDIFY")
    sol_mod.thickness = thick_m
    sol_mod.offset = 0.25
    try:
        sol_mod.use_even_offset = False
        if hasattr(sol_mod, "thickness_clamp"):
            sol_mod.thickness_clamp = 0.8
    except Exception:
        pass
    sol_mod.use_rim = True
    sol_mod.use_rim_only = True
    sol_mod.vertex_group = rim_vg
    if hasattr(sol_mod, "thickness_vertex_group"):
        sol_mod.thickness_vertex_group = 0.0

    has_armature = any(m.type == "ARMATURE" for m in obj.modifiers)
    if apply_modifiers and not has_armature:
        bake_garment_modifiers([obj])

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "applied": True,
        "ease_cm": round(ease, 2),
        "thickness_mm": round(thick_m * 1000.0, 2),
        "has_armature": has_armature,
        "elapsed_sec": elapsed,
    }


def bake_garment_modifiers(garments: list) -> None:
    """Apply MF_CorrectiveSmooth and MF_RimSolidify modifiers cleanly (call after Armature pose bake)."""
    _ensure_object_mode()
    for obj in garments:
        if obj is None or obj.type != "MESH":
            continue
        pre_bbox = None
        if obj.data.vertices:
            pre_co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", pre_co)
            pre_co = pre_co.reshape(-1, 3)
            pre_bbox = (pre_co.min(axis=0) - 0.04, pre_co.max(axis=0) + 0.04)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for mod_name in ("MF_CorrectiveSmooth", "MF_RimSolidify"):
            mod = obj.modifiers.get(mod_name)
            if mod is None:
                continue
            try:
                with bpy.context.temp_override(
                    active_object=obj,
                    object=obj,
                    selected_objects=[obj],
                    selected_editable_objects=[obj],
                ):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception:
                pass
        if pre_bbox is not None and obj.data.vertices:
            post_co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", post_co)
            post_co = post_co.reshape(-1, 3)
            lo, hi = pre_bbox
            if np.any(post_co < lo) or np.any(post_co > hi):
                clamped = np.clip(post_co, lo, hi)
                obj.data.vertices.foreach_set("co", clamped.ravel())
                obj.data.update()
        obj.select_set(False)


# ---------------------------------------------------------------------------
# Step 35: Cached Fabric Micro-Weave PBR Material Synthesis
# ---------------------------------------------------------------------------

def _load_fabric_cache_tiles(
    assets_dir: Path | None,
    fabric_preset: str,
    size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Load pre-cached 512x512 normal & roughness tiles from assets/cache/fabrics/ and tile to `size`."""
    preset = str(fabric_preset or "denim_twill").lower().strip()
    cache_key = (str(assets_dir or ""), f"{preset}_{size}")
    if cache_key in _FABRIC_TILE_CACHE:
        return _FABRIC_TILE_CACHE[cache_key]

    norm_tile = None
    rough_tile = None
    if assets_dir is not None:
        fab_dir = Path(assets_dir) / "cache" / "fabrics"
        n_path = fab_dir / f"{preset}_normal_512.jpg"
        r_path = fab_dir / f"{preset}_roughness_512.jpg"
        if n_path.is_file():
            img = bpy.data.images.load(str(n_path))
            w, h = int(img.size[0]), int(img.size[1])
            ch = int(img.channels)
            norm_tile = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, ch)[:, :, :3].copy()
            bpy.data.images.remove(img)
        if r_path.is_file():
            img = bpy.data.images.load(str(r_path))
            w, h = int(img.size[0]), int(img.size[1])
            ch = int(img.channels)
            rough_tile = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, ch)[:, :, 0].copy()
            bpy.data.images.remove(img)

    if norm_tile is None:
        th = 512
        yy, xx = np.mgrid[0:th, 0:th].astype(np.float32)
        h_t = 0.04 * np.sin((2.0 * math.pi / 8.0) * (xx + yy)) + 0.02 * np.sin((2.0 * math.pi / 4.0) * xx)
        dx = np.roll(h_t, -1, axis=1) - np.roll(h_t, 1, axis=1)
        dy = np.roll(h_t, -1, axis=0) - np.roll(h_t, 1, axis=0)
        nx, ny, nz = -dx * 1.8, -dy * 1.8, np.ones_like(h_t)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        norm_tile = np.stack([0.5 + 0.5 * nx * inv, 0.5 + 0.5 * ny * inv, 0.5 + 0.5 * nz * inv], axis=-1)

    if rough_tile is None:
        base_r = _FABRIC_DEFAULT_ROUGHNESS.get(preset, 0.78)
        rough_tile = np.full((norm_tile.shape[0], norm_tile.shape[1]), base_r, dtype=np.float32)

    rep_y = max(1, (size + norm_tile.shape[0] - 1) // norm_tile.shape[0])
    rep_x = max(1, (size + norm_tile.shape[1] - 1) // norm_tile.shape[1])
    norm_full = np.tile(norm_tile, (rep_y, rep_x, 1))[:size, :size, :3].copy()
    rough_full = np.tile(rough_tile, (rep_y, rep_x))[:size, :size].copy()

    _FABRIC_TILE_CACHE[cache_key] = (norm_full, rough_full)
    return norm_full, rough_full


def _load_rgb_array(tex_path: str | Path | None, target_w: int, target_h: int) -> np.ndarray | None:
    if not tex_path:
        return None
    p = Path(str(tex_path))
    if not p.is_file():
        return None
    try:
        img = bpy.data.images.load(str(p))
        img.scale(target_w, target_h)
        ch = int(img.channels)
        px = np.array(img.pixels[:], dtype=np.float32).reshape(target_h, target_w, ch)[:, :, :3].copy()
        bpy.data.images.remove(img)
        return np.clip(px, 0.0, 1.0)
    except Exception:
        return None


def _box_blur_rgb(img: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return img
    k = 2 * radius + 1
    inv_k = 1.0 / float(k)
    pad_y = np.pad(img, ((radius + 1, radius), (0, 0), (0, 0)), mode="edge")
    cs_y = np.cumsum(pad_y, axis=0)
    by = (cs_y[k:] - cs_y[:-k]) * inv_k
    pad_x = np.pad(by, ((0, 0), (radius + 1, radius), (0, 0)), mode="edge")
    cs_x = np.cumsum(pad_x, axis=1)
    return (cs_x[:, k:] - cs_x[:, :-k]) * inv_k


def _delight_fabric_crop(rgb: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Flatten broad shadow/highlight bands while preserving crisp logos, stripes, and prints."""
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    med_lum = float(np.median(lum))
    low_freq = _box_blur_rgb(lum[:, :, None], max(12, min(rgb.shape[0], rgb.shape[1]) // 10))[:, :, 0]
    ratio = np.clip((med_lum + 0.04) / np.maximum(low_freq + 0.04, 0.08), 0.72, 1.38)
    ratio = 1.0 + strength * (ratio - 1.0)
    return np.clip(rgb * ratio[:, :, None], 0.0, 1.0)


def _graphic_suppressed_back(front_rgb: np.ndarray, is_pants: bool) -> np.ndarray:
    h, w, _ = front_rgb.shape
    mask = np.ones((h, w), dtype=bool)
    if is_pants:
        mask[int(h * 0.70) :, int(w * 0.35) : int(w * 0.65)] = False
    else:
        mask[int(h * 0.40) : int(h * 0.85), int(w * 0.24) : int(w * 0.76)] = False
    samples = front_rgb[mask]
    if samples.shape[0] < 64:
        samples = front_rgb.reshape(-1, 3)
    base_col = np.median(samples, axis=0)

    edge_strip = np.concatenate([front_rgb[:, : max(16, w // 6), :], front_rgb[:, -max(16, w // 6) :, :]], axis=1)
    row_col = np.median(edge_strip, axis=1)
    k_v = 31
    pad_v = np.pad(row_col, ((k_v // 2, k_v // 2), (0, 0)), mode="edge")
    smooth_row = sum(pad_v[i : i + h] for i in range(k_v)) / float(k_v)
    blend_col = 0.55 * smooth_row + 0.45 * base_col[None, :]

    edge_luma = edge_strip.mean(axis=2)
    pad = np.pad(edge_luma, 2, mode="reflect")
    smooth = sum(pad[dy : dy + h, dx : dx + edge_luma.shape[1]] for dy in range(5) for dx in range(5)) / 25.0
    grain = np.clip(edge_luma - smooth, -0.04, 0.04)
    repeats = (w + grain.shape[1] - 1) // grain.shape[1]
    tiled_grain = np.tile(grain, (1, repeats))[:, :w]

    clean_fill = np.empty_like(front_rgb)
    for c in range(3):
        clean_fill[:, :, c] = np.clip(blend_col[:, c : c + 1] + tiled_grain, 0.0, 1.0)

    mirrored = front_rgb[:, ::-1, :]
    col_diff = np.linalg.norm(mirrored - smooth_row[:, None, :], axis=2)
    outlier = col_diff > 0.14
    c0, c1 = int(w * 0.45), int(w * 0.55)
    if is_pants:
        r0 = int(h * 0.72)
        sw_w = c1 - c0
        src_strip = mirrored[r0:, max(0, c0 - sw_w) : c0]
        if src_strip.shape[1] == sw_w:
            clean_fill[r0:, c0:c1] = src_strip[:, ::-1, :]
        fly_box = np.zeros((h, w), dtype=bool)
        fly_box[r0:, c0:c1] = True
        outlier |= fly_box
    else:
        r0, r1 = int(h * 0.16), int(h * 0.90)
        placket_box = np.zeros((h, w), dtype=bool)
        placket_box[r0:r1, c0:c1] = True
        outlier |= placket_box

    if np.any(outlier):
        om = outlier.astype(np.float32)
        om_p = np.pad(om, 4, mode="edge")
        om_blur = sum(om_p[dy : dy + h, dx : dx + w] for dy in range(0, 9, 2) for dx in range(0, 9, 2)) / 25.0
        w_clean = np.clip(om_blur * 2.5, 0.0, 1.0)
        return np.clip(mirrored * (1.0 - w_clean[:, :, None]) + clean_fill * w_clean[:, :, None], 0.0, 1.0)
    return mirrored


def _seamless_back_panel(front_rgb: np.ndarray, side_rgb: np.ndarray | None, is_pants: bool) -> tuple[np.ndarray, np.ndarray]:
    if side_rgb is not None:
        supp_s = _graphic_suppressed_back(side_rgb, is_pants=is_pants)
        supp_f = _graphic_suppressed_back(front_rgb, is_pants=is_pants)
        back = np.clip(0.55 * supp_s + 0.45 * supp_f, 0.0, 1.0)
    else:
        back = _graphic_suppressed_back(front_rgb, is_pants=is_pants)

    h, w, _ = back.shape
    i0, i1 = max(4, w // 14), max(12, w // 4)
    f_right_col = np.median(front_rgb[:, -i1:-i0, :], axis=1)
    f_left_col = np.median(front_rgb[:, i0:i1, :], axis=1)
    kv = max(31, (h // 16) | 1)
    pad_v = kv // 2
    fr_pad = np.pad(f_right_col, ((pad_v + 1, pad_v), (0, 0)), mode="edge")
    fl_pad = np.pad(f_left_col, ((pad_v + 1, pad_v), (0, 0)), mode="edge")
    cs_r = np.cumsum(fr_pad, axis=0)
    cs_l = np.cumsum(fl_pad, axis=0)
    fr_sm = (cs_r[kv : kv + h] - cs_r[:h]) / float(kv)
    fl_sm = (cs_l[kv : kv + h] - cs_l[:h]) / float(kv)

    back_row = np.median(back, axis=1, keepdims=True)
    grain_b = np.clip(back - back_row, -0.05, 0.05)
    u_ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
    wb_l = np.clip(1.0 - u_ramp / 0.30, 0.0, 1.0) ** 1.4
    wb_r = np.clip((u_ramp - 0.70) / 0.30, 0.0, 1.0) ** 1.4
    back_out = (
        back * (1.0 - wb_l[None, :, None] - wb_r[None, :, None])
        + (fr_sm[:, None, :] + grain_b) * wb_l[None, :, None]
        + (fl_sm[:, None, :] + grain_b) * wb_r[None, :, None]
    )

    wf_l = 0.85 * (np.clip(1.0 - u_ramp / 0.15, 0.0, 1.0) ** 1.3)
    wf_r = 0.85 * (np.clip((u_ramp - 0.85) / 0.15, 0.0, 1.0) ** 1.3)
    grain_f = np.clip(front_rgb - back_row, -0.04, 0.04)
    front_out = (
        front_rgb * (1.0 - wf_l[None, :, None] - wf_r[None, :, None])
        + (fl_sm[:, None, :] + grain_f) * wf_l[None, :, None]
        + (fr_sm[:, None, :] + grain_f) * wf_r[None, :, None]
    )
    return np.clip(front_out, 0.0, 1.0), np.clip(back_out, 0.0, 1.0)


def _bilinear_noise(size: int, grid_n: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.uniform(0.0, 1.0, (grid_n + 1, grid_n + 1)).astype(np.float32)
    grid[:, -1] = grid[:, 0]
    gy = np.linspace(0.0, float(grid_n) - 1e-4, size, dtype=np.float32)
    gx = np.linspace(0.0, float(grid_n) - 1e-4, size, dtype=np.float32)
    iy = np.floor(gy).astype(np.int32)
    ix = np.floor(gx).astype(np.int32)
    fy = (gy - iy)[:, None]
    fx = (gx - ix)[None, :]
    c00 = grid[iy[:, None], ix[None, :]]
    c10 = grid[iy[:, None] + 1, ix[None, :]]
    c01 = grid[iy[:, None], ix[None, :] + 1]
    c11 = grid[iy[:, None] + 1, ix[None, :] + 1]
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fx) + (c01 * (1.0 - fy) + c11 * fy) * fx


def _apply_denim_wash_shade(
    shade: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    size: int,
    preferred_look: str,
    wash_type: str,
) -> np.ndarray:
    """Apply authentic wash / thigh fade / whiskering / distressing across front denim half."""
    half = size // 2
    raw_looks = ",".join(filter(None, [str(preferred_look or ""), str(wash_type or "")]))
    look_tokens = {_norm_token(t) for t in raw_looks.split(",") if _norm_token(t)}

    if look_tokens & {"dark_wash", "raw_denim"}:
        shade = shade * 0.84
    if look_tokens & {"light_wash", "bleach_wash", "snow_wash", "acid_wash"}:
        shade = np.clip(shade * 1.12 + 0.04, 0.0, 1.18)

    fx = xx[:, :half] / float(half)
    fy = yy[:, :half] / float(size)
    left_thigh = np.exp(-(((fx - 0.28) / 0.14) ** 2 + ((fy - 0.54) / 0.18) ** 2))
    right_thigh = np.exp(-(((fx - 0.72) / 0.14) ** 2 + ((fy - 0.54) / 0.18) ** 2))
    whiskers = (
        np.exp(-(((fy - 0.74) / 0.05) ** 2))
        * (0.5 + 0.5 * np.sin(fy * 120.0))
        * np.exp(-(((fx - 0.50) / 0.36) ** 2))
    )
    fade = np.zeros_like(left_thigh)
    if look_tokens & {"stone_wash", "enzyme_wash"}:
        fade += 0.16 * (left_thigh + right_thigh)
    if look_tokens & {"vintage", "vintage_wash", "distressed", "sandblasting", "bleach_wash"}:
        strength = 0.30 if (look_tokens & {"sandblasting", "distressed", "bleach_wash"}) else 0.24
        fade += strength * (left_thigh + right_thigh)
    if look_tokens & {"vintage", "vintage_wash", "distressed", "whiskering"}:
        w_strength = 0.20 if "whiskering" in look_tokens else 0.12
        fade += w_strength * whiskers
    if "distressed" in look_tokens:
        fade += 0.10 * (left_thigh + right_thigh)
        abra = np.exp(-(((fy - 0.58) / 0.008) ** 2)) * np.exp(-(((fx - 0.28) / 0.09) ** 2))
        abra += np.exp(-(((fy - 0.49) / 0.008) ** 2)) * np.exp(-(((fx - 0.72) / 0.09) ** 2))
        fade += 0.22 * abra
    if float(fade.max()) > 0.0:
        shade[:, :half] = np.clip(shade[:, :half] + fade, 0.74, 1.32)
    return shade


def _apply_denim_wash_rgb(
    rgb: tuple[float, float, float],
    shade: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    size: int,
    preferred_look: str,
    wash_type: str,
) -> np.ndarray:
    """Synthesize high-contrast RGB denim wash textures (acid_wash, snow_wash, bleach_wash, etc.)."""
    half = size // 2
    raw_looks = ",".join(filter(None, [str(preferred_look or ""), str(wash_type or "")]))
    look_tokens = {_norm_token(t) for t in raw_looks.split(",") if _norm_token(t)}

    base_shade = _apply_denim_wash_shade(shade.copy(), xx, yy, size, preferred_look, wash_type)
    out = np.empty((size, size, 3), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.clip(rgb[c] * base_shade, 0.0, 1.0)

    if look_tokens & {"raw_denim", "dark_wash"}:
        return np.clip(out * 0.80, 0.0, 1.0)

    rng = np.random.default_rng(101)
    if "acid_wash" in look_tokens:
        n1 = _bilinear_noise(size, 10, rng)
        n2 = _bilinear_noise(size, 22, rng)
        n3 = _bilinear_noise(size, 48, rng)
        speckle = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
        m = 0.50 * n1 + 0.32 * n2 + 0.18 * n3
        bleach_mask = np.clip((m - 0.38) / 0.34, 0.0, 1.0) ** 1.35
        # Darken indigo crevices and lift marbled ridges toward bleached pale denim
        valley_scale = (0.72 + 0.28 * (1.0 - bleach_mask))[:, :, None]
        out = out * valley_scale
        pale = np.array([0.84, 0.88, 0.93], dtype=np.float32)[None, None, :]
        mix = np.clip(0.68 * bleach_mask + 0.08 * (speckle > 0.82).astype(np.float32), 0.0, 0.78)[:, :, None]
        out = out * (1.0 - mix) + pale * mix
    elif "snow_wash" in look_tokens:
        n2 = _bilinear_noise(size, 24, rng)
        n3 = _bilinear_noise(size, 64, rng)
        speckle = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
        m = 0.45 * n2 + 0.55 * n3
        snow_mask = np.clip((m - 0.42) / 0.32, 0.0, 1.0) ** 1.25
        frost = np.array([0.89, 0.92, 0.95], dtype=np.float32)[None, None, :]
        mix = np.clip(0.62 * snow_mask + 0.14 * (speckle > 0.85).astype(np.float32), 0.0, 0.76)[:, :, None]
        out = out * (1.0 - mix) + frost * mix
    elif "bleach_wash" in look_tokens:
        n1 = _bilinear_noise(size, 8, rng)
        n2 = _bilinear_noise(size, 18, rng)
        clouds = np.clip((0.60 * n1 + 0.40 * n2 - 0.30) / 0.50, 0.0, 1.0)
        fx = xx[:, :half] / float(half)
        fy = yy[:, :half] / float(size)
        front_hi = np.exp(-(((fx - 0.28) / 0.18) ** 2 + ((fy - 0.50) / 0.25) ** 2))
        front_hi += np.exp(-(((fx - 0.72) / 0.18) ** 2 + ((fy - 0.50) / 0.25) ** 2))
        clouds[:, :half] = np.clip(clouds[:, :half] + 0.32 * front_hi, 0.0, 1.0)
        pale = np.array([0.84, 0.89, 0.95], dtype=np.float32)[None, None, :]
        mix = (0.48 * clouds)[:, :, None]
        out = out * (1.0 - mix) + pale * mix
    elif look_tokens & {"stone_wash", "enzyme_wash"}:
        n2 = _bilinear_noise(size, 28, rng)
        n3 = _bilinear_noise(size, 64, rng)
        grain = 0.5 * n2 + 0.5 * n3
        out = np.clip(out * (0.94 + 0.14 * grain[:, :, None]), 0.0, 1.0)
    elif look_tokens & {"sandblasting", "vintage_wash", "vintage", "distressed", "whiskering"}:
        fx = xx[:, :half] / float(half)
        fy = yy[:, :half] / float(size)
        left_thigh = np.exp(-(((fx - 0.28) / 0.14) ** 2 + ((fy - 0.52) / 0.20) ** 2))
        right_thigh = np.exp(-(((fx - 0.72) / 0.14) ** 2 + ((fy - 0.52) / 0.20) ** 2))
        whiskers = (
            np.exp(-(((fy - 0.74) / 0.05) ** 2))
            * (0.5 + 0.5 * np.sin(fy * 120.0))
            * np.exp(-(((fx - 0.50) / 0.36) ** 2))
        )
        hi = np.zeros_like(left_thigh)
        if look_tokens & {"sandblasting", "vintage_wash", "vintage", "distressed"}:
            hi += 0.34 * (left_thigh + right_thigh)
        if look_tokens & {"whiskering", "vintage_wash", "vintage", "distressed"}:
            hi += (0.28 if "whiskering" in look_tokens else 0.16) * whiskers
        pale = np.array([0.78, 0.84, 0.91], dtype=np.float32)[None, None, :]
        mix = np.clip(hi, 0.0, 0.55)[:, :, None]
        out[:, :half, :] = out[:, :half, :] * (1.0 - mix) + pale * mix

    return np.clip(out, 0.0, 1.0)


def build_archetype_pbr_material(
    name: str,
    archetype: str = "jeans_straight",
    slot: str = "bottom",
    hex_color: str = "#315b81",
    fabric_preset: str | None = None,
    *,
    assets_dir: str | Path | None = None,
    tex_path: str | Path | None = None,
    side_tex_path: str | Path | None = None,
    garment_source: str = "procedural",
    pattern: str = "solid",
    preferred_look: str = "perfect_fit",
    wear_style: str = "casual",
    wash_type: str = "",
    stretch_preference: str = "",
    folded_hem: bool = False,
    roughness: float | None = None,
    specular: float = 0.14,
    is_zip_front: bool = False,
):
    """Build a 1024x1024 glTF 2.0 PBR fabric material using cached 512x512 micro-weave tiles + hardware accents."""
    preset = str(fabric_preset or ("denim_twill" if slot == "bottom" else "cotton_jersey")).lower().strip()
    is_skirt_check = archetype.startswith("skirt_")
    is_denim_check = (slot == "bottom" and not is_skirt_check) and (
        preset == "denim_twill" or archetype.startswith("jeans_") or archetype == "denim_leather_jacket"
    )
    if roughness is not None:
        base_rough = float(roughness)
    else:
        base_rough = float(_FABRIC_DEFAULT_ROUGHNESS.get(preset, 0.80))
        if is_denim_check:
            sp_key = _norm_token(stretch_preference)
            if sp_key in ("high", "high_stretch", "stretch"):
                base_rough = 0.76
            elif sp_key in ("non_stretch", "non", "rigid"):
                base_rough = 0.87

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    try:
        mat.use_backface_culling = False
    except Exception:
        pass
    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    rgb = _hex_to_rgb(hex_color)
    bsdf.inputs["Base Color"].default_value = (*(_srgb_to_linear(c) for c in rgb), 1.0)
    bsdf.inputs["Roughness"].default_value = base_rough
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    spec_sock = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    if spec_sock is not None:
        spec_sock.default_value = float(specular)
    mat.diffuse_color = (*rgb, 1.0)

    resolved_assets = Path(assets_dir) if assets_dir is not None else Path(__file__).resolve().parent.parent / "assets"
    size = 1024
    half = size // 2
    s = 1.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    tile_norm, tile_rough = _load_fabric_cache_tiles(resolved_assets, preset, size=size)
    # Extract woven height-relief luminance from cached roughness tile for clean weave shading
    weave_relief = (tile_rough - float(tile_rough.mean())) * 1.4

    atlas = np.empty((size, size, 4), dtype=np.float32)
    atlas[:, :, 3] = 1.0
    h_map = np.zeros((size, size), dtype=np.float32)
    seam_accum = np.zeros((size, size), dtype=np.float32)

    is_skirt = archetype.startswith("skirt_")
    is_pants_like = (slot == "bottom" and not is_skirt)
    is_denim = is_pants_like and (preset == "denim_twill" or archetype.startswith("jeans_") or archetype == "denim_leather_jacket")
    is_button_front = (not is_zip_front) and archetype in ("shirt_button_short", "shirt_button_long", "polo_shirt", "blazer_jacket", "cardigan_open", "coat_long")
    has_metal_hw = archetype.startswith("jeans_")

    front_rgb = _load_rgb_array(tex_path, half, size)
    source_key = str(garment_source or "procedural").lower().strip()
    pat_key = str(pattern or "solid").lower().strip()

    # Scrub extreme outlier background pixels on outer 10% edge bands of top/outerwear crops
    if front_rgb is not None and not is_pants_like and front_rgb.shape[1] >= 32:
        h_f, w_f, _ = front_rgb.shape
        center_med = np.median(front_rgb[:, int(w_f * 0.22) : int(w_f * 0.78), :].reshape(-1, 3), axis=0)
        edge_w = max(8, int(w_f * 0.10))
        front_rgb = front_rgb.copy()
        for sl in (slice(0, edge_w), slice(w_f - edge_w, w_f)):
            col_dist = np.linalg.norm(front_rgb[:, sl, :] - center_med[None, None, :], axis=2)
            bad = col_dist > 0.36
            if np.any(bad):
                row_fill = np.median(front_rgb[:, int(w_f * 0.22) : int(w_f * 0.78), :], axis=1, keepdims=True)
                front_rgb[:, sl, :][bad] = np.broadcast_to(row_fill, (h_f, edge_w, 3))[bad]

    # A crop taken from a person photo is useful for sampling colour, but it
    # is not a flat garment texture: it contains lighting gradients, body
    # gaps, skin and background pixels.  Projecting it onto a UV shell causes
    # the cloudy/marbled result seen on trousers and shirts.  Only an explicit
    # isolated product/garment upload is safe to project as a texture.
    use_photo_panels = bool(front_rgb is not None and source_key == "garment_photo")

    if use_photo_panels and front_rgb is not None:
        delit_front = _delight_fabric_crop(front_rgb, strength=0.45 if is_pants_like else 0.42)
        if archetype == "sweater_knit" and pat_key == "solid":
            # A flat-lay includes folds and shadows tied to its original pose.
            # Keep the knit detail and soften the larger baked-in lighting.
            cloth_color = np.median(delit_front, axis=(0, 1), keepdims=True)
            delit_front = 0.58 * delit_front + 0.42 * cloth_color
        side_rgb = _load_rgb_array(side_tex_path, half, size)
        if side_rgb is not None:
            side_rgb = _delight_fabric_crop(side_rgb, strength=0.45)
        if is_skirt:
            # Cylindrical wrap for skirts: blend left/right edges smoothly
            u_w = np.linspace(0.0, 1.0, half, dtype=np.float32)
            edge_w = np.clip(1.0 - np.abs(u_w - 0.5) * 2.0, 0.0, 1.0)
            delit_back = delit_front[:, ::-1, :]
            atlas[:, :half, :3] = delit_front
            atlas[:, half:, :3] = delit_back
            seam_f = 0.5 * (delit_front[:, -1:, :] + delit_back[:, :1, :])
            blend_e = (1.0 - edge_w)[None, :, None] * 0.25
            atlas[:, :half, :3] = np.clip(atlas[:, :half, :3] * (1.0 - blend_e) + seam_f * blend_e, 0.0, 1.0)
        else:
            front_matched, back_matched = _seamless_back_panel(delit_front, side_rgb, is_pants=is_pants_like)
            atlas[:, :half, :3] = front_matched
            atlas[:, half:, :3] = back_matched
        if archetype.startswith("jeans_"):
            nv = tile_norm[:, :, 1].astype(np.float32)
            nv = nv - nv.mean(axis=1, keepdims=True)
            atlas[:, :, :3] = np.clip(atlas[:, :, :3] * (1.0 + 0.12 * nv[:, :, None]), 0.0, 1.0)
        else:
            atlas[:, :, :3] = np.clip(atlas[:, :, :3] * (1.0 + 0.35 * weave_relief[:, :, None]), 0.0, 1.0)
    else:
        # Procedural + delit base color (zero marble streaks on denim!)
        if front_rgb is not None:
            # Extract clean median delit fabric color from user photo
            med_col = np.median(front_rgb.reshape(-1, 3), axis=0)
            rgb = (float(med_col[0]), float(med_col[1]), float(med_col[2]))
        rng = np.random.default_rng(42 if is_pants_like else 17)
        micro_grain = rng.uniform(-0.014, 0.014, (size, size)).astype(np.float32)
        if archetype.startswith("jeans_"):
            nv = tile_norm[:, :, 1].astype(np.float32)
            nv = nv - nv.mean(axis=1, keepdims=True)
            vert = 0.016 * np.sin(yy * (2.0 * math.pi * 26.0 / float(size)))
            shade = np.clip(0.97 + 0.35 * nv + vert + micro_grain * 0.35, 0.90, 1.04)
        else:
            shade = np.clip(0.92 + 0.55 * weave_relief + micro_grain, 0.78, 1.06)
        if not is_pants_like and not is_skirt and pat_key == "striped" and slot == "top":
            stripe_mask = (((yy / 28.0).astype(np.int32) % 2) == 0).astype(np.float32)
            stripe_col = (
                max(0.06, rgb[0] * 0.18 + 0.08),
                max(0.06, rgb[1] * 0.18 + 0.08),
                max(0.08, rgb[2] * 0.18 + 0.08),
            )
            for c in range(3):
                base_c = rgb[c] * shade
                atlas[:, :, c] = np.clip(
                    base_c * (1.0 - 0.85 * stripe_mask) + stripe_col[c] * (0.85 * stripe_mask),
                    0.0,
                    1.0,
                )
        elif is_denim or is_pants_like:
            atlas[:, :, :3] = _apply_denim_wash_rgb(rgb, shade, xx, yy, size, preferred_look, wash_type)
        else:
            for c in range(3):
                atlas[:, :, c] = np.clip(rgb[c] * shade, 0.0, 1.0)

    # Stitched seams, pockets, waistband, topstitching & optional cuffed hem
    if is_pants_like:
        wb = np.exp(-(((yy - 950.0 * s) / (3.5 * s)) ** 2))
        h_map += 0.55 * wb
        seam_accum = np.maximum(seam_accum, wb)
        stitch_col = np.array([0.78, 0.58, 0.28], dtype=np.float32) if is_denim else np.array(rgb, dtype=np.float32) * 0.78

        for sc in (18.0 * s, 494.0 * s, 530.0 * s, 1006.0 * s):
            seam = np.exp(-(((xx - sc) / (2.2 * s)) ** 2))
            h_map += 0.45 * seam
            seam_accum = np.maximum(seam_accum, seam)
            atlas[:, :, :3] *= (1.0 - 0.10 * seam[:, :, None])

        # Front fly J-stitch
        fly_vert = np.exp(-(((xx - 266.0 * s) / (2.0 * s)) ** 2)) * ((yy >= 795.0 * s) & (yy <= 948.0 * s)).astype(np.float32)
        fly_curve = np.exp(-(((np.hypot(xx - 252.0 * s, yy - 795.0 * s) - 14.0 * s) / (2.0 * s)) ** 2)) * (
            (yy >= 778.0 * s) & (yy <= 798.0 * s) & (xx >= 250.0 * s)
        ).astype(np.float32)
        fly = np.maximum(fly_vert, fly_curve)
        if not use_photo_panels:
            h_map += 0.50 * fly
            seam_accum = np.maximum(seam_accum, fly)

        # Back patch pockets (Back panel u >= 0.5)
        for px0, px1 in ((585.0 * s, 710.0 * s), (814.0 * s, 939.0 * s)):
            pmx = 0.5 * (px0 + px1)
            in_y = (yy >= 715.0 * s) & (yy <= 855.0 * s)
            top_e = np.exp(-(((yy - 855.0 * s) / (2.2 * s)) ** 2)) * ((xx >= px0) & (xx <= px1)).astype(np.float32)
            l_e = np.exp(-(((xx - px0) / (2.2 * s)) ** 2)) * in_y.astype(np.float32)
            r_e = np.exp(-(((xx - px1) / (2.2 * s)) ** 2)) * in_y.astype(np.float32)
            bot_v = np.exp(-(((yy - (690.0 * s + 25.0 * s * np.abs(xx - pmx) / max(1.0, 0.5 * (px1 - px0)))) / (2.2 * s)) ** 2)) * (
                (xx >= px0) & (xx <= px1)
            ).astype(np.float32)
            pocket = np.maximum.reduce([top_e, l_e, r_e, bot_v])
            h_map += 0.55 * pocket
            seam_accum = np.maximum(seam_accum, pocket)
            atlas[:, :, :3] = np.clip(atlas[:, :, :3] * (1.0 - 0.16 * pocket[:, :, None]) + stitch_col[None, None, :] * (0.14 * pocket[:, :, None]), 0.0, 1.0)

        # Front scoop pockets + right coin pocket + waistband belt loops (classic 5-pocket jeans identity)
        if is_denim and not use_photo_panels:
            # Waistband double topstitching (upper & lower waistband seams)
            wb_lo = np.exp(-(((yy - 928.0 * s) / (2.4 * s)) ** 2))
            h_map += 0.35 * wb_lo
            seam_accum = np.maximum(seam_accum, wb_lo)
            wb_st = np.maximum(wb, wb_lo)
            atlas[:, :, :3] = np.clip(
                atlas[:, :, :3] * (1.0 - 0.20 * wb_st[:, :, None]) + stitch_col[None, None, :] * (0.24 * wb_st[:, :, None]),
                0.0,
                1.0,
            )
            # 5 belt loops around waistband (front-left, front-right, sides, back-center)
            for bl_x in (148.0 * s, 364.0 * s, 504.0 * s, 768.0 * s, 996.0 * s):
                bl = ((np.abs(xx - bl_x) <= 7.0 * s) & (yy >= 920.0 * s) & (yy <= 962.0 * s)).astype(np.float32)
                h_map += 0.42 * bl
                seam_accum = np.maximum(seam_accum, 0.7 * bl)
                atlas[:, :, :3] *= (1.0 - 0.14 * bl[:, :, None])
            # Front scoop pocket arcs (left & right front hips) + coin pocket
            for cx_p, dir_x in ((88.0 * s, 1.0), (424.0 * s, -1.0)):
                rad_p = np.hypot((xx - cx_p) * 0.92, (yy - 918.0 * s) * 1.10)
                arc = np.exp(-(((rad_p - 78.0 * s) / (2.2 * s)) ** 2)) * (
                    (yy <= 924.0 * s) & (yy >= 820.0 * s) & (((xx - cx_p) * dir_x) >= 0.0)
                ).astype(np.float32)
                h_map += 0.48 * arc
                seam_accum = np.maximum(seam_accum, arc)
                atlas[:, :, :3] = np.clip(
                    atlas[:, :, :3] * (1.0 - 0.18 * arc[:, :, None]) + stitch_col[None, None, :] * (0.26 * arc[:, :, None]),
                    0.0,
                    1.0,
                )
            # Coin pocket on right front hip
            coin = (
                (np.exp(-(((yy - 892.0 * s) / (2.0 * s)) ** 2)) * ((xx >= 352.0 * s) & (xx <= 394.0 * s)).astype(np.float32))
                + (np.exp(-(((yy - 860.0 * s) / (2.0 * s)) ** 2)) * ((xx >= 352.0 * s) & (xx <= 394.0 * s)).astype(np.float32))
            )
            coin = np.clip(coin, 0.0, 1.0)
            h_map += 0.35 * coin
            atlas[:, :, :3] = np.clip(
                atlas[:, :, :3] * (1.0 - 0.14 * coin[:, :, None]) + stitch_col[None, None, :] * (0.20 * coin[:, :, None]),
                0.0,
                1.0,
            )
            # Contrast topstitching on fly J-stitch & outseams
            atlas[:, :, :3] = np.clip(
                atlas[:, :, :3] * (1.0 - 0.16 * fly[:, :, None]) + stitch_col[None, None, :] * (0.24 * fly[:, :, None]),
                0.0,
                1.0,
            )

        # Hardware antique-brass visual tint on waistband button & scoop-pocket rivets
        if has_metal_hw and not use_photo_panels:
            btn_m = np.hypot((xx - 0.25 * size) / 0.85, yy - 0.915 * size) <= (0.0024 * size)
            riv_m = np.zeros((size, size), dtype=bool)
            for rx, ry in ((0.16, 0.84), (0.34, 0.84)):
                riv_m |= np.hypot((xx - rx * size) / 0.85, yy - ry * size) <= (0.0009 * size)
            atlas[btn_m, :3] = np.array([0.56, 0.50, 0.40], dtype=np.float32)
            atlas[riv_m, :3] = np.array([0.54, 0.46, 0.36], dtype=np.float32)

        hem_st = np.exp(-(((yy - 34.0 * s) / (2.5 * s)) ** 2))
        h_map += 0.50 * hem_st
        ws = str(wear_style or "").lower()
        if folded_hem or "fold" in ws or "cuff" in ws:
            # Bottom 16..64 rows (matches glTF bottom rows / PIL [-55:-20] test band)
            cuff = (yy >= 12.0) & (yy <= 64.0)
            atlas[cuff, :3] = np.clip(atlas[cuff, :3] * 0.72 + 0.24, 0.0, 1.0)
            h_map += 0.48 * np.exp(-(((yy - 64.0) / 2.5) ** 2))
    else:
        # Top / Outerwear / Dress / Skirt seams & button placket shading
        if not is_skirt:
            for sc in (24.0, 492.0, 532.0, 1000.0):
                seam = np.exp(-(((xx - sc) / 2.2) ** 2))
                h_map += 0.35 * seam
                seam_accum = np.maximum(seam_accum, seam)
            if is_zip_front and slot == "top":
                z_band = (yy >= 0.14 * size) & (yy <= 0.90 * size)
                z_tape = (np.abs(xx - 0.25 * size) <= 5.5) & z_band
                z_teeth = (np.abs(xx - 0.25 * size) <= 2.2) & z_band & (np.sin(yy * 1.1) > 0.0)
                z_slider = (np.abs(xx - 0.25 * size) <= 4.0) & (yy >= 0.835 * size) & (yy <= 0.865 * size)
                atlas[z_tape, :3] = np.array(
                    [max(0.05, rgb[0] * 0.22), max(0.05, rgb[1] * 0.22), max(0.06, rgb[2] * 0.24)],
                    dtype=np.float32,
                )
                atlas[z_teeth, :3] = np.array([0.28, 0.29, 0.31], dtype=np.float32)
                atlas[z_slider, :3] = np.array([0.36, 0.37, 0.39], dtype=np.float32)
                h_map += (
                    0.38 * z_tape.astype(np.float32)
                    + 0.42 * z_teeth.astype(np.float32)
                    + 0.55 * z_slider.astype(np.float32)
                )
                seam_accum = np.maximum(seam_accum, z_tape.astype(np.float32) * 0.75)
            elif is_button_front:
                placket = np.exp(-(((xx - 0.25 * size) / 7.5) ** 2)) * (yy >= 0.16 * size).astype(np.float32)
                h_map += 0.32 * placket
                seam_accum = np.maximum(seam_accum, 0.7 * placket)
                for by in (0.34, 0.46, 0.58, 0.70, 0.82):
                    bm_btn = np.hypot(xx - 0.25 * size, yy - by * size) <= (0.0065 * size)
                    atlas[bm_btn, :3] = np.array([0.82, 0.82, 0.84], dtype=np.float32)

    diff_img = _pack_jpeg(f"{name}Tex", atlas, colorspace="sRGB")
    del atlas

    orm_arr = add_wrinkles_and_orm(
        size,
        is_pants_like,
        h_map,
        xx,
        yy,
        seam_mask=seam_accum,
        fabric_roughness=tile_rough,
        base_roughness=base_rough,
        has_metal_hardware=has_metal_hw,
        is_button_front=is_button_front,
        is_skirt=is_skirt,
        is_zip_front=is_zip_front,
    )

    # Combine macro seam/wrinkle normal slopes with tiled 512x512 fabric micro-weave tangent normal
    dx = np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1)
    dy = np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0)
    macro_strength = 1.15 if is_pants_like else 0.75
    tile_nx = tile_norm[:, :, 0] * 2.0 - 1.0
    tile_ny = tile_norm[:, :, 1] * 2.0 - 1.0
    tile_nz = np.maximum(0.15, tile_norm[:, :, 2] * 2.0 - 1.0)
    nx = tile_nx * 0.85 - dx * macro_strength
    ny = tile_ny * 0.85 - dy * macro_strength
    nz = tile_nz
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nmap = np.empty((size, size, 4), dtype=np.float32)
    nmap[:, :, 0] = 0.5 + 0.5 * (nx * inv_len)
    nmap[:, :, 1] = 0.5 + 0.5 * (ny * inv_len)
    nmap[:, :, 2] = 0.5 + 0.5 * (nz * inv_len)
    nmap[:, :, 3] = 1.0

    norm_img = _pack_jpeg(f"{name}Norm", nmap, colorspace="Non-Color")
    orm_img = _pack_jpeg(f"{name}ORM", orm_arr, colorspace="Non-Color")
    del h_map, seam_accum, xx, yy, nmap, orm_arr

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diff_img
    try:
        tex.extension = "EXTEND"
    except Exception:
        pass
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    norm_tex = nt.nodes.new("ShaderNodeTexImage")
    norm_tex.image = norm_img
    norm_node = nt.nodes.new("ShaderNodeNormalMap")
    norm_node.inputs["Strength"].default_value = 0.72
    nt.links.new(norm_tex.outputs["Color"], norm_node.inputs["Color"])
    if "Normal" in bsdf.inputs:
        nt.links.new(norm_node.outputs["Normal"], bsdf.inputs["Normal"])

    orm_tex = nt.nodes.new("ShaderNodeTexImage")
    orm_tex.image = orm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(orm_tex.outputs["Color"], sep.inputs["Color"])
    if "Roughness" in bsdf.inputs:
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    _connect_gltf_occlusion(nt, sep.outputs["Red"])
    return mat


# ---------------------------------------------------------------------------
# Step 32 Public Entrypoint: assemble_outfit
# ---------------------------------------------------------------------------

def _resolve_footwear_archetype(
    outfit_spec: dict,
    clothing_mode: str,
    wear_style: str,
    selected_assets: dict,
) -> str:
    ws = str(wear_style or "").lower()
    ws_map = {
        "with_boots": "boots_ankle",
        "boots": "boots_ankle",
        "heels": "heels",
        "with_heels": "heels",
        "dress": "loafers_dress",
        "loafers": "loafers_dress",
        "sandals": "sandals_flats",
        "flats": "sandals_flats",
        "sneakers": "sneakers_low",
    }
    shoe_alias = {
        "sneakers": "sneakers_low",
        "boots": "boots_ankle",
        "with_boots": "boots_ankle",
        "heels": "heels",
        "with_heels": "heels",
        "loafers": "loafers_dress",
        "dress": "loafers_dress",
        "sandals": "sandals_flats",
        "flats": "sandals_flats",
    }
    canonical = ("sneakers_low", "boots_ankle", "loafers_dress", "heels", "sandals_flats")

    def _as_shoe(val: str) -> str:
        key = shoe_alias.get(val, val)
        mapped = ws_map.get(key, key)
        return mapped if mapped in canonical else ""

    explicit = ""
    for tok in ws.split(","):
        explicit = _as_shoe(tok.strip())
        if explicit:
            break
    # Catalog try-on follows wear_style. preserve_user keeps a real detected shoe,
    # and only then falls through to wear_style (no-photo requests have no detection).
    if clothing_mode == "tryon_catalog" and explicit:
        return explicit
    det_shoe = _as_shoe(str(outfit_spec.get("footwear_archetype") or "").lower().strip())
    if det_shoe:
        return det_shoe
    if explicit:
        return explicit
    sel_shoe = _as_shoe(str(selected_assets.get("footwear_id") or "").lower().strip())
    if sel_shoe:
        return sel_shoe
    return "sneakers_low"


def assemble_outfit(
    human,
    rig,
    outfit_spec: dict | None = None,
    clothing_mode: str = "preserve_user",
    fit_params: dict | None = None,
    *,
    assets_dir: str | Path | None = None,
    catalog: dict | None = None,
    gender: str = "female",
    measurements: dict | None = None,
    selected_assets: dict | None = None,
    colors: dict | None = None,
    fit_options: dict | None = None,
    product_fit: dict | None = None,
    tex_paths: dict | None = None,
    shoes_obj=None,
) -> dict[str, Any]:
    """Assemble a modular CC0 .mhclo outfit onto `human`, bind bone weights to `rig` before pose bake,
    apply CPU fit-tension 3D folds & targeted Solidify thickness, and assign cached fabric PBR materials.
    """
    t_start = time.perf_counter()
    fp = dict(fit_params or {})
    spec = dict(outfit_spec or {})

    resolved_assets = Path(assets_dir or fp.get("assets_dir") or (Path(__file__).resolve().parent.parent / "assets"))
    cat = catalog or fp.get("catalog") or _load_catalog(resolved_assets)
    gender_key = str(gender or fp.get("gender") or "female").lower().strip()
    meas = measurements or fp.get("measurements") or {}
    sel = selected_assets or fp.get("selected_assets") or {}
    cols = dict(colors or fp.get("colors") or {})
    spec_cols = spec.get("colors") or {}
    fit_opts = dict(fit_options or fp.get("fit_options") or {})
    pfit = dict(product_fit or fp.get("product_fit") or {})
    tpaths = dict(tex_paths or fp.get("tex_paths") or {})
    if shoes_obj is None:
        shoes_obj = fp.get("shoes_obj")

    raw_cut = str(fit_opts.get("preferred_fit") or fit_opts.get("cut") or fp.get("cut") or sel.get("bottom_cut") or "straight").lower().strip()
    rise = str(fit_opts.get("preferred_rise") or fit_opts.get("rise") or fp.get("rise") or "mid_rise").lower().strip()
    if rise not in ("low_rise", "mid_rise", "high_rise"):
        rise = "mid_rise"
    raw_len = str(fit_opts.get("preferred_length") or fit_opts.get("length") or fp.get("length") or "full_length").lower().strip()
    first_len = next((t.strip() for t in raw_len.split(",") if t.strip()), "full_length")
    if first_len not in ("extra_long", "full_length", "shorts"):
        first_len = first_len.replace("_length", "")
    if first_len == "full":
        first_len = "full_length"
    length = first_len if first_len in ("cropped", "ankle", "full_length", "extra_long", "shorts") else "full_length"
    category_key = _norm_token(fit_opts.get("category") or fp.get("category") or "")
    category_name_key = _norm_token(fit_opts.get("category_name") or fp.get("category_name") or "")
    is_shorts_category = (
        "short" in category_key
        or "bermuda" in category_key
        or "short" in category_name_key
        or "bermuda" in category_name_key
        or length == "shorts"
    )
    is_longs_category = any(
        tok in category_key or tok in category_name_key
        for tok in ("long", "jean", "denim", "trouser", "pant")
    )
    wear_style = str(fit_opts.get("wear_style") or fp.get("wear_style") or "casual").lower().strip()
    preferred_look = _norm_token(fit_opts.get("preferred_look") or fp.get("preferred_look") or "perfect_fit") or "perfect_fit"
    wash_type = ",".join(_norm_token(t) for t in str(fit_opts.get("wash_type") or fp.get("wash_type") or "").split(",") if _norm_token(t))
    stretch_pref = _norm_token(fit_opts.get("stretch_preference") or fp.get("stretch_preference") or "")
    folded_hem = bool(fit_opts.get("folded_hem") or fp.get("folded_hem") or ("fold" in wear_style) or ("cuff" in wear_style))
    garment_source = str(tpaths.get("garment_source") or fp.get("garment_source") or "procedural").lower().strip()

    mode = str(clothing_mode or "preserve_user").lower().strip()
    if mode == "auto":
        has_cat_params = bool(
            garment_source == "garment_photo"
            or pfit.get("product_waist_cm")
            or pfit.get("product_hip_cm")
            or pfit.get("product_inseam_cm")
            or pfit.get("fabric_stretch_percentage") is not None
            or pfit.get("size_label")
            or wash_type
        )
        mode = "tryon_catalog" if has_cat_params else "preserve_user"
    if mode not in ("preserve_user", "tryon_catalog"):
        mode = "preserve_user"

    # Resolve MPFB2 services once
    human_service = _mpfb_symbol("mpfb.services.humanservice", "HumanService")
    clothes_service = _mpfb_symbol("mpfb.services.clothesservice", "ClothesService")
    try:
        rig_service = _mpfb_symbol("mpfb.services.rigservice", "RigService")
    except Exception:
        rig_service = None
    mhclo_cls = _mpfb_symbol("mpfb.entities.clothes.mhclo", "Mhclo")

    top_tex = tpaths.get("top_tex_path") or fp.get("top_tex_path")
    side_top_tex = tpaths.get("side_top_tex_path") or fp.get("side_top_tex_path")
    bot_tex = tpaths.get("bottom_tex_path") or fp.get("bottom_tex_path")
    side_bot_tex = tpaths.get("side_bottom_tex_path") or fp.get("side_bottom_tex_path")

    top_hex = str(cols.get("top") or spec_cols.get("top_hex") or "#e8e8e8")
    outer_hex = str(cols.get("outerwear") or spec_cols.get("outerwear_hex") or "#2b3545")
    bot_hex = str(cols.get("bottom") or spec_cols.get("bottom_hex") or "#315b81")
    full_hex = str(cols.get("fullbody") or spec_cols.get("fullbody_hex") or top_hex)
    head_hex = str(cols.get("headwear") or spec_cols.get("headwear_hex") or top_hex)

    patterns = spec.get("patterns") or {}
    det_top = str(spec.get("top_archetype") or sel.get("top_id") or "tshirt_crew").lower().strip()
    det_outer = str(spec.get("outerwear_archetype") or "none").lower().strip()
    det_bot = str(spec.get("bottom_archetype") or sel.get("bottom_cut") or "jeans_straight").lower().strip()
    # Photo onboarding still honors an explicit denim cut (skinny/straight/bootcut/relaxed)
    # when the detected bottom is jeans. Skirts, shorts, and dresses stay as detected.
    requested_denim = _CANONICAL_DENIM_CUTS.get(raw_cut)
    if is_shorts_category:
        det_bot = "shorts"
    elif mode == "preserve_user" and requested_denim and (det_bot.startswith("jeans_") or is_longs_category):
        det_bot = requested_denim
    det_full = str(spec.get("fullbody_archetype") or "none").lower().strip()
    det_head = str(spec.get("headwear_eyewear") or ("hijab" if spec.get("hijab_detected") else "none")).lower().strip()

    slots_built: dict[str, dict[str, Any]] = {}
    garments_ordered: list = []
    open_margins_mm: dict[str, float] = {}
    normalized_top = False
    tucked_top = False

    def _build_slot(slot_name: str, obj_name: str, entry: dict, hex_c: str, tex_p, side_tex_p, pat: str, ease_override=None, is_tuck_top=False, inner_objs=None, rise_z_ref=None, is_zip_front=False):
        obj = _load_and_bind_mhclo(
            human, rig, entry["abs_path"], obj_name, human_service, clothes_service, rig_service, mhclo_cls
        )
        if slot_name == "outerwear" and inner_objs:
            _apply_outerwear_clearance(obj, inner_objs, clearance_m=0.007)
        if is_tuck_top and rise_z_ref is not None:
            _tuck_top_at_waist(obj, rise_z_ref)

        hem_z, rz, cz = None, None, None
        if slot_name == "bottom":
            hem_z, rz, cz = _customize_bottom_cut_rise_length(
                obj,
                human,
                entry["archetype"],
                rise=rise,
                length=length,
                product_fit=pfit,
                measurements=meas,
                folded_hem=folded_hem,
                top_obj=(slots_built.get("top") or {}).get("object"),
                top_archetype=str((slots_built.get("top") or {}).get("archetype") or ""),
                preferred_look=preferred_look,
                stretch_preference=stretch_pref,
                is_tucked_top=tucked_top,
            )

        fold_res = apply_fit_tension_folds_and_thickness(
            obj,
            slot=slot_name,
            archetype=entry["archetype"],
            fit_ease_cm=ease_override,
            human=human,
            crotch_z=cz,
            rise_z=rz,
            thickness_mm=2.2 if slot_name == "outerwear" else 2.0,
        )
        # A pattern inferred from a worn-person photo cannot be faithfully
        # reconstructed after we intentionally stop projecting that photo onto
        # the garment UVs.  Rendering it procedurally produced false zebra
        # stripes on otherwise solid shirts.  Keep the sampled colour and PBR
        # fabric; use a pattern only for an isolated product-garment upload.
        material_pattern = pat if garment_source == "garment_photo" else "solid"
        mat = build_archetype_pbr_material(
            obj_name,
            archetype=entry["archetype"],
            slot=slot_name,
            hex_color=hex_c,
            fabric_preset=entry.get("fabric_preset"),
            assets_dir=resolved_assets,
            tex_path=tex_p,
            side_tex_path=side_tex_p,
            garment_source=garment_source,
            pattern=material_pattern,
            preferred_look=preferred_look,
            wear_style=wear_style,
            wash_type=wash_type,
            stretch_preference=stretch_pref,
            folded_hem=(folded_hem and slot_name == "bottom"),
            is_zip_front=is_zip_front,
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)

        margin_mm = float(entry.get("open_boundary_margin_mm") or 12.0)
        open_margins_mm[obj.name] = margin_mm
        info = {
            "object": obj,
            "archetype": entry["archetype"],
            "material": mat,
            "catalog_entry": entry,
            "fold_info": fold_res,
            "hem_z": hem_z,
            "rise_z": rz,
        }
        slots_built[slot_name] = info
        garments_ordered.append(obj)
        return info

    # Compute body ease from product_fit / preferred_look / stretch_preference for bottom tryon
    body_w = _fnum(meas, "waist_cm", 76.0)
    body_h = _fnum(meas, "hip_cm", 96.0)
    prod_w = _fnum(pfit, "product_waist_cm", 0.0)
    prod_h = _fnum(pfit, "product_hip_cm", 0.0)
    bottom_ease_override = None
    if prod_w > 0.0 or prod_h > 0.0:
        ew = (prod_w - body_w) if prod_w > 0.0 else None
        eh = (prod_h - body_h) if prod_h > 0.0 else None
        bottom_ease_override = {"waist_ease_cm": ew, "hip_ease_cm": eh}
    else:
        target_bot_arch = "shorts" if is_shorts_category else (_CANONICAL_DENIM_CUTS.get(raw_cut, "jeans_straight") if mode == "tryon_catalog" else det_bot)
        base_ease = _ARCHETYPE_DEFAULT_EASE_CM.get(target_bot_arch, 4.0)
        ease_delta = 0.0
        if preferred_look == "tight":
            ease_delta -= 1.2
        elif preferred_look == "relaxed":
            ease_delta += 2.0
        if stretch_pref in ("high", "high_stretch", "stretch"):
            ease_delta -= 0.6
        elif stretch_pref in ("non_stretch", "non", "rigid"):
            ease_delta += 0.9
        if abs(ease_delta) > 1e-4:
            bottom_ease_override = max(0.6, base_ease + ease_delta)

    if mode == "preserve_user":
        full_entry = _resolve_catalog_entry(cat, "fullbody", det_full, resolved_assets) if det_full != "none" else None
        if full_entry is not None:
            _build_slot(
                "fullbody",
                "MPFBFullbody",
                full_entry,
                full_hex,
                top_tex or bot_tex,
                side_top_tex or side_bot_tex,
                str(patterns.get("fullbody") or "solid"),
            )
            outer_entry = _resolve_catalog_entry(cat, "outerwear", det_outer, resolved_assets) if det_outer != "none" else None
            if outer_entry is not None:
                _build_slot(
                    "outerwear",
                    "MPFBOuterwear",
                    outer_entry,
                    outer_hex,
                    None,
                    None,
                    str(patterns.get("outerwear") or "solid"),
                    inner_objs=[slots_built["fullbody"]["object"]],
                )
        else:
            top_entry = _resolve_catalog_entry(cat, "top", det_top, resolved_assets) or _resolve_catalog_entry(cat, "top", "tshirt_crew", resolved_assets)
            bot_entry = _resolve_catalog_entry(cat, "bottom", det_bot, resolved_assets) or _resolve_catalog_entry(cat, "bottom", "jeans_straight", resolved_assets)
            is_long_untucked_top = (top_entry is not None) and (
                top_entry["archetype"] in _UNTUCKED_TOPS or str(top_entry["archetype"]).startswith("shirt_button_")
            )
            target_rise_z_pres = None
            if top_entry is not None and bot_entry is not None and not is_long_untucked_top and not bot_entry["archetype"].startswith("skirt_"):
                z0_p, h_p, _cz_p = _human_vertical_metrics(human)
                sc_p = h_p / 1.70
                base_rz_p = z0_p + 0.595 * h_p
                target_rise_z_pres = base_rz_p + (-0.032 * sc_p if rise == "low_rise" else (0.042 * sc_p if rise == "high_rise" else 0.0))

            if top_entry is not None:
                _build_slot(
                    "top",
                    "MPFBTop",
                    top_entry,
                    top_hex,
                    top_tex,
                    side_top_tex,
                    str(patterns.get("top") or "solid"),
                    is_tuck_top=(target_rise_z_pres is not None),
                    rise_z_ref=target_rise_z_pres,
                )
            outer_entry = _resolve_catalog_entry(cat, "outerwear", det_outer, resolved_assets) if det_outer != "none" else None
            if outer_entry is not None:
                inner = [slots_built["top"]["object"]] if "top" in slots_built else []
                _build_slot(
                    "outerwear",
                    "MPFBOuterwear",
                    outer_entry,
                    outer_hex,
                    None,
                    None,
                    str(patterns.get("outerwear") or "solid"),
                    inner_objs=inner,
                )
            if bot_entry is not None:
                _build_slot(
                    "bottom",
                    "MPFBBottom",
                    bot_entry,
                    bot_hex,
                    bot_tex,
                    side_bot_tex,
                    str(patterns.get("bottom") or "solid"),
                    ease_override=bottom_ease_override,
                )
                if is_long_untucked_top and "top" in slots_built:
                    _apply_outerwear_clearance(slots_built["top"]["object"], [slots_built["bottom"]["object"]], clearance_m=0.0055)
    else:
        # "tryon_catalog": strictly honor user preferences for catalog denim/shorts + non-occluding tucked top
        if is_shorts_category:
            bot_entry = _resolve_catalog_entry(cat, "bottom", "shorts", resolved_assets) or _resolve_catalog_entry(cat, "bottom", "jeans_straight", resolved_assets)
        else:
            denim_arch = _CANONICAL_DENIM_CUTS.get(raw_cut, "jeans_straight")
            bot_entry = _resolve_catalog_entry(cat, "bottom", denim_arch, resolved_assets) or _resolve_catalog_entry(cat, "bottom", "jeans_straight", resolved_assets)

        # Preserve the user's upper-body look (color, texture, and waist-length outerwear) while keeping the
        # jeans waistband/legs completely visible for their chosen denim fit preference.
        is_occluding_outfit = (det_full != "none") or (det_outer != "none") or (det_top in _OCCLUDING_TOPS_FOR_TRYON)
        has_open_outer = det_outer != "none"
        top_has_zipper = bool(spec.get("has_zipper")) and (not has_open_outer)
        det_sleeve = str(spec.get("sleeve_length") or "short").lower().strip()
        det_neck = str(spec.get("neckline_type") or "crew").lower().strip()
        wants_long_sleeve = (not has_open_outer) and (det_sleeve in ("long", "three_quarter"))
        if has_open_outer:
            norm_arch = "tshirt_crew"
            norm_hex = full_hex if det_full != "none" else top_hex
            norm_tex = None
            norm_side_tex = None
            normalized_top = True
        elif top_has_zipper:
            norm_arch = "shirt_button_long"
            norm_hex = top_hex
            norm_tex = None
            norm_side_tex = None
            normalized_top = True
        elif det_full != "none":
            norm_arch = "longsleeve_tee" if wants_long_sleeve else "tshirt_crew"
            norm_hex = full_hex
            norm_tex = None
            norm_side_tex = None
            normalized_top = True
        elif det_top in _OCCLUDING_TOPS_FOR_TRYON:
            if det_top in ("hoodie", "sweater_knit"):
                norm_arch = det_top
            elif wants_long_sleeve:
                norm_arch = "shirt_button_long" if det_neck == "collar_button" else "longsleeve_tee"
            else:
                norm_arch = "tshirt_crew"
            norm_hex = top_hex
            norm_tex = None
            norm_side_tex = None
            normalized_top = True
        else:
            norm_arch = det_top
            if norm_arch in ("tshirt_crew", "tshirt_vneck", "tshirt_fitted", "tshirt_relaxed") and wants_long_sleeve:
                norm_arch = "shirt_button_long" if det_neck == "collar_button" else "longsleeve_tee"
            norm_hex = top_hex
            norm_tex = None
            norm_side_tex = None

        catalog_top_uploaded = bool(tpaths.get("catalog_top_uploaded"))
        if catalog_top_uploaded:
            norm_tex = top_tex
            norm_side_tex = side_top_tex
        top_entry = _resolve_catalog_entry(cat, "top", norm_arch, resolved_assets) or _resolve_catalog_entry(cat, "top", "tshirt_crew", resolved_assets)

        # Compute target rise_z from human metrics so top tucks cleanly above waistband
        z0, height, crotch_z = _human_vertical_metrics(human)
        scale = height / 1.70
        base_rise_z = z0 + 0.595 * height
        if rise == "low_rise":
            target_rise_z = base_rise_z - 0.032 * scale
        elif rise == "high_rise":
            target_rise_z = base_rise_z + 0.042 * scale
        else:
            target_rise_z = base_rise_z

        if top_entry is not None:
            tucked_top = not catalog_top_uploaded
            _build_slot(
                "top",
                "MPFBTop",
                top_entry,
                norm_hex,
                norm_tex,
                norm_side_tex,
                str(patterns.get("fullbody" if det_full != "none" else "top") or "solid"),
                ease_override=1.8 if normalized_top else None,
                is_tuck_top=tucked_top,
                rise_z_ref=target_rise_z,
                is_zip_front=top_has_zipper,
            )

        if bot_entry is not None:
            # In tryon_catalog (Jeans Fit Journey), always render authentic catalog denim matching wash_type
            # unless an explicit product_color or clean denim garment_photo was supplied (never inherit user's non-jeans chinos/leggings/dress color).
            _WASH_DENIM_HEX = {
                "raw_denim": "#1c2d4a",
                "dark_wash": "#1c2d4a",
                "whiskering": "#2d4e76",
                "enzyme_wash": "#395b83",
                "vintage_wash": "#43668b",
                "stone_wash": "#4b6f96",
                "sandblasting": "#4d7096",
                "acid_wash": "#58779a",
                "snow_wash": "#7498bd",
                "bleach_wash": "#7da2c6",
                "light_wash": "#7da2c6",
            }
            first_wash = next((_norm_token(t) for t in str(wash_type or "").split(",") if _norm_token(t)), "")
            explicit_prod_col = str(fp.get("product_color") or fit_opts.get("product_color") or "").strip()
            tryon_bot_tex = bot_tex if garment_source == "garment_photo" else None
            tryon_side_tex = side_bot_tex if garment_source == "garment_photo" else None
            if explicit_prod_col.startswith("#") and len(explicit_prod_col) == 7:
                catalog_bot_hex = explicit_prod_col
            elif garment_source == "garment_photo":
                # Guard against skin/beige bleed from full-body e-commerce model photos
                br, bg, bb = _hex_to_rgb(bot_hex, fallback=(0.20, 0.34, 0.49))
                looks_skin_beige = (br > bb + 0.08) and (br > 0.38) and (bg > 0.28)
                if looks_skin_beige:
                    catalog_bot_hex = _WASH_DENIM_HEX.get(first_wash, "#33567d")
                    tryon_bot_tex = None
                    tryon_side_tex = None
                else:
                    catalog_bot_hex = bot_hex
            else:
                catalog_bot_hex = _WASH_DENIM_HEX.get(first_wash, "#33567d")
            _build_slot(
                "bottom",
                "MPFBBottom",
                bot_entry,
                catalog_bot_hex,
                tryon_bot_tex,
                tryon_side_tex,
                "denim_twill",
                ease_override=bottom_ease_override,
            )

        # Keep open-front user outerwear (jacket, blazer, cardigan, or open long coat) over top + jeans
        if det_outer != "none":
            outer_entry = _resolve_catalog_entry(cat, "outerwear", det_outer, resolved_assets)
            if outer_entry is not None:
                inner = [
                    o for o in (
                        (slots_built.get("top") or {}).get("object"),
                        (slots_built.get("bottom") or {}).get("object"),
                    )
                    if o is not None
                ]
                _build_slot(
                    "outerwear",
                    "MPFBOuterwear",
                    outer_entry,
                    outer_hex,
                    None,
                    None,
                    str(patterns.get("outerwear") or "solid"),
                    inner_objs=inner,
                )

    # Optional Hijab headscarf / Cap
    if spec.get("hijab_detected") or det_head == "hijab":
        hijab_entry = _resolve_catalog_entry(cat, "headwear", "hijab", resolved_assets)
        if hijab_entry is not None:
            _build_slot("headwear", "MPFBHijab", hijab_entry, head_hex, None, None, "solid")
    elif det_head == "cap_hat":
        cap_entry = _resolve_catalog_entry(cat, "headwear", "cap_hat", resolved_assets)
        if cap_entry is not None:
            _build_slot("headwear", "MPFBHeadwear", cap_entry, head_hex, None, None, "solid")

    # Pose is already on `rig`. Bake it onto each top/dress, then seat the sleeves.
    _pose_fit_sleeves(slots_built, human, rig)

    footwear_archetype = _resolve_footwear_archetype(spec, mode, wear_style, sel)
    return {
        "clothing_mode": mode,
        "garments": garments_ordered,
        "slots": slots_built,
        "top": (slots_built.get("top") or {}).get("object"),
        "outerwear": (slots_built.get("outerwear") or {}).get("object"),
        "bottom": (slots_built.get("bottom") or {}).get("object"),
        "fullbody": (slots_built.get("fullbody") or {}).get("object"),
        "headwear": (slots_built.get("headwear") or {}).get("object"),
        "footwear_archetype": footwear_archetype,
        "open_boundary_margins_mm": open_margins_mm,
        "tucked_top": tucked_top,
        "normalized_top": normalized_top,
        "shoes_obj": shoes_obj,
        "elapsed_sec": round(time.perf_counter() - t_start, 4),
    }
