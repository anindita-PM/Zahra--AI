"""
Headless Blender worker for 360-degree avatars.

Runs inside Blender and selects the realistic GLB or MPFB2 pipeline per job.
"""

import itertools
import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import anatomy_morphs  # noqa: E402
import garment_builder  # noqa: E402
import skin_pbr  # noqa: E402


def parse_args() -> dict:
    if "--" not in sys.argv:
        raise ValueError("Missing '--' separator before worker arguments.")
    argv = sys.argv[sys.argv.index("--") + 1 :]
    if "--input-json" not in argv:
        raise ValueError("Missing --input-json <path> argument.")
    idx = argv.index("--input-json")
    return json.loads(Path(argv[idx + 1]).read_text(encoding="utf-8"))


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def lerp(a, b, t):
    return a + (b - a) * t


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def srgb_to_linear(c):
    c = clamp(c, 0.0, 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgb(hex_color, fallback=(0.55, 0.45, 0.38)):
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return fallback
    try:
        return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return fallback


def hex_to_linear_rgb(hex_color, fallback=(0.55, 0.45, 0.38)):
    return tuple(srgb_to_linear(c) for c in hex_to_rgb(hex_color, fallback=fallback))


def fnum(data, key, default=0.0):
    try:
        return float((data or {}).get(key, default) or default)
    except (TypeError, ValueError):
        return float(default)


def measurement_fit_report(requested, measured, pose_quality=None):
    """Return an auditable comparison of requested and final body dimensions.

    The avatar is generated from a fitted MPFB mesh, not a literal body scan.  A
    final comparison keeps the response honest and makes regressions in the
    fitting stage visible without pretending that an unobserved back/side is an
    exact reconstruction.
    """
    pairs = (
        ("height_cm", "height_cm"),
        ("chest_cm", "chest_circ_cm"),
        ("waist_cm", "waist_circ_cm"),
        ("hip_cm", "hip_circ_cm"),
        ("thigh_cm", "thigh_circ_cm"),
    )
    deltas = {}
    absolute = []
    for request_key, output_key in pairs:
        target = fnum(requested, request_key, 0.0)
        actual = fnum(measured, output_key, 0.0)
        if target <= 0.0 or actual <= 0.0:
            continue
        delta = round(actual - target, 2)
        deltas[request_key] = delta
        absolute.append(abs(delta))

    pose = pose_quality if isinstance(pose_quality, dict) else {}
    flags = pose.get("occlusion_flags")
    return {
        "final_measurement_delta_cm": deltas,
        "mean_absolute_delta_cm": round(sum(absolute) / len(absolute), 2) if absolute else None,
        "within_2cm": sum(1 for value in absolute if value <= 2.0),
        "measured_dimensions": len(absolute),
        "input_limitations": list(flags) if isinstance(flags, (list, tuple)) else [],
    }


def _mpfb_symbol(module_suffix: str, symbol: str):
    import sys
    import importlib
    import bpy

    addon_candidates = (
        "bl_ext.blender_org.mpfb",
        "bl_ext.user_default.mpfb",
        "mpfb",
    )

    mpfb_root = None
    errors = []

    for addon_id in addon_candidates:
        try:
            if addon_id not in bpy.context.preferences.addons:
                bpy.ops.preferences.addon_enable(module=addon_id)

            if addon_id in bpy.context.preferences.addons:
                mpfb_root = importlib.import_module(addon_id)
                break

        except Exception as exc:
            errors.append(f"{addon_id}: {exc}")

    if mpfb_root is None:
        raise RuntimeError(
            "Unable to initialize MPFB2: " + " | ".join(errors)
        )

    # Establish the canonical package alias BEFORE importing services.
    sys.modules["mpfb"] = mpfb_root

    # Import the requested service.
    module = importlib.import_module(
        f"mpfb.{module_suffix}"
    )

    if not hasattr(module, symbol):
        raise RuntimeError(
            f"MPFB2 symbol not found: {module_suffix}.{symbol}"
        )

    return getattr(module, symbol)
def make_material(name, hex_color, roughness, specular=0.22, fabric_bump=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    try:
        mat.use_backface_culling = False
    except Exception:
        pass
    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*hex_to_linear_rgb(hex_color), 1.0)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    if spec is not None:
        spec.default_value = float(specular)
    mat.diffuse_color = (*hex_to_rgb(hex_color), 1.0)
    return mat


def _make_twill_material(name, hex_color, roughness, specular=0.14):
    mat = make_material(name, hex_color, roughness, specular=specular)
    try:
        import numpy as np
    except Exception:
        return mat
    size = 512
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    twill = 0.5 + 0.5 * np.sin((2.0 * math.pi / 8.0) * (xx + yy))
    warp = 0.5 + 0.5 * np.sin((2.0 * math.pi / 4.0) * xx)
    weft = 0.5 + 0.5 * np.sin((2.0 * math.pi / 4.0) * yy)
    rng = np.random.default_rng(42)
    grain = rng.uniform(-0.025, 0.025, (size, size)).astype(np.float32)
    shade = np.clip(0.86 + 0.11 * twill + 0.025 * warp + 0.025 * weft + grain, 0.78, 1.02)

    rgb = hex_to_rgb(hex_color)
    arr = np.empty((size, size, 4), dtype=np.float32)
    arr[:, :, 0] = np.clip(rgb[0] * shade, 0.0, 1.0)
    arr[:, :, 1] = np.clip(rgb[1] * shade, 0.0, 1.0)
    arr[:, :, 2] = np.clip(rgb[2] * shade, 0.0, 1.0)
    arr[:, :, 3] = 1.0

    tex_name = f"{name}Tex"
    img = bpy.data.images.new(tex_name, size, size, alpha=True)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_png = Path(tmp_dir) / f"{tex_name}.png"
        img.filepath_raw = str(tmp_png)
        img.file_format = "PNG"
        img.save()
        img.pack()
        tmp_png.unlink(missing_ok=True)

    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    try:
        tex.extension = "REPEAT"
    except Exception:
        pass
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _pack_numpy_image(name: str, arr, colorspace: str = "sRGB"):
    import numpy as np

    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = arr
    else:
        rgba = arr
    img = bpy.data.images.new(name, w, h, alpha=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pixels.foreach_set(np.ascontiguousarray(np.clip(rgba, 0.0, 1.0), dtype=np.float32).ravel())
    try:
        img.pack()
    except Exception:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_png = Path(tmp_dir) / f"{name}.png"
            img.filepath_raw = str(tmp_png)
            img.file_format = "PNG"
            img.save()
            img.pack()
            tmp_png.unlink(missing_ok=True)
    return img


def _pack_numpy_jpeg(name: str, arr, colorspace: str = "sRGB", quality: int = 86):
    """Save an opaque (H, W, 3|4) float32 array as JPEG (Q=84-88) and pack for glTF AUTO image/jpeg."""
    import numpy as np

    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
    tmp_img = bpy.data.images.new(f"__tmp_{name}", w, h, alpha=False)
    try:
        tmp_img.colorspace_settings.name = colorspace
    except Exception:
        pass
    tmp_img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    scene = bpy.context.scene
    prev_q = int(getattr(scene.render.image_settings, "quality", 90))
    try:
        scene.render.image_settings.quality = int(clamp(quality, 80, 95))
    except Exception:
        pass
    with tempfile.TemporaryDirectory() as tmp_dir:
        jpg_path = Path(tmp_dir) / f"{name}.jpg"
        tmp_img.filepath_raw = str(jpg_path)
        tmp_img.file_format = "JPEG"
        tmp_img.save()
        bpy.data.images.remove(tmp_img)
        packed = bpy.data.images.load(str(jpg_path))
        packed.name = name
        try:
            packed.colorspace_settings.name = colorspace
        except Exception:
            pass
        packed.pack()
    try:
        scene.render.image_settings.quality = prev_q
    except Exception:
        pass
    return packed


def _load_rgb_array(tex_path, target_w: int, target_h: int):
    import numpy as np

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


def _graphic_suppressed_back(front_rgb, is_pants: bool):
    import numpy as np

    h, w, _ = front_rgb.shape
    # Sample outer/lower fabric regions, avoiding central chest graphic or front fly zone
    mask = np.ones((h, w), dtype=bool)
    if is_pants:
        mask[int(h * 0.70) :, int(w * 0.35) : int(w * 0.65)] = False
    else:
        mask[int(h * 0.40) : int(h * 0.85), int(w * 0.24) : int(w * 0.76)] = False
    samples = front_rgb[mask]
    if samples.shape[0] < 64:
        samples = front_rgb.reshape(-1, 3)
    base_col = np.median(samples, axis=0)

    # Extract subtle high-frequency fabric grain and vertical wash profile from outer columns
    edge_strip = np.concatenate([front_rgb[:, : max(16, w // 6), :], front_rgb[:, -max(16, w // 6) :, :]], axis=1)
    row_col = np.median(edge_strip, axis=1)  # (h, 3)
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
    clean_fill[:, :, 0] = np.clip(blend_col[:, 0:1] + tiled_grain, 0.0, 1.0)
    clean_fill[:, :, 1] = np.clip(blend_col[:, 1:2] + tiled_grain, 0.0, 1.0)
    clean_fill[:, :, 2] = np.clip(blend_col[:, 2:3] + tiled_grain, 0.0, 1.0)

    # Mirror authentic cloth wash/knit variations from front onto back while suppressing center logos/flies
    mirrored = front_rgb[:, ::-1, :]
    col_diff = np.linalg.norm(mirrored - smooth_row[:, None, :], axis=2)
    outlier = col_diff > 0.14
    if is_pants:
        # Inpaint only the narrow center fly seam using adjacent upper thigh fabric so back matches seamlessly
        c0, c1 = int(w * 0.45), int(w * 0.55)
        r0 = int(h * 0.72)
        sw_w = c1 - c0
        src_strip = mirrored[r0:, max(0, c0 - sw_w) : c0]
        if src_strip.shape[1] == sw_w:
            clean_fill[r0:, c0:c1] = src_strip[:, ::-1, :]
        fly_box = np.zeros((h, w), dtype=bool)
        fly_box[r0:, c0:c1] = True
        outlier = outlier | fly_box
    else:
        # On tops, suppress center placket (0.45..0.55) with smooth outer-fabric knit so buttons/pockets never echo on back
        c0, c1 = int(w * 0.45), int(w * 0.55)
        r0, r1 = int(h * 0.16), int(h * 0.90)
        placket_box = np.zeros((h, w), dtype=bool)
        placket_box[r0:r1, c0:c1] = True
        outlier = outlier | placket_box
    if np.any(outlier):
        # Dilate outlier mask cleanly (~9px) via 9x9 separable pass so graphic edges never leak
        om = outlier.astype(np.float32)
        om_p = np.pad(om, 4, mode="edge")
        om_blur = sum(om_p[dy : dy + h, dx : dx + w] for dy in range(0, 9, 2) for dx in range(0, 9, 2)) / 25.0
        w_clean = np.clip(om_blur * 2.5, 0.0, 1.0)
        return np.clip(mirrored * (1.0 - w_clean[:, :, None]) + clean_fill * w_clean[:, :, None], 0.0, 1.0)
    return mirrored


def _seamless_back_panel(front_rgb, side_rgb, is_pants: bool):
    """Return (front_matched, back_matched) with feathered outseam columns so side views show zero vertical jump."""
    import numpy as np

    if side_rgb is not None:
        supp_s = _graphic_suppressed_back(side_rgb, is_pants=is_pants)
        supp_f = _graphic_suppressed_back(front_rgb, is_pants=is_pants)
        back = np.clip(0.55 * supp_s + 0.45 * supp_f, 0.0, 1.0)
    else:
        back = _graphic_suppressed_back(front_rgb, is_pants=is_pants)

    h, w, _ = back.shape
    # Sample an interior outer band (12%..28% in from edge) so shadowed extreme rim doesn't darken seams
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

    # Feather back outer 30% bands toward fr_sm/fl_sm while retaining micro-grain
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

    # Feather outer 15% of front panel toward the exact same fl_sm/fr_sm seam targets
    # (keeps central 70% chest graphics & inner leg wash intact while erasing side seams)
    wf_l = 0.85 * (np.clip(1.0 - u_ramp / 0.15, 0.0, 1.0) ** 1.3)
    wf_r = 0.85 * (np.clip((u_ramp - 0.85) / 0.15, 0.0, 1.0) ** 1.3)
    grain_f = np.clip(front_rgb - back_row, -0.04, 0.04)
    front_out = (
        front_rgb * (1.0 - wf_l[None, :, None] - wf_r[None, :, None])
        + (fl_sm[:, None, :] + grain_f) * wf_l[None, :, None]
        + (fr_sm[:, None, :] + grain_f) * wf_r[None, :, None]
    )
    return np.clip(front_out, 0.0, 1.0), np.clip(back_out, 0.0, 1.0)


def build_pbr_garment_material(
    name: str,
    hex_color: str,
    roughness: float,
    specular: float = 0.14,
    tex_path: str | None = None,
    side_tex_path: str | None = None,
    is_pants: bool = False,
    preferred_look: str = "perfect_fit",
    wear_style: str = "casual",
    cut: str = "straight",
    wash_type: str = "",
):
    mat = make_material(name, hex_color, roughness, specular=specular)
    try:
        import numpy as np
    except Exception:
        return mat

    size = 2048
    half = size // 2
    s = float(size) / 1024.0
    atlas = np.empty((size, size, 4), dtype=np.float32)
    atlas[:, :, 3] = 1.0
    h_map = np.zeros((size, size), dtype=np.float32)
    seam_accum = np.zeros((size, size), dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rng = np.random.default_rng(42 if is_pants else 17)
    micro_grain = rng.uniform(-0.018, 0.018, (size, size)).astype(np.float32)

    if is_pants:
        weave = 0.5 + 0.5 * np.sin((2.0 * math.pi / (6.0 * s)) * (xx + yy))
        warp = 0.5 + 0.5 * np.sin((2.0 * math.pi / (3.0 * s)) * xx)
        h_map += 0.16 * weave + 0.06 * warp
    else:
        knit = 0.5 + 0.5 * np.sin((2.0 * math.pi / (5.0 * s)) * xx) * np.sin((2.0 * math.pi / (5.0 * s)) * yy)
        h_map += 0.08 * knit

    front_rgb = _load_rgb_array(tex_path, half, size)
    if front_rgb is not None:
        side_rgb = _load_rgb_array(side_tex_path, half, size)
        front_matched, back_matched = _seamless_back_panel(front_rgb, side_rgb, is_pants=is_pants)
        atlas[:, :half, :3] = front_matched
        atlas[:, half:, :3] = back_matched
    else:
        rgb = hex_to_rgb(hex_color)
        shade = np.clip(0.88 + (0.09 * weave if is_pants else 0.05 * knit) + micro_grain, 0.78, 1.02)
        if is_pants:
            raw_looks = ",".join(filter(None, [str(preferred_look or ""), str(wash_type or "")])).lower()
            look_tokens = {t.strip() for t in raw_looks.split(",") if t.strip()}
            if look_tokens & {"dark_wash", "raw_denim"}:
                shade = shade * 0.85
            if look_tokens & {"light_wash", "bleach_wash", "snow_wash", "acid_wash"}:
                shade = np.clip(shade * 1.16 + 0.08, 0.0, 1.18)
                if look_tokens & {"acid_wash", "snow_wash"}:
                    mottle = 0.5 + 0.5 * np.sin((xx / s) * 0.045 + 0.7 * np.cos((yy / s) * 0.04)) * np.cos((yy / s) * 0.055)
                    shade = np.clip(shade + 0.10 * (mottle - 0.5), 0.78, 1.28)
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
                fade += 0.14 * (left_thigh + right_thigh)
            if look_tokens & {"vintage", "vintage_wash", "distressed", "sandblasting", "bleach_wash"}:
                strength = 0.28 if (look_tokens & {"sandblasting", "distressed", "bleach_wash"}) else 0.24
                fade += strength * (left_thigh + right_thigh)
            if look_tokens & {"vintage", "vintage_wash", "distressed", "whiskering"}:
                w_strength = 0.16 if "whiskering" in look_tokens else 0.10
                fade += w_strength * whiskers
            if "distressed" in look_tokens:
                fade += 0.10 * (left_thigh + right_thigh)
                abra = np.exp(-(((fy - 0.58) / 0.008) ** 2)) * np.exp(-(((fx - 0.28) / 0.09) ** 2))
                abra += np.exp(-(((fy - 0.49) / 0.008) ** 2)) * np.exp(-(((fx - 0.72) / 0.09) ** 2))
                fade += 0.22 * abra
                h_map[:, :half] -= 0.45 * abra
            if float(fade.max()) > 0.0:
                shade[:, :half] = np.clip(shade[:, :half] + fade, 0.75, 1.32)

        for c in range(3):
            atlas[:, :, c] = np.clip(rgb[c] * shade, 0.0, 1.0)

    if is_pants:
        # Waistband seam across Front & Back (V ~ 0.93)
        wb = np.exp(-(((yy - 950.0 * s) / (3.5 * s)) ** 2))
        h_map += 0.55 * wb
        seam_accum = np.maximum(seam_accum, wb)
        # Side outseams at panel edges
        for sc in (18.0 * s, 494.0 * s, 530.0 * s, 1006.0 * s):
            seam = np.exp(-(((xx - sc) / (2.2 * s)) ** 2))
            h_map += 0.45 * seam
            seam_accum = np.maximum(seam_accum, seam)
            atlas[:, :, :3] *= (1.0 - 0.08 * seam[:, :, None])
        # Front fly J-stitch ONLY on Front panel
        fly_vert = np.exp(-(((xx - 266.0 * s) / (2.0 * s)) ** 2)) * ((yy >= 795.0 * s) & (yy <= 948.0 * s)).astype(np.float32)
        fly_curve = np.exp(-(((np.hypot(xx - 252.0 * s, yy - 795.0 * s) - 14.0 * s) / (2.0 * s)) ** 2)) * (
            (yy >= 778.0 * s) & (yy <= 798.0 * s) & (xx >= 250.0 * s)
        ).astype(np.float32)
        fly = np.maximum(fly_vert, fly_curve)
        h_map += 0.50 * fly
        seam_accum = np.maximum(seam_accum, fly)
        # Back patch pockets ONLY on Back panel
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
            atlas[:, :, :3] *= (1.0 - 0.10 * pocket[:, :, None])
        # Hem stitch & optional cuffed hem for wear_style="fold" (covers PIL rows [-55:-20] at 2048px)
        hem_st = np.exp(-(((yy - 34.0 * s) / (2.5 * s)) ** 2))
        h_map += 0.50 * hem_st
        ws = str(wear_style or "").lower()
        if "fold" in ws or "cuff" in ws:
            cuff = (yy >= 16.0) & (yy <= 62.0 * s)
            atlas[cuff, :3] = np.clip(atlas[cuff, :3] * 0.72 + 0.24, 0.0, 1.0)
            h_map += 0.45 * np.exp(-(((yy - 62.0 * s) / (2.5 * s)) ** 2))

    diff_img = skin_pbr.pack_numpy_jpeg(f"{name}Tex", atlas, colorspace="sRGB")
    del atlas

    # Build Normal & ORM directly at 1024x1024 JPEG (4x less RAM/CPU, identical visual fidelity)
    h_1k = h_map[::2, ::2].copy()
    seam_1k = seam_accum[::2, ::2].copy()
    xx_1k = (xx[::2, ::2] * 0.5).astype(np.float32)
    yy_1k = (yy[::2, ::2] * 0.5).astype(np.float32)
    del h_map, seam_accum, xx, yy
    orm_1k = garment_builder.add_wrinkles_and_orm(1024, is_pants, h_1k, xx_1k, yy_1k, seam_mask=seam_1k)
    del seam_1k, xx_1k, yy_1k
    dx = np.roll(h_1k, -1, axis=1) - np.roll(h_1k, 1, axis=1)
    dy = np.roll(h_1k, -1, axis=0) - np.roll(h_1k, 1, axis=0)
    strength = 1.40 if is_pants else 0.85
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(h_1k)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nmap = np.empty((1024, 1024, 4), dtype=np.float32)
    nmap[:, :, 0] = 0.5 + 0.5 * (nx * inv_len)
    nmap[:, :, 1] = 0.5 + 0.5 * (ny * inv_len)
    nmap[:, :, 2] = 0.5 + 0.5 * (nz * inv_len)
    nmap[:, :, 3] = 1.0
    norm_img = skin_pbr.pack_numpy_jpeg(f"{name}Norm", nmap, colorspace="Non-Color")
    orm_img = skin_pbr.pack_numpy_jpeg(f"{name}ORM", orm_1k, colorspace="Non-Color")
    del h_1k, nmap, orm_1k

    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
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
    skin_pbr._connect_gltf_occlusion(nt, sep.outputs["Red"])
    return mat


def _find_asset_textures(asset_path: Path):
    parent = asset_path.parent
    stem = asset_path.stem.lower()
    pngs = sorted(p for p in parent.glob("*.png") if "thumb" not in p.stem.lower())
    diff = None
    norm = None
    skip_tokens = ("norm", "_nrm", "spec", "bump", "rough", "_ao", "ambient", "mask")
    for p in pngs:
        low = p.stem.lower()
        if "norm" in low or low.endswith("_nrm"):
            if norm is None or stem in low:
                norm = p
            continue
        if any(tok in low for tok in skip_tokens):
            continue
        if "diff" in low or stem in low or diff is None:
            diff = p
    return diff, norm


def _bleed_alpha_rgb(rgb, alpha):
    """Fill transparent pixels with nearest opaque strand color to eliminate white alpha-clip fringes."""
    import numpy as np

    opaque = alpha > 0.35
    if np.all(opaque) or not np.any(opaque):
        return rgb
    out = rgb.copy()
    mean_col = out[opaque].mean(axis=0)
    out[~opaque] = mean_col
    # Propagate edge colors outward 6px so mipmaps and bilinear filtering never sample white halos
    filled = opaque.copy()
    for _ in range(6):
        acc = np.zeros_like(out)
        cnt = np.zeros(alpha.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sh_o = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            sh_m = np.roll(np.roll(filled, dy, axis=0), dx, axis=1).astype(np.float32)
            acc += sh_o * sh_m[:, :, None]
            cnt += sh_m
        grow = (~filled) & (cnt > 0.0)
        if not np.any(grow):
            break
        out[grow] = acc[grow] / cnt[grow, None]
        filled |= grow
    return out


def _connect_orm_texture(nt, bsdf, orm_img) -> None:
    otex = nt.nodes.new("ShaderNodeTexImage")
    otex.image = orm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(otex.outputs["Color"], sep.inputs["Color"])
    if "Roughness" in bsdf.inputs:
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    try:
        ng = bpy.data.node_groups.get("glTF Material Output")
        if ng is None:
            ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        grp = nt.nodes.new("ShaderNodeGroup")
        grp.node_tree = ng
        if "Occlusion" in grp.inputs:
            nt.links.new(sep.outputs["Red"], grp.inputs["Occlusion"])
    except Exception:
        pass


def _add_hair_scalp_core(human, hair_obj, hair_hex: str):
    """Add recessed hair-colored opaque scalp-volume inner cap (alphaMode='OPAQUE') strictly on scalp vertices."""
    from mathutils.bvhtree import BVHTree

    if human is None or hair_obj is None:
        return None
    deps = bpy.context.evaluated_depsgraph_get()
    try:
        hair_bvh = BVHTree.FromObject(hair_obj, deps)
    except Exception:
        return None

    h_pts = [human.matrix_world @ v.co for v in human.data.vertices]
    if not h_pts:
        return None
    z0 = min(p.z for p in h_pts)
    z1 = max(p.z for p in h_pts)
    height = max(1e-4, z1 - z0)
    front_scalp_z = z0 + 0.942 * height
    back_scalp_z = z0 + 0.905 * height

    scalp_ids = set(_verts_in_group(human, ["scalp"]))
    head_ys = [p.y for p in h_pts if p.z >= back_scalp_z]
    head_cy = (sum(head_ys) / len(head_ys)) if head_ys else 0.0

    src_mesh = human.data
    keep_faces = []
    for poly in src_mesh.polygons:
        if scalp_ids and not all(idx in scalp_ids for idx in poly.vertices):
            continue
        c = human.matrix_world @ poly.center
        min_z = front_scalp_z if c.y < head_cy else back_scalp_z
        if c.z < min_z:
            continue
        loc, _nrm, _idx, dist = hair_bvh.find_nearest(c, 0.032)
        if loc is not None and dist <= 0.032:
            keep_faces.append(poly.index)
    if len(keep_faces) < 12:
        return None

    bm = bmesh.new()
    bm.from_mesh(src_mesh)
    bm.faces.ensure_lookup_table()
    keep_set = set(keep_faces)
    dead = [f for f in bm.faces if f.index not in keep_set]
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")
    dead_v = [v for v in bm.verts if not v.link_faces]
    if dead_v:
        bmesh.ops.delete(bm, geom=dead_v, context="VERTS")
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    boundary = [v for v in bm.verts if any(e.is_boundary for e in v.link_edges)]
    if boundary and len(bm.verts) > 0:
        cy = sum(v.co.y for v in bm.verts) / len(bm.verts)
        front_edge = [v for v in boundary if v.co.y < cy - 0.004]
        if front_edge:
            front_co = [v.co.copy() for v in front_edge]
            kill = []
            for v in bm.verts:
                nearest = min((v.co - p).length for p in front_co)
                if nearest <= 0.005:
                    kill.append(v)
            if kill and len(kill) < len(bm.verts) - 12:
                bmesh.ops.delete(bm, geom=kill, context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * 0.0014

    core_mesh = bpy.data.meshes.new("MPFBHairCoreMesh")
    bm.to_mesh(core_mesh)
    bm.free()
    core_obj = bpy.data.objects.new("MPFBHairCore", core_mesh)
    core_obj.matrix_world = human.matrix_world.copy()
    bpy.context.scene.collection.objects.link(core_obj)
    for poly in core_obj.data.polygons:
        poly.use_smooth = True

    r, g, b = hex_to_rgb(hair_hex, fallback=(0.18, 0.14, 0.11))
    # Darken inner scalp core by ~32% so card roots never expose bright scalp gaps
    core_hex = "#{:02x}{:02x}{:02x}".format(
        int(clamp(r * 0.68, 0.0, 1.0) * 255),
        int(clamp(g * 0.68, 0.0, 1.0) * 255),
        int(clamp(b * 0.68, 0.0, 1.0) * 255),
    )
    core_mat = make_material("MPFBHairCore", core_hex, 0.80, specular=0.05)
    assign_material(core_obj, core_mat)
    return core_obj


def _make_textured_hair_material(hair_path: Path, hair_hex: str):
    """CPU Opaque-Core + Kajiya-Kay Highlight Ribbon hair material (1024px, alphaMode='MASK').

    Fine card edges need a low-but-nonzero alpha cutoff. The old cutoff removed
    authored wisps and made several styles read as a single solid cap in GLB viewers.
    """
    mat = make_material("MPFBHair", hair_hex, 0.52, specular=0.12)
    diff_path, norm_path = _find_asset_textures(hair_path)
    if diff_path is None:
        return mat
    try:
        import numpy as np
    except Exception:
        return mat
    try:
        src = bpy.data.images.load(str(diff_path))
        cap_image(src, 1024)
        w, h = int(src.size[0]), int(src.size[1])
        ch = int(src.channels)
        px = np.array(src.pixels[:], dtype=np.float32).reshape(h, w, ch)
        bpy.data.images.remove(src)

        rgb = px[:, :, :3]
        alpha = px[:, :, 3] if ch >= 4 else np.ones((h, w), dtype=np.float32)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        mean_lum = max(0.15, float(lum[alpha > 0.1].mean()) if np.any(alpha > 0.1) else float(lum.mean()))
        rel_lum = np.clip(lum / mean_lum, 0.30, 1.75)

        u = (np.arange(w, dtype=np.float32)[None, :] + 0.5) / float(w)
        v = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / float(h)

        # Multi-tone strand variation (+-7%) + root darkening (-18%) + Kajiya-Kay vertical sheen ribbon
        strand_wave = (
            0.045 * np.sin(2.0 * math.pi * 92.0 * u + 0.85 * np.sin(2.0 * math.pi * 9.0 * v))
            + 0.025 * np.sin(2.0 * math.pi * 214.0 * u + 1.4 * np.cos(2.0 * math.pi * 14.0 * v))
        )
        strand_var = np.clip(1.0 + strand_wave, 0.93, 1.07)
        root_t = np.clip((v - 0.58) / 0.42, 0.0, 1.0)
        root_dark = 1.0 - 0.18 * (root_t ** 1.15)
        sheen_band = np.exp(-((v - 0.62) / 0.14) ** 2) * (0.72 + 0.28 * np.clip(0.5 + strand_wave * 8.0, 0.0, 1.0))

        target_rgb = hex_to_rgb(hair_hex)
        hair_luma = 0.299 * target_rgb[0] + 0.587 * target_rgb[1] + 0.114 * target_rgb[2]
        sheen_gain = min(0.10, 0.03 + 0.05 * min(1.0, hair_luma * 2.2))

        out = np.empty((h, w, 4), dtype=np.float32)
        for c in range(3):
            base_c = target_rgb[c] * rel_lum * strand_var * root_dark
            out[:, :, c] = np.clip(base_c + sheen_gain * sheen_band * target_rgb[c], 0.0, 1.0)
        out[:, :, :3] = _bleed_alpha_rgb(out[:, :, :3], alpha)
        out[:, :, 3] = alpha

        if float(alpha.min()) < 0.98:
            diff_img = _pack_numpy_image("MPFBHairTex", out, colorspace="sRGB")
        else:
            diff_img = _pack_numpy_jpeg("MPFBHairTex", out, colorspace="sRGB", quality=86)

        nt = mat.node_tree
        bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = diff_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if float(alpha.min()) < 0.98 and "Alpha" in bsdf.inputs:
            math_n = nt.nodes.new("ShaderNodeMath")
            math_n.operation = "GREATER_THAN"
            # Keep MASK (rather than BLEND) for deterministic WebGL sorting while
            # retaining the fine strands at the edge of the cards.
            math_n.inputs[1].default_value = 0.10
            nt.links.new(tex.outputs["Alpha"], math_n.inputs[0])
            nt.links.new(math_n.outputs["Value"], bsdf.inputs["Alpha"])
            try:
                mat.blend_method = "CLIP"
                mat.alpha_threshold = 0.10
            except Exception:
                pass

        # Strand-flow normal map (1024px JPEG Non-Color)
        strand_h = 0.5 * strand_wave + 0.015 * np.sin(2.0 * math.pi * 160.0 * u)
        du = np.roll(strand_h, -1, axis=1) - np.roll(strand_h, 1, axis=1)
        dv = np.roll(strand_h, -1, axis=0) - np.roll(strand_h, 1, axis=0)
        snx = -du * 2.4
        sny = -dv * 0.7
        if norm_path is not None and norm_path.is_file():
            nsrc = bpy.data.images.load(str(norm_path))
            cap_image(nsrc, 1024)
            nw, nh = int(nsrc.size[0]), int(nsrc.size[1])
            nch = int(nsrc.channels)
            npx = np.array(nsrc.pixels[:], dtype=np.float32).reshape(nh, nw, nch)[:, :, :3].copy()
            bpy.data.images.remove(nsrc)
            if (nh, nw) == (h, w):
                npx[:, :, 0] = np.clip(npx[:, :, 0] + snx * 0.35, 0.0, 1.0)
                npx[:, :, 1] = np.clip(npx[:, :, 1] + sny * 0.35, 0.0, 1.0)
        else:
            inv_l = 1.0 / np.sqrt(snx * snx + sny * sny + 1.0)
            npx = np.stack([0.5 + 0.5 * snx * inv_l, 0.5 + 0.5 * sny * inv_l, 0.5 + 0.5 * inv_l], axis=-1)
        nimg = _pack_numpy_jpeg("MPFBHairNorm", npx, colorspace="Non-Color", quality=86)
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = nimg
        nnode = nt.nodes.new("ShaderNodeNormalMap")
        nnode.inputs["Strength"].default_value = 0.72
        nt.links.new(ntex.outputs["Color"], nnode.inputs["Color"])
        if "Normal" in bsdf.inputs:
            nt.links.new(nnode.outputs["Normal"], bsdf.inputs["Normal"])

        # Hair ORM: R = root-to-tip AO, G = roughness variation (0.34-0.56), B = 0
        orm = np.zeros((h, w, 3), dtype=np.float32)
        orm[:, :, 0] = np.clip(1.0 - 0.24 * (root_t ** 1.15), 0.72, 1.0)
        rough_map = 0.58 - 0.06 * sheen_band + 0.03 * (strand_var - 1.0) / 0.07
        orm[:, :, 1] = np.clip(rough_map, 0.48, 0.68)
        orm_img = _pack_numpy_jpeg("MPFBHairORM", orm, colorspace="Non-Color", quality=86)
        _connect_orm_texture(nt, bsdf, orm_img)
    except Exception:
        pass
    return mat


def _apply_clean_footwear_uvs(shoes) -> None:
    """Assign seam-free normalized height (v) and front-to-back (u) UVs per shoe."""
    if shoes is None or not shoes.data.vertices or not shoes.data.polygons:
        return
    mw = shoes.matrix_world
    world = [mw @ v.co for v in shoes.data.vertices]
    zs = [p.z for p in world]
    xs = [p.x for p in world]
    z0, z1 = min(zs), max(zs)
    shoe_h = max(0.05, z1 - z0)
    mid_x = 0.5 * (min(xs) + max(xs))

    centers = {}
    for sign in (-1, 1):
        pts = [p for p in world if (p.x >= mid_x if sign > 0 else p.x < mid_x)]
        if pts:
            centers[sign] = (
                sum(p.x for p in pts) / len(pts),
                sum(p.y for p in pts) / len(pts),
            )
    if not centers:
        return

    uv_layer = shoes.data.uv_layers.active or shoes.data.uv_layers.new(name="UVMap")
    uv_data = uv_layer.data
    for poly in shoes.data.polygons:
        for li in poly.loop_indices:
            vi = shoes.data.loops[li].vertex_index
            p = world[vi]
            sign = 1 if p.x >= mid_x else -1
            cx, cy = centers.get(sign) or next(iter(centers.values()))
            # Avatar faces -Y: theta=0 is center front (toe/instep), pi is back heel
            theta = abs(math.atan2(p.x - cx, -(p.y - cy)))
            u = max(0.02, min(0.98, theta / math.pi))
            v = max(0.01, min(0.99, (p.z - z0) / shoe_h))
            uv_data[li].uv = (u, v)


def _make_textured_footwear_material(
    shoe_path: Path,
    shoe_hex: str | None,
    shoe_key: str = "sneakers_low",
    assets_dir: Path | None = None,
    shoes_obj=None,
):
    """Dual-zone PBR footwear material (upper leather/canvas vs clean horizontal outsole + welt AO, JPEG Q=86)."""
    if shoes_obj is not None:
        _apply_clean_footwear_uvs(shoes_obj)
    specs = {
        "sneakers_low": ("canvas_sneaker", 0.165, 0.78, (0.91, 0.90, 0.88), 0.70, 0.18),
        "boots_ankle": ("leather_shoe", 0.105, 0.42, (0.14, 0.12, 0.11), 0.68, 0.34),
        "loafers_dress": ("leather_shoe", 0.155, 0.35, (0.16, 0.13, 0.11), 0.62, 0.42),
        "heels": ("leather_shoe", 0.120, 0.30, (0.15, 0.12, 0.12), 0.55, 0.48),
        "sandals_flats": ("leather_shoe", 0.200, 0.46, (0.36, 0.26, 0.18), 0.66, 0.28),
    }
    preset, sole_v_max, upper_rough, sole_rgb, sole_rough, spec_lvl = specs.get(
        shoe_key, specs["sneakers_low"]
    )
    mat = make_material("MPFBFootwear", shoe_hex or "#adb0b1", upper_rough, specular=spec_lvl)
    try:
        import numpy as np

        nt = mat.node_tree
        bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
        size = 512
        diff_path, norm_path = _find_asset_textures(shoe_path)

        v_grid = (np.arange(size, dtype=np.float32)[:, None] + 0.5) / float(size)
        u_grid = (np.arange(size, dtype=np.float32)[None, :] + 0.5) / float(size)
        sole_mask = np.clip((sole_v_max + 0.008 - v_grid) / 0.016, 0.0, 1.0)
        welt_band = np.exp(-((v_grid - sole_v_max) / 0.012) ** 2)
        stitch_pulse = 0.5 + 0.5 * np.cos(2.0 * math.pi * 48.0 * u_grid)
        stitch_ao = 1.0 - 0.28 * welt_band * (0.55 + 0.45 * stitch_pulse)

        # Load cached fabric normal/roughness if available
        cache_fab = (assets_dir / "cache" / "fabrics") if assets_dir else (shoe_path.parents[2] / "cache" / "fabrics")
        c_norm = _load_rgb_array(cache_fab / f"{preset}_normal_512.jpg", size, size)
        c_rough = _load_rgb_array(cache_fab / f"{preset}_roughness_512.jpg", size, size)

        if diff_path is not None:
            px = _load_rgb_array(diff_path, size, size)
        else:
            px = None

        target_rgb = np.array(
            hex_to_rgb(shoe_hex or ("#e6e6e4" if preset == "canvas_sneaker" else "#2b211c")),
            dtype=np.float32,
        ).reshape(1, 1, 3)

        if px is not None:
            lum = 0.299 * px[:, :, 0] + 0.587 * px[:, :, 1] + 0.114 * px[:, :, 2]
            mean_lum = max(0.18, float(lum.mean()))
            rel_lum = np.clip(lum / mean_lum, 0.32, 1.45)
            tinted = np.clip(target_rgb * rel_lum[:, :, None], 0.0, 1.0)
            upper_rgb = np.clip(0.25 * px + 0.75 * tinted, 0.0, 1.0)
        else:
            weave_shade = (
                0.96 + 0.04 * (c_rough[:, :, 0] - 0.5) * 3.5
                if c_rough is not None
                else 0.95 + 0.03 * np.sin(2.0 * math.pi * 64.0 * u_grid) * np.sin(2.0 * math.pi * 64.0 * v_grid)
            )
            upper_rgb = np.clip(target_rgb * weave_shade[:, :, None], 0.0, 1.0)
            # Subtle welt stitching along sole junction
            stitch_col = np.array([0.42, 0.34, 0.28] if shoe_key == "boots_ankle" else [0.82, 0.78, 0.72], dtype=np.float32).reshape(1, 1, 3)
            upper_rgb = np.clip(
                upper_rgb * (1.0 - 0.20 * welt_band[:, :, None] * stitch_pulse[:, :, None])
                + stitch_col * (0.20 * welt_band[:, :, None] * stitch_pulse[:, :, None]),
                0.0,
                1.0,
            )

        sole_arr = np.broadcast_to(np.array(sole_rgb, dtype=np.float32).reshape(1, 1, 3), (size, size, 3)).copy()
        tread = 0.94 + 0.06 * np.sin(2.0 * math.pi * 32.0 * u_grid)
        sole_arr = np.clip(sole_arr * tread[:, :, None], 0.0, 1.0)

        diff_out = np.clip(
            (upper_rgb * (1.0 - sole_mask[:, :, None]) + sole_arr * sole_mask[:, :, None])
            * stitch_ao[:, :, None],
            0.0,
            1.0,
        )
        if shoe_key == "boots_ankle":
            upper = v_grid > (sole_v_max + 0.015)
            grain = 0.97 + 0.03 * np.sin(2.0 * math.pi * 52.0 * u_grid) * np.sin(2.0 * math.pi * 34.0 * v_grid)
            diff_out[:, :, :3] = np.clip(diff_out[:, :, :3] * np.where(upper, grain, 1.0)[:, :, None], 0.0, 1.0)
            collar = np.exp(-((v_grid - 0.94) / 0.015) ** 2)
            diff_out[:, :, :3] = np.clip(diff_out[:, :, :3] * (1.0 - 0.22 * collar[:, :, None]), 0.0, 1.0)
        elif shoe_key == "sneakers_low":
            upper = v_grid > (sole_v_max + 0.015)
            grain = 0.965 + 0.035 * np.sin(2.0 * math.pi * 46.0 * u_grid) * np.sin(2.0 * math.pi * 28.0 * v_grid)
            diff_out[:, :, :3] = np.clip(diff_out[:, :, :3] * np.where(upper, grain, 1.0)[:, :, None], 0.0, 1.0)
            # Subtle tongue & front laces strictly along front center (u near 0.0..0.16)
            front = np.exp(-((u_grid / 0.14) ** 2))
            tongue = upper & (u_grid < 0.16) & (v_grid > 0.34) & (v_grid < 0.88)
            diff_out[tongue, :3] = np.clip(diff_out[tongue, :3] * 0.93 + 0.02, 0.0, 1.0)
            collar = np.exp(-((v_grid - 0.91) / 0.016) ** 2)
            diff_out[:, :, :3] = np.clip(diff_out[:, :, :3] * (1.0 - 0.25 * collar[:, :, None]), 0.0, 1.0)
            lace = np.zeros((size, size), dtype=np.float32)
            for lv in np.linspace(0.42, 0.78, 4):
                lace += np.exp(-((v_grid - lv) / 0.010) ** 2) * front
            lace_m = np.clip(lace, 0.0, 1.0)
            lace_col = np.array([0.88, 0.87, 0.85], dtype=np.float32) if float(target_rgb.mean()) > 0.45 else np.array([0.22, 0.21, 0.20], dtype=np.float32)
            diff_out[:, :, :3] = np.clip(diff_out[:, :, :3] * (1.0 - 0.45 * lace_m[:, :, None]) + lace_col * (0.45 * lace_m[:, :, None]), 0.0, 1.0)
        diff_img = _pack_numpy_jpeg(f"MPFBFootwear_{shoe_key}", diff_out, colorspace="sRGB", quality=86)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = diff_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

        if norm_path is not None and norm_path.is_file():
            npx = _load_rgb_array(norm_path, size, size)
        else:
            npx = c_norm
        if npx is None:
            npx = np.full((size, size, 3), [0.5, 0.5, 1.0], dtype=np.float32)
        nimg = _pack_numpy_jpeg(f"MPFBFootwearNorm_{shoe_key}", npx, colorspace="Non-Color", quality=86)
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = nimg
        nnode = nt.nodes.new("ShaderNodeNormalMap")
        nnode.inputs["Strength"].default_value = 0.70
        nt.links.new(ntex.outputs["Color"], nnode.inputs["Color"])
        if "Normal" in bsdf.inputs:
            nt.links.new(nnode.outputs["Normal"], bsdf.inputs["Normal"])

        orm = np.zeros((size, size, 3), dtype=np.float32)
        orm[:, :, 0] = np.clip(stitch_ao, 0.58, 1.0)
        base_r_map = (
            np.clip(upper_rough + (c_rough[:, :, 0] - float(c_rough[:, :, 0].mean())) * 0.65, 0.18, 0.94)
            if c_rough is not None
            else np.full((size, size), upper_rough, dtype=np.float32)
        )
        orm[:, :, 1] = np.clip(base_r_map * (1.0 - sole_mask) + sole_rough * sole_mask, 0.18, 0.95)
        orm_img = _pack_numpy_jpeg(f"MPFBFootwearORM_{shoe_key}", orm, colorspace="Non-Color", quality=86)
        _connect_orm_texture(nt, bsdf, orm_img)
    except Exception:
        pass
    return mat


def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def bake_world(obj):
    matrix = obj.matrix_world.copy()
    for vert in obj.data.vertices:
        vert.co = matrix @ vert.co
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()


def meshes():
    return [obj for obj in bpy.data.objects if obj.type == "MESH"]


def parse_mhclo(path: Path):
    obj_file = None
    tags = {}
    pins = []
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "obj_file" and len(words) > 1:
            obj_file = (path.parent / words[1]).resolve()
        elif words[0] == "tag" and len(words) > 1:
            key, _, val = words[1].partition(":")
            key = key.lower()
            if key == "pin":
                bits = val.split(",")
                pins.append((int(float(bits[0])), float(bits[1]), float(bits[2]), float(bits[3])))
            else:
                tags[key] = val
    if obj_file is None:
        raise FileNotFoundError(f"mhclo has no obj_file: {path}")
    return obj_file, tags, pins


def import_obj(path: Path):
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    kwargs = {
        "filepath": str(path),
        "use_split_objects": False,
        "use_split_groups": False,
    }
    try:
        bpy.ops.wm.obj_import(forward_axis="NEGATIVE_Y", up_axis="Z", **kwargs)
    except Exception:
        bpy.ops.wm.obj_import(**kwargs)
    bpy.context.view_layer.update()
    selected = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not selected:
        selected = meshes()
    if not selected:
        raise RuntimeError(f"OBJ import produced no mesh: {path}")
    obj = selected[-1]
    for poly in obj.data.polygons:
        poly.use_smooth = True
    bake_world(obj)
    return obj


def recover_axes(obj, pins):
    """Put a shell back into Blender Z-up / -Y-forward if the OBJ importer swapped axes."""
    if len(pins) < 3:
        return
    coords = [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]
    best_err = 1e9
    best = None
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            err = 0.0
            valid = True
            for idx, x, y, z in pins:
                if idx < 0 or idx >= len(coords):
                    valid = False
                    break
                src = coords[idx]
                err += (
                    (signs[0] * src[perm[0]] - x) ** 2
                    + (signs[1] * src[perm[1]] - y) ** 2
                    + (signs[2] * src[perm[2]] - z) ** 2
                )
            if valid and err < best_err:
                best_err = err
                best = (perm, signs)
    if best is None or best_err > 1e-3:
        return
    perm, signs = best
    if best_err < 1e-12 and perm == (0, 1, 2) and signs == (1.0, 1.0, 1.0):
        return
    for vert, src in zip(obj.data.vertices, coords):
        vert.co.x = signs[0] * src[perm[0]]
        vert.co.y = signs[1] * src[perm[1]]
        vert.co.z = signs[2] * src[perm[2]]
    obj.data.update()


def _spans(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), min(zs), max(zs))


def _clusters(group):
    if len(group) < 4:
        return 1
    arr = sorted(p[0] for p in group)
    return 1 + sum(1 for i in range(len(arr) - 1) if arr[i + 1] - arr[i] > 0.06)


def _upright_score(pts):
    # ponytail: adult MPFB basemesh is taller than it is wide. A non-human mesh needs a real skeleton.
    sx, sy, sz, zmin, zmax = _spans(pts)
    if sz < sx or sz < sy:
        return -1e6
    height = max(1e-6, zmax - zmin)
    top = [p for p in pts if p[2] > zmax - 0.08 * height]
    bot = [p for p in pts if p[2] < zmin + 0.08 * height]
    return (_clusters(bot) - _clusters(top)) + (2.0 if sx > sy else 0.0) + sz


def _nose_is_plus_y(pts):
    _sx, _sy, _sz, zmin, zmax = _spans(pts)
    height = max(1e-6, zmax - zmin)
    # Foot toes extend ~3x further forward than heels relative to ankles (invariant to face morphs)
    feet = [p for p in pts if p[2] < zmin + 0.05 * height]
    ankles = [p for p in pts if zmin + 0.07 * height <= p[2] <= zmin + 0.12 * height]
    if len(feet) >= 6 and len(ankles) >= 4:
        cy = sum(p[1] for p in ankles) / len(ankles)
        neg_reach = cy - min(p[1] for p in feet)
        pos_reach = max(p[1] for p in feet) - cy
        return pos_reach > neg_reach * 1.15
    band = [
        p
        for p in pts
        if zmin + 0.84 * height < p[2] < zmin + 0.94 * height and abs(p[0]) < 0.055
    ]
    if len(band) < 6:
        return False
    neg = min(band, key=lambda p: p[1])
    pos = max(band, key=lambda p: p[1])
    return pos[2] > neg[2]


def _orient_map(coords):
    sample = coords[::8] or coords
    best = None
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            pts = [
                (signs[0] * p[perm[0]], signs[1] * p[perm[1]], signs[2] * p[perm[2]])
                for p in sample
            ]
            score = _upright_score(pts)
            if best is None or score > best[0]:
                best = (score, perm, signs)
    _score, perm, signs = best

    def mapped(point):
        x = signs[0] * point[perm[0]]
        y = signs[1] * point[perm[1]]
        z = signs[2] * point[perm[2]]
        return (x, y, z)

    probe = [mapped(p) for p in sample]
    flip = _nose_is_plus_y(probe)

    def apply_point(point):
        x, y, z = mapped(point)
        if flip:
            x, y = -x, -y
        return x, y, z

    return apply_point


def orient_body(obj):
    coords = [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]
    apply_point = _orient_map(coords)
    posed = [apply_point(p) for p in coords]
    z0 = min(p[2] for p in posed)
    cx = 0.5 * (min(p[0] for p in posed) + max(p[0] for p in posed))
    cy = 0.5 * (min(p[1] for p in posed) + max(p[1] for p in posed))
    for vert, p in zip(obj.data.vertices, posed):
        vert.co.x = p[0] - cx
        vert.co.y = p[1] - cy
        vert.co.z = p[2] - z0
    obj.data.update()


def orient_all_meshes(anchor):
    coords = [(v.co.x, v.co.y, v.co.z) for v in anchor.data.vertices]
    apply_point = _orient_map(coords)
    posed = [apply_point(p) for p in coords]
    z0 = min(p[2] for p in posed)
    cx = 0.5 * (min(p[0] for p in posed) + max(p[0] for p in posed))
    cy = 0.5 * (min(p[1] for p in posed) + max(p[1] for p in posed))
    for obj in meshes():
        for vert in obj.data.vertices:
            x, y, z = apply_point((vert.co.x, vert.co.y, vert.co.z))
            vert.co.x = x - cx
            vert.co.y = y - cy
            vert.co.z = z - z0
        obj.data.update()


def bake_shape_keys(obj):
    if obj.data.shape_keys is None:
        return
    baked = obj.shape_key_add(name="__bake", from_mix=True)
    coords = [baked.data[i].co.copy() for i in range(len(obj.data.vertices))]
    while obj.data.shape_keys:
        obj.shape_key_remove(obj.data.shape_keys.key_blocks[0])
    for vert, co in zip(obj.data.vertices, coords):
        vert.co = co
    obj.data.update()


def _verts_in_group(obj, names):
    found = []
    for name in names:
        group = obj.vertex_groups.get(name)
        if group is None:
            continue
        idx = group.index
        ids = []
        for vert in obj.data.vertices:
            for ref in vert.groups:
                if ref.group == idx and ref.weight > 0.4:
                    ids.append(vert.index)
                    break
        if ids:
            found.extend(ids)
    return found


def ensure_object_mode():
    try:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass


def subdivide_skin(obj) -> None:
    """One Catmull-Clark level. The MakeHuman cage is built to be shown this way."""
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="SkinSubsurf", type="SUBSURF")
    mod.levels = 1
    mod.render_levels = 1
    if hasattr(mod, "boundary_smooth"):
        try:
            mod.boundary_smooth = "PRESERVE_CORNERS"
        except Exception:
            pass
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


def drop_helpers(obj):
    ensure_object_mode()
    if obj.data.shape_keys is not None:
        coords = [(vert.co.x, vert.co.y, vert.co.z) for vert in obj.data.vertices]
        while obj.data.shape_keys:
            obj.shape_key_remove(obj.data.shape_keys.key_blocks[-1])
        for vert, co in zip(obj.data.vertices, coords):
            vert.co.x, vert.co.y, vert.co.z = co
        obj.data.update()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    before = len(obj.data.vertices)
    applied = False
    for mod in list(obj.modifiers):
        if mod.type != "MASK":
            continue
        try:
            with bpy.context.temp_override(
                active_object=obj,
                object=obj,
                selected_objects=[obj],
                selected_editable_objects=[obj],
            ):
                bpy.ops.object.modifier_apply(modifier=mod.name)
            applied = True
        except Exception:
            applied = False
            break
    if applied and len(obj.data.vertices) < before:
        return
    keep = set(_verts_in_group(obj, ["body"]))
    if len(keep) < 100:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    dead = [vert for vert in bm.verts if vert.index not in keep]
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def scale_height(obj, target_m):
    body_ids = _verts_in_group(obj, ["body"])
    zs = [obj.data.vertices[i].co.z for i in body_ids] if len(body_ids) >= 100 else [v.co.z for v in obj.data.vertices]
    z0, z1 = min(zs), max(zs)
    height = z1 - z0
    if height < 1e-4:
        return
    factor = target_m / height
    for vert in obj.data.vertices:
        vert.co.x *= factor
        vert.co.y *= factor
        vert.co.z = z0 + (vert.co.z - z0) * factor
    obj.data.update()


def apply_inseam(obj, inseam_cm, companions=(), *, preserve_height=False):
    if inseam_cm < 40:
        return 1.0
    fitted = (obj, *companions)
    zs = [v.co.z for mesh in fitted for v in mesh.data.vertices]
    z0 = min(zs)
    z1 = max(zs)
    height = z1 - z0
    crotch = z0 + 0.46 * height
    ankle = z0 + 0.06 * height
    current = (crotch - ankle) * 100.0
    if current < 1:
        return 1.0
    factor = clamp(inseam_cm / current, 0.90, 1.10)
    fitted_crotch = z0 + (crotch - z0) * factor if preserve_height else crotch
    upper_factor = (z1 - fitted_crotch) / (z1 - crotch)
    for mesh in fitted:
        for vert in mesh.data.vertices:
            if vert.co.z < crotch:
                vert.co.z = fitted_crotch + (vert.co.z - crotch) * factor
            elif preserve_height:
                vert.co.z = z1 + (vert.co.z - z1) * upper_factor
        mesh.data.update()
    return upper_factor


def _strip_arm_outliers(verts, min_torso_x=0.10, gap=0.030):
    pos = sorted(v.co.x for v in verts if v.co.x >= 0.0)
    neg = sorted(-v.co.x for v in verts if v.co.x < 0.0)
    x_max = 1e9
    for i in range(len(pos) - 1):
        if pos[i] >= min_torso_x and (pos[i + 1] - pos[i]) > gap:
            x_max = pos[i] + 0.005
            break
    x_min = -1e9
    for i in range(len(neg) - 1):
        if neg[i] >= min_torso_x and (neg[i + 1] - neg[i]) > gap:
            x_min = -(neg[i] + 0.005)
            break
    return [v for v in verts if x_min <= v.co.x <= x_max]


def _band_stats(verts, z0, z1, pred):
    picked = [v for v in verts if z0 <= v.co.z <= z1 and pred(v)]
    if len(picked) < 10:
        return None
    z_mid = 0.5 * (z0 + z1)
    thin_r = min(0.018, 0.35 * max(1e-4, z1 - z0))
    thin = [v for v in picked if abs(v.co.z - z_mid) <= thin_r]
    if len(thin) < 8:
        thin = picked
    xs_thin = [v.co.x for v in thin]
    if min(xs_thin) < -0.02 and max(xs_thin) > 0.02 and (max(xs_thin) - min(xs_thin)) > 0.24:
        filtered = _strip_arm_outliers(thin)
        if len(filtered) >= 8:
            thin = filtered
    cx = sum(v.co.x for v in thin) / len(thin)
    cy = sum(v.co.y for v in thin) / len(thin)
    hull = _convex_hull_2d([(round(v.co.x, 5), round(v.co.y, 5)) for v in thin])
    if len(hull) >= 3:
        circ = sum(
            math.hypot(hull[(i + 1) % len(hull)][0] - hull[i][0], hull[(i + 1) % len(hull)][1] - hull[i][1])
            for i in range(len(hull))
        )
    else:
        dx = sorted(abs(v.co.x - cx) for v in thin)
        dy = sorted(abs(v.co.y - cy) for v in thin)
        a = dx[int(len(dx) * 0.95)]
        b = dy[int(len(dy) * 0.95)]
        circ = math.pi * (3 * (a + b) - math.sqrt(max(1e-8, (3 * a + b) * (a + 3 * b))))
    return cx, cy, circ, picked


def _scale_around(verts, cx, cy, zc, sigma, factor, x_inner=None, x_outer=None, *, upper_fade=None):
    factor = clamp(factor, 0.88, 1.14)
    has_x_taper = (x_inner is not None and x_outer is not None and x_outer > x_inner)
    for vert in verts:
        weight = math.exp(-((vert.co.z - zc) ** 2) / (2 * sigma * sigma))
        if upper_fade is not None:
            start, end = upper_fade
            t = clamp((vert.co.z - start) / (end - start), 0.0, 1.0)
            weight *= 0.5 * (1.0 + math.cos(math.pi * t))
        if has_x_taper:
            ax = abs(vert.co.x - cx)
            if ax >= x_outer:
                continue
            if ax > x_inner:
                t = (ax - x_inner) / (x_outer - x_inner)
                weight *= 0.5 * (1.0 + math.cos(math.pi * t))
        scale = 1.0 + (factor - 1.0) * weight
        vert.co.x = cx + (vert.co.x - cx) * scale
        vert.co.y = cy + (vert.co.y - cy) * scale


def apply_girths(obj, measurements, morphs, *, excluded_arm_ids=(), passes=1):
    body_ids = set(_verts_in_group(obj, ["body"]))
    arm_ids = set(
        _verts_in_group(
            obj,
            ["l-upperarm", "r-upperarm", "l-lowerarm", "r-lowerarm", "l-hand", "r-hand", "l-arm", "r-arm"],
        )
    )
    arm_ids.update(excluded_arm_ids)
    verts = list(obj.data.vertices)
    measure_verts = [verts[i] for i in body_ids] if len(body_ids) >= 100 else verts
    if excluded_arm_ids:
        measure_verts = [vert for vert in measure_verts if vert.index not in arm_ids]
    z0 = min(v.co.z for v in measure_verts)
    height = max(v.co.z for v in measure_verts) - z0
    waist_z = z0 + 0.615 * height
    chest_z = z0 + 0.725 * height
    hip_z = z0 + 0.510 * height
    thigh_z = z0 + 0.40 * height
    h_scale = height / 1.70
    half = 0.28 * h_scale

    hip_cm = fnum(measurements, "hip_cm")
    targets = {
        "waist": (waist_z, 0.095, fnum(measurements, "waist_cm")),
        "hip": (hip_z, 0.105, hip_cm),
        "chest": (chest_z, 0.105, fnum(measurements, "chest_cm")),
    }
    for _ in range(passes):
        for zc, sigma, cm in targets.values():
            if cm < 30:
                continue
            stats = _band_stats(measure_verts, zc - 0.05, zc + 0.05, lambda v: abs(v.co.x) < half)
            if not stats:
                continue
            cx, cy, circ, sample = stats
            if circ < 1e-3 or abs(cm - circ * 100.0) < 0.5:
                continue
            torso_hw = max((abs(v.co.x - cx) for v in sample), default=0.18 * h_scale)
            torso_hw = clamp(torso_hw, 0.155 * h_scale, 0.215 * h_scale)
            x_inner = torso_hw + 0.005
            x_outer = x_inner + 0.055
            band = [
                v
                for v in verts
                if v.index not in arm_ids
                and abs(v.co.z - zc) <= 3.5 * sigma
                and abs(v.co.x - cx) < x_outer
            ]
            ratio = (cm / 100.0) / circ
            _scale_around(
                band, cx, cy, zc, sigma, ratio, x_inner=x_inner, x_outer=x_outer,
                upper_fade=(z0 + 0.76 * height, z0 + 0.84 * height),
            )
    thigh_cm = fnum(measurements, "thigh_cm")
    if hip_cm > 40 and thigh_cm > 0.65 * hip_cm:
        thigh_cm = 0.65 * hip_cm
    if thigh_cm >= 25:
        sigma_t = 0.085
        for side in (-1, 1):
            stats = _band_stats(
                measure_verts,
                thigh_z - 0.04,
                thigh_z + 0.04,
                lambda v, side=side: v.co.x * side > 0.03 and abs(v.co.x) < 0.26,
            )
            if not stats:
                continue
            cx, cy, circ, _band = stats
            if circ > 1e-3:
                band = [
                    v
                    for v in verts
                    if abs(v.co.z - thigh_z) <= 3.5 * sigma_t
                    and v.co.x * side > 0.02
                    and abs(v.co.x) < 0.26
                ]
                _scale_around(band, cx, cy, thigh_z, sigma_t, (thigh_cm / 100.0) / circ)
    obj.data.update()

    final_girths = {}
    for name, (zc, _sigma, _cm) in targets.items():
        stats = _band_stats(measure_verts, zc - 0.05, zc + 0.05, lambda v, half=half: abs(v.co.x) < half)
        if stats:
            final_girths[name] = stats[2] * 100.0
    print(
        "AVATAR_CHECK girths="
        + ",".join(f"{k}:{v:.1f}" for k, v in final_girths.items()),
        flush=True,
    )
    return final_girths


def apply_face_morphs(obj, morphs):
    zs = [v.co.z for v in obj.data.vertices]
    z0, z1 = min(zs), max(zs)
    height = max(1e-4, z1 - z0)
    head = [v for v in obj.data.vertices if v.co.z > z0 + 0.84 * height]
    if len(head) < 20:
        return
    cx = sum(v.co.x for v in head) / len(head)
    cy = sum(v.co.y for v in head) / len(head)
    cz = sum(v.co.z for v in head) / len(head)
    radii = sorted(math.sqrt((v.co.x - cx) ** 2 + (v.co.y - cy) ** 2 + (v.co.z - cz) ** 2) for v in head)
    hr = max(0.04, radii[len(radii) // 2])

    def m(name):
        return clamp(fnum(morphs, name, 0.0), -0.6, 0.6)

    face_width = m("face_width")
    jaw_width = m("jaw_width")
    chin_length = m("chin_length")
    nose_width = m("nose_width")
    nose_length = m("nose_length")
    eye_spacing = m("eye_spacing")
    lip_fullness = m("lip_fullness")
    cheek_fullness = m("cheek_fullness")
    if not any(
        abs(v) > 1e-6
        for v in (
            face_width,
            jaw_width,
            chin_length,
            nose_width,
            nose_length,
            eye_spacing,
            lip_fullness,
            cheek_fullness,
        )
    ):
        return
    for vert in head:
        dx = (vert.co.x - cx) / hr
        dy = (vert.co.y - cy) / hr
        dz = (vert.co.z - cz) / hr
        vert.co.x += (vert.co.x - cx) * 0.28 * face_width
        if dz < -0.1:
            vert.co.x += (vert.co.x - cx) * 0.32 * jaw_width * min(1.0, (-dz) / 0.5)
            vert.co.z += -0.045 * hr * chin_length * min(1.0, max(0.0, -dz))
        if abs(dx) < 0.28 and dy < -0.15 and abs(dz) < 0.4:
            vert.co.x += (vert.co.x - cx) * 0.45 * nose_width
            vert.co.y += -0.04 * hr * nose_length
        if 0.15 < abs(dx) < 0.75 and dy < 0.05 and abs(dz) < 0.3:
            vert.co.x += math.copysign(0.03 * hr, vert.co.x - cx) * eye_spacing
        if abs(dx) < 0.4 and dy < -0.1 and -0.75 < dz < -0.2:
            vert.co.y += -0.02 * hr * lip_fullness
            vert.co.z += (0.5 - abs(dz)) * 0.02 * hr * lip_fullness
        if 0.25 < abs(dx) < 0.9 and dy < 0.15 and abs(dz) < 0.45:
            vert.co.x += math.copysign(0.025 * hr, vert.co.x - cx) * cheek_fullness
            vert.co.y += -0.015 * hr * cheek_fullness
    obj.data.update()


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


class Body:
    def __init__(self, obj):
        self.obj = obj
        self.pts = [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]
        self.z0 = min(p[2] for p in self.pts)
        self.z1 = max(p[2] for p in self.pts)
        self.h = max(1e-4, self.z1 - self.z0)
        self.crotch = self._find_crotch()
        self.ankle = self.z0 + 0.055 * self.h
        self.waist = self._extreme_torso(self.crotch + 0.03 * self.h, self.crotch + 0.16 * self.h, widest=False)
        self.chest = self._extreme_torso(self.waist, self.waist + 0.16 * self.h, widest=True)
        self.leg_s = {1: [], -1: []}
        self.torso_s = []
        self._build_samples()
        self.arms = {1: self._arm(1), -1: self._arm(-1)}
        self.head_c, self.head_r = self._head()

    def _find_crotch(self):
        z = self.z0 + 0.36 * self.h
        limit = self.z0 + 0.62 * self.h
        while z < limit:
            left = [p[0] for p in self.pts if abs(p[2] - z) < 0.012 * self.h and -0.24 < p[0] < -0.015]
            right = [p[0] for p in self.pts if abs(p[2] - z) < 0.012 * self.h and 0.015 < p[0] < 0.24]
            if left and right and (min(right) - max(left)) < 0.035:
                return z
            z += 0.01 * self.h
        return self.z0 + 0.47 * self.h

    def _slice_radius(self, z, pred):
        band = [p for p in self.pts if abs(p[2] - z) < 0.016 * self.h and pred(p)]
        if len(band) < 8:
            return None
        cx = sum(p[0] for p in band) / len(band)
        cy = sum(p[1] for p in band) / len(band)
        radius = _median([math.hypot(p[0] - cx, p[1] - cy) for p in band])
        return cx, cy, radius

    def _extreme_torso(self, z_a, z_b, widest):
        best_z = (z_a + z_b) * 0.5
        best_r = None
        z = z_a
        while z <= z_b:
            hit = self._slice_radius(z, lambda p: abs(p[0]) < 0.22 * (self.h / 1.70))
            if hit is not None:
                if best_r is None or (hit[2] > best_r if widest else hit[2] < best_r):
                    best_r = hit[2]
                    best_z = z
            z += 0.015 * self.h
        return best_z

    def _build_samples(self):
        z = self.z0
        while z <= self.z1:
            for side in (1, -1):
                if z <= self.crotch + 0.03:
                    hit = self._slice_radius(
                        z,
                        lambda p, side=side: p[0] * side > 0.02 and abs(p[0]) < 0.30,
                    )
                    if hit:
                        self.leg_s[side].append((z, hit[0], hit[1], hit[2]))
            if self.crotch - 0.02 <= z <= self.z0 + 0.84 * self.h:
                hit = self._slice_radius(z, lambda p: abs(p[0]) < 0.22 * (self.h / 1.70))
                if hit:
                    self.torso_s.append((z, hit[0], hit[1], hit[2]))
            z += 0.02

    def _nearest(self, samples, z):
        if not samples:
            return None
        return min(samples, key=lambda row: abs(row[0] - z))

    def leg_at(self, side, z):
        hit = self._nearest(self.leg_s[side], z)
        if hit:
            return hit[1], hit[2], max(0.02, hit[3])
        return side * 0.11 * (self.h / 1.70), 0.0, 0.05 * (self.h / 1.70)

    def torso_at(self, z):
        hit = self._nearest(self.torso_s, z)
        if hit:
            return hit[1], hit[2], max(0.04, hit[3])
        return 0.0, 0.0, 0.12 * (self.h / 1.70)

    def _arm(self, side):
        scale = self.h / 1.70
        fallback = (
            (side * 0.18 * scale, -0.01 * scale, self.z0 + 0.80 * self.h),
            (side * 0.32 * scale, 0.02 * scale, self.z0 + 0.68 * self.h),
            (side * 0.44 * scale, 0.03 * scale, self.z0 + 0.56 * self.h),
        )
        side_pts = [p for p in self.pts if p[0] * side > 0.10 and p[2] > self.z0 + 0.40 * self.h]
        shoulder_band = [p for p in side_pts if p[2] > self.z0 + 0.74 * self.h and abs(p[0]) < 0.30]
        if len(shoulder_band) < 6 or len(side_pts) < 12:
            return fallback
        shoulder = (
            sum(p[0] for p in shoulder_band) / len(shoulder_band),
            sum(p[1] for p in shoulder_band) / len(shoulder_band),
            sum(p[2] for p in shoulder_band) / len(shoulder_band),
        )
        cands = [p for p in side_pts if p[2] < shoulder[2] - 0.05]
        if not cands:
            return fallback
        wrist = max(cands, key=lambda p: dist3(p, shoulder))
        elbow = max(cands, key=lambda p: _point_line_dist(p, shoulder, wrist))
        if _point_line_dist(elbow, shoulder, wrist) < 0.015:
            elbow = tuple(lerp(shoulder[i], wrist[i], 0.5) for i in range(3))
        return shoulder, elbow, wrist

    def arm_point(self, side, t):
        shoulder, elbow, wrist = self.arms[side]
        d1 = dist3(shoulder, elbow)
        d2 = dist3(elbow, wrist)
        total = d1 + d2
        if total < 1e-6:
            return shoulder
        u = clamp(t, 0.0, 1.0) * total
        if u <= d1 or d2 < 1e-6:
            frac = 0.0 if d1 < 1e-6 else u / d1
            return tuple(lerp(shoulder[i], elbow[i], frac) for i in range(3))
        frac = (u - d1) / d2
        return tuple(lerp(elbow[i], wrist[i], frac) for i in range(3))

    def arm_radius(self, side, t):
        point = self.arm_point(side, t)
        shoulder, _elbow, wrist = self.arms[side]
        axis = tuple(wrist[i] - shoulder[i] for i in range(3))
        near = []
        for q in self.pts:
            if q[0] * side < 0.08:
                continue
            if dist3(q, point) > 0.08:
                continue
            near.append(_point_axis_dist(q, point, axis))
        if len(near) < 5:
            return lerp(0.05, 0.028, t) * (self.h / 1.70)
        return max(0.02, _median(near))

    def _head(self):
        head = [p for p in self.pts if p[2] > self.z0 + 0.86 * self.h]
        if len(head) < 10:
            center = (0.0, 0.0, self.z0 + 0.93 * self.h)
            return center, 0.09 * (self.h / 1.70)
        center = (
            sum(p[0] for p in head) / len(head),
            sum(p[1] for p in head) / len(head),
            sum(p[2] for p in head) / len(head),
        )
        radius = _median([dist3(p, center) for p in head])
        return center, max(0.05, radius)

    def eye_points(self):
        cx, cy, cz = self.head_c
        band = [
            p
            for p in self.pts
            if abs(p[2] - (cz + 0.01)) < 0.03 and p[1] < cy and abs(p[0] - cx) > 0.01
        ]
        points = {}
        for side in (-1, 1):
            group = [p for p in band if (p[0] - cx) * side > 0]
            if len(group) < 4:
                points[side] = (
                    cx + side * 0.032 * (self.h / 1.70),
                    cy - self.head_r * 0.75,
                    cz + 0.01,
                )
                continue
            group.sort(key=lambda p: p[1])
            front = group[: max(3, len(group) // 5)]
            points[side] = (
                sum(p[0] for p in front) / len(front),
                sum(p[1] for p in front) / len(front),
                sum(p[2] for p in front) / len(front),
            )
        return points

    def foot_box(self, side):
        band = [p for p in self.pts if p[2] < self.ankle + 0.015 and p[0] * side > 0.015]
        if len(band) < 8:
            return None
        return _bbox(band)


def _bbox(pts):
    return (
        (min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts)),
        (max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)),
    )


def _point_line_dist(p, a, b):
    return _point_axis_dist(p, a, tuple(b[i] - a[i] for i in range(3)))


def _point_axis_dist(p, origin, axis):
    length = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    if length < 1e-8:
        return dist3(p, origin)
    ux, uy, uz = axis[0] / length, axis[1] / length, axis[2] / length
    vx, vy, vz = p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]
    dot = vx * ux + vy * uy + vz * uz
    cx, cy, cz = origin[0] + ux * dot, origin[1] + uy * dot, origin[2] + uz * dot
    return dist3(p, (cx, cy, cz))


def _basis(direction):
    length = math.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
    if length < 1e-8:
        return (1, 0, 0), (0, 1, 0), (0, 0, 1)
    u = (direction[0] / length, direction[1] / length, direction[2] / length)
    tmp = (0.0, 1.0, 0.0) if abs(u[2]) > 0.9 else (0.0, 0.0, 1.0)
    vx = u[1] * tmp[2] - u[2] * tmp[1]
    vy = u[2] * tmp[0] - u[0] * tmp[2]
    vz = u[0] * tmp[1] - u[1] * tmp[0]
    vlen = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
    v = (vx / vlen, vy / vlen, vz / vlen)
    w = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    return u, v, w


def _sample_curve(knots, values, t):
    t = clamp(t, 0.0, 1.0)
    for i in range(len(knots) - 1):
        if t <= knots[i + 1] or i == len(knots) - 2:
            span = knots[i + 1] - knots[i]
            u = 0.0 if span <= 1e-8 else (t - knots[i]) / span
            return lerp(values[i], values[i + 1], u)
    return values[-1]


def _csv_floats(text, default):
    try:
        values = [float(part) for part in str(text).split(",") if part != ""]
    except ValueError:
        return list(default)
    return values or list(default)


def _tagf(tags, key, default):
    try:
        return float(tags.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _tagi(tags, key, default):
    try:
        return int(float(tags.get(key, default)))
    except (TypeError, ValueError):
        return int(default)


def fit_bottom(obj, body, tags, rise, length):
    ankle_z = _tagf(tags, "canon_ankle", 0.08)
    crotch_a = _tagf(tags, "canon_crotch", 0.76)
    waist_a = _tagf(tags, "canon_waist", 1.04)
    pelvis_z0 = _tagf(tags, "pelvis_z0", crotch_a - 0.02)
    leg_x = _tagf(tags, "leg_x", 0.11)
    leg_count = _tagi(tags, "leg_count", 10**9)
    knots = _csv_floats(tags.get("ref_knots", "0,0.35,0.62,1"), (0, 0.35, 0.62, 1))
    ref_leg = _csv_floats(tags.get("ref_leg", "0.03,0.036,0.04,0.06"), (0.03, 0.036, 0.04, 0.06))
    ref_hip = _tagf(tags, "ref_hip", 0.10)
    ref_waist = _tagf(tags, "ref_waist", 0.085)
    if length == "shorts":
        hem = body.crotch - 0.18 * body.h
    elif length == "cropped":
        hem = body.ankle + 0.42 * (body.crotch - body.ankle)
    elif length == "ankle":
        hem = body.ankle + 0.008
    else:
        hem = body.ankle - 0.012
    hem = min(hem, body.crotch - 0.08)
    if rise == "low_rise":
        rise_z = body.crotch + 0.045 * body.h
    elif rise == "high_rise":
        rise_z = min(body.chest - 0.03, body.waist + 0.06 * body.h)
    else:
        rise_z = body.waist
    rise_z = max(rise_z, body.crotch + 0.03)
    for index, vert in enumerate(obj.data.vertices):
        x, y, z = vert.co.x, vert.co.y, vert.co.z
        side = 1 if x >= 0 else -1
        if index < leg_count:
            span = max(1e-4, crotch_a - ankle_z)
            t = clamp((z - ankle_z) / span, 0.0, 1.0)
            nz = hem + t * (body.crotch - hem)
            cx, cy, br = body.leg_at(side, nz)
            authored = math.hypot(x - side * leg_x, y)
            ease = authored - _sample_curve(knots, ref_leg, t)
            desired = br + max(0.005, ease)
            if authored < 1e-5:
                vert.co.x, vert.co.y, vert.co.z = cx, cy, nz
            else:
                scale = desired / authored
                vert.co.x = cx + (x - side * leg_x) * scale
                vert.co.y = cy + y * scale
                vert.co.z = nz
        else:
            span = max(1e-4, waist_a - pelvis_z0)
            t = clamp((z - pelvis_z0) / span, 0.0, 1.0)
            nz = body.crotch + t * (rise_z - body.crotch)
            cx, cy, br = body.torso_at(nz)
            authored = math.hypot(x, y)
            ease = authored - lerp(ref_hip, ref_waist, t)
            desired = br + max(0.006, ease)
            if authored < 1e-5:
                vert.co.x, vert.co.y, vert.co.z = cx, cy, nz
            else:
                scale = desired / authored
                vert.co.x = cx + x * scale
                vert.co.y = cy + y * scale
                vert.co.z = nz
    obj.data.update()
    return {"hem_z": hem, "rise_z": rise_z}


def _torso_ref(tags, z):
    zs = _csv_floats(tags.get("ref_z", ""), (0.88, 1.0, 1.12, 1.26, 1.38, 1.48))
    rs = _csv_floats(tags.get("ref_r", ""), (0.15, 0.14, 0.13, 0.15, 0.16, 0.06))
    if len(zs) != len(rs) or len(zs) < 2:
        return 0.14
    if z <= zs[0]:
        return rs[0]
    if z >= zs[-1]:
        return rs[-1]
    for i in range(len(zs) - 1):
        if z <= zs[i + 1]:
            span = zs[i + 1] - zs[i]
            u = 0.0 if span <= 1e-8 else (z - zs[i]) / span
            return lerp(rs[i], rs[i + 1], u)
    return rs[-1]


def _parse_vec(text, default):
    try:
        parts = [float(p) for p in str(text).split(",")]
    except ValueError:
        return default
    if len(parts) != 3:
        return default
    return tuple(parts)


def fit_top(obj, body, tags):
    torso_count = _tagi(tags, "torso_count", 10**9)
    sleeve_count = _tagi(tags, "sleeve_count", torso_count)
    hem_a = _tagf(tags, "hem_z", 0.98)
    collar_a = _tagf(tags, "collar_z", 1.40)
    ref_arm = _tagf(tags, "ref_arm", 0.042)
    arm0 = _parse_vec(tags.get("arm0"), (0.18, -0.01, 1.39))
    arm1 = _parse_vec(tags.get("arm1"), (0.46, 0.03, 0.96))
    sleeve = tags.get("sleeve", "none")
    for index, vert in enumerate(obj.data.vertices):
        x, y, z = vert.co.x, vert.co.y, vert.co.z
        if index < torso_count or (index >= sleeve_count and z <= 1.50):
            nz = body.z0 + (z / 1.70) * body.h
            cx, cy, br = body.torso_at(nz)
            authored = math.hypot(x, y)
            ref = max(0.02, _torso_ref(tags, z))
            mult = min(2.2, authored / ref)
            desired = max(br + 0.004, br * mult)
            if authored < 1e-5:
                vert.co.x, vert.co.y, vert.co.z = cx, cy, nz
            else:
                scale = desired / authored
                vert.co.x = cx + x * scale
                vert.co.y = cy + y * scale
                vert.co.z = nz
        elif index < sleeve_count:
            side = 1 if x >= 0 else -1
            a = (arm0[0] * side, arm0[1], arm0[2])
            b = (arm1[0] * side, arm1[1], arm1[2])
            t, rx, ry, rz = _segment_offset((x, y, z), a, b)
            _u, v, w = _basis(tuple(b[i] - a[i] for i in range(3)))
            c1 = rx * v[0] + ry * v[1] + rz * v[2]
            c2 = rx * w[0] + ry * w[1] + rz * w[2]
            authored = math.hypot(c1, c2)
            point = body.arm_point(side, t)
            _ub, vb, wb = _basis(
                tuple(body.arms[side][2][i] - body.arms[side][0][i] for i in range(3))
            )
            desired = body.arm_radius(side, t) + max(0.007, authored - ref_arm)
            if authored < 1e-5:
                vert.co.x, vert.co.y, vert.co.z = point
            else:
                scale = desired / authored
                vert.co.x = point[0] + (vb[0] * c1 + wb[0] * c2) * scale
                vert.co.y = point[1] + (vb[1] * c1 + wb[1] * c2) * scale
                vert.co.z = point[2] + (vb[2] * c1 + wb[2] * c2) * scale
        else:
            center = (0.0, 0.02, 1.58)
            scale = body.head_r / 0.096
            vert.co.x = body.head_c[0] + (x - center[0]) * scale
            vert.co.y = body.head_c[1] + (y - center[1]) * scale
            vert.co.z = body.head_c[2] + (z - center[2]) * scale
    obj.data.update()
    return {
        "hem_z": body.z0 + (hem_a / 1.70) * body.h,
        "collar_z": body.z0 + (collar_a / 1.70) * body.h,
        "sleeve": sleeve,
        "sleeve_end": _tagf(tags, "sleeve_end", 0.0),
    }


def _segment_offset(p, a, b):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    l2 = ux * ux + uy * uy + uz * uz
    if l2 < 1e-10:
        return 0.0, p[0] - a[0], p[1] - a[1], p[2] - a[2]
    t = ((p[0] - a[0]) * ux + (p[1] - a[1]) * uy + (p[2] - a[2]) * uz) / l2
    t = clamp(t, 0.0, 1.0)
    cx, cy, cz = a[0] + ux * t, a[1] + uy * t, a[2] + uz * t
    return t, p[0] - cx, p[1] - cy, p[2] - cz


def fit_hair(obj, body, tags):
    center = _parse_vec(tags.get("center"), (0.0, 0.0, 1.58))
    radius = max(0.04, _tagf(tags, "radius", 0.096))
    scale = body.head_r / radius
    for vert in obj.data.vertices:
        vert.co.x = body.head_c[0] + (vert.co.x - center[0]) * scale
        vert.co.y = body.head_c[1] + (vert.co.y - center[1]) * scale
        vert.co.z = body.head_c[2] + (vert.co.z - center[2]) * scale
    obj.data.update()


def _map_shoe_side(verts, src, dst):
    src_min, src_max = src
    dst_min, dst_max = dst
    for vert in verts:
        comps = (vert.co.x, vert.co.y, vert.co.z)
        out = []
        for axis in range(3):
            span = src_max[axis] - src_min[axis]
            if span < 1e-6:
                out.append(0.5 * (dst_min[axis] + dst_max[axis]))
            else:
                u = (comps[axis] - src_min[axis]) / span
                out.append(dst_min[axis] + u * (dst_max[axis] - dst_min[axis]))
        vert.co.x, vert.co.y, vert.co.z = out


def fit_shoes(obj, body):
    groups = {1: [], -1: []}
    for vert in obj.data.vertices:
        groups[1 if vert.co.x >= 0 else -1].append(vert)
    for side, verts in groups.items():
        if not verts:
            continue
        src = _bbox([(v.co.x, v.co.y, v.co.z) for v in verts])
        foot = body.foot_box(side)
        if foot is None:
            scale = body.h / 1.70
            for vert in verts:
                vert.co.x *= scale
                vert.co.y *= scale
                vert.co.z *= scale
            continue
        f0, f1 = foot
        pad_x = 0.06 * (f1[0] - f0[0] + 0.02)
        pad_y = 0.08 * (f1[1] - f0[1] + 0.02)
        shoe_h = max(0.04, src[1][2] - src[0][2])
        dst = (
            (f0[0] - pad_x, f0[1] - pad_y, min(f0[2], body.z0)),
            (f1[0] + pad_x, f1[1] + pad_y, min(f0[2], body.z0) + shoe_h),
        )
        _map_shoe_side(verts, src, dst)
    obj.data.update()


def load_shell(assets_dir, catalog, section, asset_id, fallback):
    aliases = (catalog.get("aliases") or {}).get(section) or {}
    key = aliases.get(str(asset_id or "").lower().strip(), str(asset_id or "").lower().strip())
    table = catalog.get(section) or {}
    if key not in table:
        key = fallback
    path = Path(assets_dir) / table[key]
    if not path.is_file():
        raise FileNotFoundError(f"Missing catalog asset {section}/{key}: {path}")
    obj_path, tags, pins = parse_mhclo(path)
    if not obj_path.is_file():
        raise FileNotFoundError(f"Missing shell mesh for {path.name}: {obj_path}")
    obj = import_obj(obj_path)
    recover_axes(obj, pins)
    return obj, tags, key


def hide_covered(body_obj, body, bottom_info, top_info):
    hand_ids = set(
        _verts_in_group(body_obj, ["l-hand", "r-hand", "hand.L", "hand.R", "LeftHand", "RightHand"])
    )
    covered = set()
    for vert in body_obj.data.vertices:
        if vert.index in hand_ids:
            continue
        x, y, z = vert.co.x, vert.co.y, vert.co.z
        if z < body.ankle + 0.012:
            covered.add(vert.index)
            continue
        if bottom_info and bottom_info["hem_z"] < z < bottom_info["rise_z"]:
            if z < body.crotch + 0.012:
                side = 1 if x >= 0 else -1
                cx, cy, radius = body.leg_at(side, z)
                if math.hypot(x - cx, y - cy) < radius + 0.012:
                    covered.add(vert.index)
                    continue
            else:
                cx, cy, radius = body.torso_at(z)
                if math.hypot(x - cx, y - cy) < radius + 0.01 and abs(x) < radius + 0.05:
                    covered.add(vert.index)
                    continue
        if top_info and top_info["hem_z"] < z < top_info["collar_z"]:
            cx, cy, radius = body.torso_at(z)
            if math.hypot(x - cx, y - cy) < radius + 0.01 and abs(x) < radius + 0.06:
                covered.add(vert.index)
                continue
            sleeve = top_info.get("sleeve") or "none"
            if sleeve != "none":
                limit = 0.36 if sleeve == "short" else min(0.88, top_info.get("sleeve_end") or 0.9)
                for side in (-1, 1):
                    if x * side < 0.08:
                        continue
                    shoulder = body.arms[side][0]
                    wrist = body.arms[side][2]
                    t = _segment_offset((x, y, z), shoulder, wrist)[0]
                    gap = _point_line_dist((x, y, z), shoulder, wrist)
                    if t < limit and gap < body.arm_radius(side, t) + 0.015:
                        covered.add(vert.index)
                        break
    if not covered:
        return
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.verts.ensure_lookup_table()
    dead = []
    for face in bm.faces:
        if face.verts and all(vert.index in covered for vert in face.verts):
            dead.append(face)
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.to_mesh(body_obj.data)
    bm.free()
    body_obj.data.update()


def cap_image(img, limit=1024):
    width, height = img.size
    big = max(width, height)
    if big <= limit or big <= 0:
        return
    scale = limit / float(big)
    img.scale(max(1, int(width * scale)), max(1, int(height * scale)))


def _mesh_face_anchors(obj, z0, height):
    head_vs = [v.co for v in obj.data.vertices if v.co.z > z0 + 0.86 * height]
    if head_vs:
        cx = sum(p.x for p in head_vs) / len(head_vs)
        cy = sum(p.y for p in head_vs) / len(head_vs)
    else:
        xs = [v.co.x for v in obj.data.vertices]
        ys = [v.co.y for v in obj.data.vertices]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
    scale = height / 1.625

    eye_l = None
    eye_r = None
    eyes = bpy.data.objects.get("MPFBEyes")
    if eyes is not None and eyes.type == "MESH" and len(eyes.data.vertices) >= 6:
        l_pts = [v.co for v in eyes.data.vertices if v.co.x < cx]
        r_pts = [v.co for v in eyes.data.vertices if v.co.x > cx]
        if l_pts and r_pts:
            eye_l = (sum(p.x for p in l_pts) / len(l_pts), sum(p.z for p in l_pts) / len(l_pts))
            eye_r = (sum(p.x for p in r_pts) / len(r_pts), sum(p.z for p in r_pts) / len(r_pts))
    if eye_l is None or eye_r is None:
        eye_l = (cx - 0.030 * scale, z0 + 0.932 * height)
        eye_r = (cx + 0.030 * scale, z0 + 0.932 * height)

    chin_cands = [
        v.co
        for v in obj.data.vertices
        if z0 + 0.84 * height < v.co.z < z0 + 0.91 * height
        and abs(v.co.x - cx) < 0.015 * scale
        and v.co.y < cy - 0.02 * scale
    ]
    if chin_cands:
        chin_v = min(chin_cands, key=lambda c: c.z)
        chin = (chin_v.x, chin_v.z)
    else:
        chin = (cx, z0 + 0.872 * height)
    return eye_l, eye_r, chin


_SKIN_PRESETS = {
    "female": (
        ("young_african_female", "young_darkskinned_female_diffuse.png", (0.376, 0.219, 0.159)),
        ("young_asian_female", "young_lightskinned_female_diffuse3.png", (0.810, 0.618, 0.494)),
        ("young_caucasian_female", "young_lightskinned_female_diffuse.png", (0.809, 0.620, 0.513)),
        ("young_caucasian_female2", "young_lightskinned_female_diffuse2.png", (0.803, 0.602, 0.499)),
    ),
    "male": (
        ("young_african_male", "young_darkskinned_male_diffuse.png", (0.341, 0.221, 0.160)),
        ("young_asian_male", "young_lightskinned_male_diffuse3.png", (0.781, 0.609, 0.508)),
        ("young_caucasian_male", "young_lightskinned_male_diffuse.png", (0.877, 0.661, 0.537)),
        ("young_caucasian_male2", "young_lightskinned_male_diffuse2.png", (0.781, 0.609, 0.503)),
    ),
}


def _pick_skin_texture(assets_dir: Path, gender: str, skin_rgb):
    skins_dir = assets_dir / "mpfb2" / "data" / "skins"
    presets = _SKIN_PRESETS.get(gender, _SKIN_PRESETS["female"])
    best_path = None
    best_dist = 1e9
    for folder, fname, mean_rgb in presets:
        candidate = skins_dir / folder / fname
        if not candidate.is_file():
            continue
        d = sum((skin_rgb[i] - mean_rgb[i]) ** 2 for i in range(3))
        if d < best_dist:
            best_dist = d
            best_path = candidate
    return best_path


def paint_face(obj, mat, face_path, skin_rgb, face_landmarks=None, skin_tex_path=None):
    try:
        import numpy as np
    except Exception:
        return
    mesh = obj.data
    if not mesh.uv_layers or mesh.uv_layers.active is None:
        return

    hw = hh = 512
    arr = np.empty((hh, hw, 4), dtype=np.float32)
    arr[:, :, 3] = 1.0
    skin_loaded = False
    if skin_tex_path is not None and Path(skin_tex_path).is_file():
        skin_img = bpy.data.images.load(str(skin_tex_path))
        skin_img.scale(hw, hh)
        if int(skin_img.size[0]) == hw and int(skin_img.size[1]) == hh:
            base_rgb = np.array(skin_img.pixels[:], dtype=np.float32).reshape(hh, hw, skin_img.channels)[:, :, :3]
            mean_rgb = np.maximum(base_rgb.mean(axis=(0, 1)), 1e-4)
            ratio = np.clip(np.array(skin_rgb, dtype=np.float32) / mean_rgb, 0.35, 2.5)
            arr[:, :, :3] = np.clip(base_rgb * ratio[None, None, :], 0.0, 1.0)
            skin_loaded = True
        bpy.data.images.remove(skin_img)
    if not skin_loaded:
        arr[:, :, 0] = skin_rgb[0]
        arr[:, :, 1] = skin_rgb[1]
        arr[:, :, 2] = skin_rgb[2]

    path = Path(face_path) if face_path else None
    has_landmarks = (
        isinstance(face_landmarks, dict)
        and all(
            isinstance(face_landmarks.get(k), (list, tuple)) and len(face_landmarks[k]) >= 2
            for k in ("left_eye", "right_eye", "chin")
        )
    )
    if path is not None and path.is_file() and has_landmarks:
        src = bpy.data.images.load(str(path))
        cap_image(src, 512)
        fw, fh = int(src.size[0]), int(src.size[1])
        if fw >= 2 and fh >= 2:
            face = np.array(src.pixels[:], dtype=np.float32).reshape(fh, fw, src.channels)[:, :, :3]
            bpy.data.images.remove(src)

            # Reinhard luminance-chrominance transfer so face crop matches MPFBSkinColor at the oval boundary
            _ycbcr_m = np.array(
                [
                    [0.299, 0.587, 0.114],
                    [-0.168736, -0.331264, 0.5],
                    [0.5, -0.418688, -0.081312],
                ],
                dtype=np.float32,
            )
            _ycbcr_inv = np.linalg.inv(_ycbcr_m)
            fy0, fy1 = int(fh * 0.20), max(int(fh * 0.20) + 1, int(fh * 0.80))
            fx0, fx1 = int(fw * 0.22), max(int(fw * 0.22) + 1, int(fw * 0.78))
            face_center = face[fy0:fy1, fx0:fx1].reshape(-1, 3)
            src_ycc = face_center @ _ycbcr_m.T
            y_vals = src_ycc[:, 0]
            p25 = float(np.percentile(y_vals, 25))
            skin_ycc = src_ycc[y_vals >= p25]
            if skin_ycc.shape[0] < 16:
                skin_ycc = src_ycc
            src_mean = skin_ycc.mean(axis=0)
            src_std = np.maximum(skin_ycc.std(axis=0), 1e-3)
            target_rgb = np.array(skin_rgb, dtype=np.float32).reshape(1, 3)
            dst_mean = (target_rgb @ _ycbcr_m.T)[0]
            dst_std = np.maximum(src_std * np.array([0.85, 0.75, 0.75], dtype=np.float32), 0.015)
            face_ycc = face.reshape(-1, 3) @ _ycbcr_m.T
            face_ycc = (face_ycc - src_mean) * np.clip(dst_std / src_std, 0.65, 1.35) + dst_mean
            face = np.clip((face_ycc @ _ycbcr_inv.T).reshape(fh, fw, 3), 0.0, 1.0)

            z1 = max(v.co.z for v in mesh.vertices)
            z0 = 0.0
            height = max(1e-4, z1 - z0)
            mesh_eye_l, mesh_eye_r, mesh_chin = _mesh_face_anchors(obj, z0, height)
            src_pts = np.array(
                [
                    [mesh_eye_l[0], mesh_eye_l[1], 1.0],
                    [mesh_eye_r[0], mesh_eye_r[1], 1.0],
                    [mesh_chin[0], mesh_chin[1], 1.0],
                ],
                dtype=np.float64,
            )
            dst_pts = np.array(
                [
                    [float(face_landmarks["left_eye"][0]), float(face_landmarks["left_eye"][1])],
                    [float(face_landmarks["right_eye"][0]), float(face_landmarks["right_eye"][1])],
                    [float(face_landmarks["chin"][0]), float(face_landmarks["chin"][1])],
                ],
                dtype=np.float64,
            )
            if abs(np.linalg.det(src_pts)) > 1e-8 and abs(np.linalg.det(np.column_stack([dst_pts, np.ones(3)]))) > 1e-6:
                affine = np.linalg.solve(src_pts, dst_pts)
                eye_z = 0.5 * (mesh_eye_l[1] + mesh_eye_r[1])
                face_cx = 0.5 * (mesh_eye_l[0] + mesh_eye_r[0])
                face_cz = 0.5 * (eye_z + mesh_chin[1])
                rx = max(0.055, 1.15 * abs(mesh_eye_r[0] - mesh_eye_l[0]))
                rz = max(0.065, 0.92 * abs(eye_z - mesh_chin[1]))
                eye_dist = max(0.04, abs(mesh_eye_r[0] - mesh_eye_l[0]))
                erx = 0.30 * eye_dist
                erz = 0.24 * eye_dist
                z_lo = max(z0 + 0.78 * height, face_cz - 1.15 * rz)
                z_hi = min(z0 + 0.98 * height, face_cz + 1.15 * rz)
                x_lim = 1.15 * rx
                uv_data = mesh.uv_layers.active.data
                mesh.calc_loop_triangles()
                for tri in mesh.loop_triangles:
                    if tri.normal.y > -0.15 or tri.center.z < z_lo or tri.center.z > z_hi or abs(tri.center.x - face_cx) > x_lim:
                        continue
                    verts = [mesh.vertices[i] for i in tri.vertices]
                    uvs = [uv_data[li].uv for li in tri.loops]
                    us = [uv.x * (hw - 1) for uv in uvs]
                    vs = [uv.y * (hh - 1) for uv in uvs]
                    min_x = max(0, int(math.floor(min(us))))
                    max_x = min(hw - 1, int(math.ceil(max(us))))
                    min_y = max(0, int(math.floor(min(vs))))
                    max_y = min(hh - 1, int(math.ceil(max(vs))))
                    if max_x < min_x or max_y < min_y or (max_x - min_x) > (hw // 2) or (max_y - min_y) > (hh // 2):
                        continue
                    u0, u1, u2 = us
                    v0, v1, v2 = vs
                    denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
                    if abs(denom) < 1e-6:
                        continue
                    gx, gy = np.meshgrid(
                        np.arange(min_x, max_x + 1, dtype=np.float32),
                        np.arange(min_y, max_y + 1, dtype=np.float32),
                    )
                    w0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) / denom
                    w1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) / denom
                    w2 = 1.0 - w0 - w1
                    inside = (w0 >= -0.002) & (w1 >= -0.002) & (w2 >= -0.002)
                    if not np.any(inside):
                        continue
                    py_idx, px_idx = np.where(inside)
                    bw0, bw1, bw2 = w0[inside], w1[inside], w2[inside]
                    px = bw0 * verts[0].co.x + bw1 * verts[1].co.x + bw2 * verts[2].co.x
                    pz = bw0 * verts[0].co.z + bw1 * verts[1].co.z + bw2 * verts[2].co.z
                    pny = bw0 * verts[0].normal.y + bw1 * verts[1].normal.y + bw2 * verts[2].normal.y
                    fu = px * affine[0, 0] + pz * affine[1, 0] + affine[2, 0]
                    fv = px * affine[0, 1] + pz * affine[1, 1] + affine[2, 1]
                    valid = (fu >= 0.0) & (fu <= 1.0) & (fv >= 0.0) & (fv <= 1.0)
                    if not np.any(valid):
                        continue
                    oval = np.sqrt(((px - face_cx) / rx) ** 2 + ((pz - face_cz) / rz) ** 2)
                    ed_l = np.sqrt(((px - mesh_eye_l[0]) / erx) ** 2 + ((pz - (mesh_eye_l[1] + 0.05 * eye_dist)) / erz) ** 2)
                    ed_r = np.sqrt(((px - mesh_eye_r[0]) / erx) ** 2 + ((pz - (mesh_eye_r[1] + 0.05 * eye_dist)) / erz) ** 2)
                    eye_mask = np.clip((np.minimum(ed_l, ed_r) - 0.85) / 0.35, 0.0, 1.0)
                    alpha = np.clip((1.05 - oval) / 0.45, 0.0, 1.0) * np.clip((-pny - 0.2) / 0.55, 0.0, 1.0) * eye_mask
                    sel = valid & (alpha > 0.02)
                    if not np.any(sel):
                        continue
                    f_col = np.clip((fu[sel] * (fw - 1)).astype(np.int32), 0, fw - 1)
                    f_row = np.clip((fv[sel] * (fh - 1)).astype(np.int32), 0, fh - 1)
                    sampled = face[f_row, f_col, :]
                    ty = min_y + py_idx[sel]
                    tx = min_x + px_idx[sel]
                    a = alpha[sel][:, None]
                    arr[ty, tx, :3] = arr[ty, tx, :3] * (1.0 - a) + sampled * a
        else:
            bpy.data.images.remove(src)

    img = bpy.data.images.new("MPFBSkinColor", hw, hh, alpha=True)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    img.pixels.foreach_set(np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32).ravel())
    try:
        img.pack()
    except Exception:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_face_png = Path(tmp_dir) / "MPFBSkinColor.png"
            img.filepath_raw = str(tmp_face_png)
            img.file_format = "PNG"
            img.save()
            img.pack()
            tmp_face_png.unlink(missing_ok=True)
    bsdf = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])


def _pick_eye_texture(materials_dir: Path, eye_hex: str):
    palette = {
        "brown_eye.png": (0.36, 0.22, 0.14),
        "brownlight_eye.png": (0.52, 0.35, 0.20),
        "blue_eye.png": (0.24, 0.45, 0.68),
        "deepblue_eye.png": (0.14, 0.26, 0.48),
        "green_eye.png": (0.26, 0.48, 0.32),
        "bluegreen_eye.png": (0.24, 0.46, 0.48),
        "grey_eye.png": (0.48, 0.50, 0.52),
    }
    target = hex_to_rgb(eye_hex, fallback=(0.36, 0.22, 0.14))
    luma = 0.299 * target[0] + 0.587 * target[1] + 0.114 * target[2]
    if target[0] >= target[2] * 1.15 and luma < 0.42:
        p = materials_dir / "brown_eye.png"
        if p.is_file():
            return p
    best_path = None
    best_dist = 1e9
    for fname, ref in palette.items():
        p = materials_dir / fname
        if not p.is_file():
            continue
        d = sum((target[i] - ref[i]) ** 2 for i in range(3))
        if d < best_dist:
            best_dist = d
            best_path = p
    return best_path


def _make_blend_hair_material(
    name: str,
    hex_color: str,
    tex_path: Path,
    roughness: float = 0.72,
    alpha_scale: float = 1.0,
):
    """Soft alphaMode='BLEND' material for single-ribbon upper eyelashes or occluded brow fallback."""
    mat = make_material(name, hex_color, roughness, specular=0.10)
    if tex_path.is_file():
        nt = mat.node_tree
        bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
        try:
            import numpy as np

            src = bpy.data.images.load(str(tex_path))
            cap_image(src, 512)
            w, h = int(src.size[0]), int(src.size[1])
            ch = int(src.channels)
            px = np.array(src.pixels[:], dtype=np.float32).reshape(h, w, ch)
            bpy.data.images.remove(src)
            rgb = px[:, :, :3]
            alpha = px[:, :, 3] if ch >= 4 else np.ones((h, w), dtype=np.float32)
            lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            mean_lum = max(0.15, float(lum[alpha > 0.1].mean()) if np.any(alpha > 0.1) else float(lum.mean()))
            rel_lum = np.clip(lum / mean_lum, 0.65, 1.35)
            r0, g0, b0 = hex_to_rgb(hex_color)
            hair_l = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
            if hair_l < 0.20:
                lift = 1.25 if "Eyebrows" in name else 1.12
                r0 = min(1.0, r0 * lift + (0.04 if "Eyebrows" in name else 0.015))
                g0 = min(1.0, g0 * lift + (0.03 if "Eyebrows" in name else 0.012))
                b0 = min(1.0, b0 * lift + (0.02 if "Eyebrows" in name else 0.010))
            if "Eyebrows" in name:
                brow_l = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
                if brow_l < 0.55:
                    r0, g0, b0 = r0 * 0.72, g0 * 0.72, b0 * 0.72
            out = np.empty((h, w, 4), dtype=np.float32)
            for c, tc in enumerate((r0, g0, b0)):
                out[:, :, c] = np.clip(tc * rel_lum, 0.0, 1.0)
            a_pad = np.pad(alpha, 1, mode="edge")
            alpha_smooth = (
                0.45 * alpha
                + 0.1375 * (a_pad[:-2, 1:-1] + a_pad[2:, 1:-1] + a_pad[1:-1, :-2] + a_pad[1:-1, 2:])
            )
            # Softly taper fine tip pixels so upper lashes feather naturally
            alpha_taper = np.where(alpha_smooth < 0.55, alpha_smooth * 0.78, alpha_smooth)
            alpha_final = np.clip(alpha_taper * float(alpha_scale), 0.0, 1.0)
            if "Eyebrows" in name:
                alpha_final = np.power(np.clip(alpha_final, 0.0, 1.0), 0.68)
            out[:, :, :3] = _bleed_alpha_rgb(out[:, :, :3], np.maximum(alpha_smooth, 0.05))
            out[:, :, 3] = alpha_final
            img = _pack_numpy_image(f"{name}Tex", out, colorspace="sRGB")
        except Exception:
            img = bpy.data.images.load(str(tex_path))
            cap_image(img, 512)
            img.pack()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if "Alpha" in bsdf.inputs:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    return mat


def _strip_lower_eyelash_faces(lashes_obj) -> None:
    """Remove lower-eyelid lash components so only the clean single upper-lash ribbon remains."""
    from collections import deque

    mesh = lashes_obj.data
    if len(mesh.polygons) < 4:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    seen = [False] * len(bm.verts)
    comps = []
    for v in bm.verts:
        if seen[v.index]:
            continue
        q = deque([v])
        seen[v.index] = True
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                other = e.other_vert(cur)
                if not seen[other.index]:
                    seen[other.index] = True
                    q.append(other)
        comps.append(comp)

    # Partition into left (x > 0) and right (x < 0); on each side drop the lower-Z component(s)
    dead_verts = set()
    for sign in (1, -1):
        side_comps = [c for c in comps if (sum(v.co.x for v in c) / len(c)) * sign > 0]
        if len(side_comps) >= 2:
            side_comps.sort(key=lambda c: sum(v.co.z for v in c) / len(c), reverse=True)
            for lower_c in side_comps[1:]:
                dead_verts.update(lower_c)

    if dead_verts:
        bmesh.ops.delete(bm, geom=list(dead_verts), context="VERTS")
        bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _strip_eye_cornea_shell(eyes_obj) -> None:
    """Remove the outer transparent cornea shell so eyeballs render OPAQUE without WebGL BLEND sorting bugs."""
    mesh = eyes_obj.data
    if not mesh.uv_layers or mesh.uv_layers.active is None:
        return
    uvs = mesh.uv_layers.active.data
    cornea_idx = []
    for poly in mesh.polygons:
        if all(uvs[li].uv.x > 0.84 and uvs[li].uv.y < 0.16 for li in poly.loop_indices):
            cornea_idx.append(poly.index)
    if not cornea_idx or len(cornea_idx) >= len(mesh.polygons):
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    dead = [bm.faces[i] for i in cornea_idx if i < len(bm.faces)]
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")
        dead_v = [v for v in bm.verts if not v.link_faces]
        if dead_v:
            bmesh.ops.delete(bm, geom=dead_v, context="VERTS")
        bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _enhance_eye_texture(eye_tex: Path, eye_hex: str):
    """Synthesize lifelike sclera (#EAE4DF + caruncle/canthus vascularity), top-25% lid shadow, radial iris, limbal ring, deep pupil, and softbox catchlight."""
    import numpy as np

    src = bpy.data.images.load(str(eye_tex))
    cap_image(src, 1024)
    w, h = int(src.size[0]), int(src.size[1])
    ch = int(src.channels)
    px = np.array(src.pixels[:], dtype=np.float32).reshape(h, w, ch)[:, :, :3].copy()
    bpy.data.images.remove(src)

    luma = 0.299 * px[:, :, 0] + 0.587 * px[:, :, 1] + 0.114 * px[:, :, 2]
    u = (np.arange(w, dtype=np.float32)[None, :] + 0.5) / float(w)
    v = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / float(h)

    # Locate left/right eye centers dynamically from dark pupil pixels (fallback to MakeHuman UV centers)
    centers = []
    for cond, fb in (((u < 0.5) & (v < 0.5), (0.291, 0.289)), ((u >= 0.5) & (v >= 0.5), (0.706, 0.701))):
        pm = cond & (luma < 0.09)
        if int(pm.sum()) >= 20:
            ys_p, xs_p = np.where(pm)
            centers.append(((float(xs_p.mean()) + 0.5) / w, (float(ys_p.mean()) + 0.5) / h))
        else:
            centers.append(fb)

    du = np.empty((h, w), dtype=np.float32)
    dv = np.empty((h, w), dtype=np.float32)
    r = np.full((h, w), 1e9, dtype=np.float32)
    for cu, cv in centers:
        cdu = u - cu
        cdv = v - cv
        cr = np.hypot(cdu, cdv)
        closer = cr < r
        r = np.where(closer, cr, r)
        du = np.where(closer, cdu, du)
        dv = np.where(closer, cdv, dv)

    theta = np.arctan2(dv, du)
    target_rgb = np.array(hex_to_rgb(eye_hex, fallback=(0.36, 0.22, 0.14)), dtype=np.float32).reshape(1, 1, 3)

    # 1. Warm off-white sclera (#EAE4DF) + soft medial caruncle / outer-canthus vascular tint
    sclera_base = np.array([0.918, 0.894, 0.875], dtype=np.float32).reshape(1, 1, 3)
    canthus_dist = np.clip((np.abs(du) - 0.125) / 0.10, 0.0, 1.0) * np.exp(-((dv / 0.085) ** 2))
    vein_wave = 0.65 + 0.35 * np.sin(19.0 * theta + 38.0 * r)
    vascular_col = np.array([0.84, 0.65, 0.63], dtype=np.float32).reshape(1, 1, 3)
    sclera_rgb = (
        sclera_base * (1.0 - 0.24 * canthus_dist[:, :, None] * vein_wave[:, :, None])
        + vascular_col * (0.24 * canthus_dist[:, :, None] * vein_wave[:, :, None])
    )
    sclera_detail = np.clip(0.88 + 0.12 * (luma / max(0.35, float(np.median(luma[r > 0.14])) if np.any(r > 0.14) else 0.64)), 0.80, 1.04)
    sclera_rgb = np.clip(sclera_rgb * sclera_detail[:, :, None], 0.0, 1.0)

    # 2. Crisp radial iris stroma + collarette + dark limbal ring
    fibers = (
        0.50
        + 0.26 * np.sin(37.0 * theta + 0.6 * np.sin(54.0 * r))
        + 0.14 * np.sin(83.0 * theta + 1.3)
        + 0.10 * np.sin(149.0 * theta + 2.7)
    )
    collarette = np.exp(-((r - 0.068) / 0.016) ** 2)
    radial_grad = np.clip(1.12 - 0.35 * np.clip((r - 0.044) / 0.072, 0.0, 1.0), 0.70, 1.15)
    limbal = 1.0 - 0.62 * np.exp(-((r - 0.114) / 0.011) ** 2)
    iris_rgb = np.clip(
        target_rgb * (0.62 + 0.58 * fibers[:, :, None]) * radial_grad[:, :, None]
        + collarette[:, :, None] * np.array([0.14, 0.10, 0.05], dtype=np.float32).reshape(1, 1, 3),
        0.0,
        1.0,
    )
    iris_rgb = np.clip(iris_rgb * limbal[:, :, None], 0.0, 1.0)

    # 3. Deep black pupil
    pupil_rgb = np.array([0.016, 0.015, 0.018], dtype=np.float32).reshape(1, 1, 3)

    # Composite pupil -> iris -> sclera with smooth anti-aliased transitions
    iris_w = np.clip((r - 0.039) / 0.006, 0.0, 1.0)
    sclera_w = np.clip((r - 0.115) / 0.010, 0.0, 1.0)
    out = pupil_rgb * (1.0 - iris_w[:, :, None]) + iris_rgb * iris_w[:, :, None]
    out = out * (1.0 - sclera_w[:, :, None]) + sclera_rgb * sclera_w[:, :, None]

    # 4. Realistic top-25% upper-eyelid cast shadow gradient darkening top of sclera & iris
    lid_shadow_t = np.clip((dv - 0.012) / 0.115, 0.0, 1.0) ** 1.15
    lid_darken = 1.0 - 0.34 * lid_shadow_t[:, :, None]
    out = np.clip(out * lid_darken, 0.0, 1.0)

    # Tiny circular glint outside the pupil. No box-shaped catchlight over the iris.
    cx_off, cy_off = du - 0.020, dv - 0.022
    catch_d = np.hypot(cx_off / 0.003, cy_off / 0.003)
    catchlight = np.clip(1.0 - catch_d, 0.0, 1.0) * 0.18 * (r > 0.050).astype(np.float32)
    out = np.clip(out + catchlight[:, :, None] * np.array([1.0, 0.98, 0.96], dtype=np.float32).reshape(1, 1, 3), 0.0, 1.0)

    return _pack_numpy_jpeg("MPFBEyeTex", out, colorspace="sRGB", quality=88)


def _seat_brows_clear(brows, human, clearance: float = 0.0013) -> None:
    """Push every brow vertex to at least `clearance` meters along the forehead normal."""
    from mathutils.bvhtree import BVHTree

    if brows is None or human is None or not brows.data.vertices:
        return
    deps = bpy.context.evaluated_depsgraph_get()
    try:
        body_bvh = BVHTree.FromObject(human, deps)
    except Exception:
        return
    try:
        eval_brows = brows.evaluated_get(deps)
        eval_mesh = eval_brows.to_mesh()
    except Exception:
        eval_brows = None
        eval_mesh = None
    mw = brows.matrix_world
    inv_rot = mw.to_3x3().inverted()
    for i, v in enumerate(brows.data.vertices):
        if eval_mesh is not None and i < len(eval_mesh.vertices):
            p = eval_brows.matrix_world @ eval_mesh.vertices[i].co
        else:
            p = mw @ v.co
        loc, normal, _idx, _dist = body_bvh.find_nearest(p, 0.02)
        if loc is None or normal is None:
            continue
        n = Vector(normal)
        if n.length < 1e-8:
            continue
        n.normalize()
        if (p - loc).dot(n) < 0.0:
            n = -n
        signed = (p - loc).dot(n)
        if signed < clearance:
            v.co = v.co + inv_rot @ (n * (clearance - signed))
    if eval_mesh is not None:
        try:
            eval_brows.to_mesh_clear()
        except Exception:
            pass
    brows.data.update()


def _hairline_frame(human):
    """Brow, nose base, and skull center from the posed head. Indices are invalid after helper deletion."""
    mw = human.matrix_world
    pts = [mw @ v.co for v in human.data.vertices]
    if len(pts) < 80:
        return None
    z1 = max(p.z for p in pts)
    z0 = min(p.z for p in pts)
    height = max(1e-4, z1 - z0)
    upper = [p for p in pts if p.z > z1 - 0.16 * height]
    if len(upper) < 40:
        return None
    xs = sorted(p.x for p in upper)
    ys = sorted(p.y for p in upper)
    head_cx = xs[len(xs) // 2]
    head_cy = ys[len(ys) // 2]
    # Eyebrow and nose base from actual face meshes when present, else calibrated stature fractions.
    brow_z = z0 + 0.938 * height
    nose_base_z = z0 + 0.905 * height
    _brows_obj = bpy.data.objects.get("MPFBEyebrows")
    if _brows_obj is not None and _brows_obj.data.vertices:
        _bzs = [(_brows_obj.matrix_world @ v.co).z for v in _brows_obj.data.vertices]
        if _bzs:
            brow_z = sum(_bzs) / len(_bzs)
    else:
        _eyes_obj = bpy.data.objects.get("MPFBEyes")
        if _eyes_obj is not None and _eyes_obj.data.vertices:
            _ezs = [(_eyes_obj.matrix_world @ v.co).z for v in _eyes_obj.data.vertices]
            if _ezs:
                brow_z = max(_ezs) + 0.004
    radii = [math.hypot(p.x - head_cx, p.y - head_cy) for p in upper]
    radii.sort()
    head_r = radii[int(len(radii) * 0.85)]
    return brow_z, nose_base_z, head_cx, head_cy, head_r


def _z_target_hairline(x, brow_z, nose_base_z, head_cx) -> float:
    base = brow_z + 0.96 * (brow_z - nose_base_z)
    return base - 0.014 * min(1.0, ((x - head_cx) / 0.065) ** 2)


def _subdivide_coarse_hairline(hair_obj, head_cy, head_cx) -> None:
    """One Catmull-Clark level plus a front-rim smooth on coarse card hair (< 1200 faces)."""
    if hair_obj is None or len(hair_obj.data.polygons) >= 1200:
        return
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    hair_obj.select_set(True)
    bpy.context.view_layer.objects.active = hair_obj
    mod = hair_obj.modifiers.new(name="HairlineSubsurf", type="SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = 1
    mod.render_levels = 1
    try:
        with bpy.context.temp_override(
            active_object=hair_obj,
            object=hair_obj,
            selected_objects=[hair_obj],
            selected_editable_objects=[hair_obj],
        ):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        if hair_obj.modifiers.get("HairlineSubsurf") is not None:
            hair_obj.modifiers.remove(hair_obj.modifiers["HairlineSubsurf"])
        hair_obj.select_set(False)
        return
    hair_obj.select_set(False)
    hmw = hair_obj.matrix_world
    world = [hmw @ v.co for v in hair_obj.data.vertices]
    bm = bmesh.new()
    bm.from_mesh(hair_obj.data)
    bm.edges.ensure_lookup_table()
    boundary = {v.index for e in bm.edges if e.is_boundary for v in e.verts}
    bm.free()
    front_z = [world[i].z for i in boundary if i < len(world) and world[i].y < head_cy - 0.01 and abs(world[i].x - head_cx) < 0.09]
    if len(front_z) < 4:
        return
    z_rim = min(front_z) + 0.012
    rim = [
        i for i in boundary
        if i < len(world) and world[i].y < head_cy - 0.01 and world[i].z <= z_rim and abs(world[i].x - head_cx) < 0.09
    ]
    if len(rim) < 4:
        return
    bm = bmesh.new()
    bm.from_mesh(hair_obj.data)
    bm.verts.ensure_lookup_table()
    rim_vs = [bm.verts[i] for i in rim if i < len(bm.verts)]
    for _ in range(2):
        updates = {}
        for v in rim_vs:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if len(nbrs) < 2:
                continue
            avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
            updates[v] = v.co.lerp(avg, 0.35)
        for v, co in updates.items():
            v.co = co
    bm.to_mesh(hair_obj.data)
    bm.free()
    hair_obj.data.update()


def _seat_hairline_smoothly(human, hair_obj) -> None:
    """Lower a high front hairline onto the Rule-of-Thirds curve without crushing the bun."""
    frame = _hairline_frame(human)
    if frame is None or hair_obj is None or not hair_obj.data.vertices:
        return
    brow_z, nose_base_z, head_cx, head_cy, _head_r = frame
    _subdivide_coarse_hairline(hair_obj, head_cy, head_cx)
    hmw = hair_obj.matrix_world
    hinv = hmw.inverted()
    world = [hmw @ v.co for v in hair_obj.data.vertices]
    front = [p.z for p in world if p.y < head_cy - 0.025 and abs(p.x - head_cx) < 0.055]
    if len(front) >= 8:
        front.sort()
        current_front_z = front[min(len(front) - 1, int(len(front) * 0.10))]
        # Lift bangs/fringe cleanly above the eyebrows so they never cover the eyes
        if current_front_z <= brow_z + 0.028:
            bangs_pts = [
                p.z for p in world
                if p.y < head_cy - 0.035 and abs(p.x - head_cx) < 0.055 and (brow_z - 0.045) <= p.z < (brow_z + 0.008)
            ]
            if bangs_pts:
                min_bang_z = min(bangs_pts)
                lift = clamp((brow_z + 0.008) - min_bang_z, 0.0, 0.042)
                if lift > 0.001:
                    top_fade = brow_z + 0.040
                    for v, p in zip(hair_obj.data.vertices, world):
                        if p.y < head_cy - 0.025 and abs(p.x - head_cx) < 0.062 and (brow_z - 0.048) <= p.z < top_fade:
                            w = 1.0 if p.z <= brow_z + 0.012 else clamp((top_fade - p.z) / max(1e-4, top_fade - (brow_z + 0.012)), 0.0, 1.0)
                            p.z += lift * w
                            v.co = hinv @ p
                    hair_obj.data.update()
            return
        target_cx = _z_target_hairline(head_cx, brow_z, nose_base_z, head_cx)
        if current_front_z > target_cx + 0.004:
            delta_z = min(0.016, current_front_z - target_cx)
            y0 = head_cy - 0.02
            y1 = head_cy + 0.03
            span = max(1e-4, y1 - y0)
            for v, p in zip(hair_obj.data.vertices, world):
                if p.y >= y1:
                    continue
                # Side locks already below the hairline stay put so they are not dragged onto the cheeks.
                if p.z < _z_target_hairline(p.x, brow_z, nose_base_z, head_cx) - 0.004:
                    continue
                if p.y <= y0:
                    w = 1.0
                else:
                    t = clamp((p.y - y0) / span, 0.0, 1.0)
                    w = 0.5 * (1.0 + math.cos(math.pi * t))
                if w <= 0.0:
                    continue
                p.z -= delta_z * w
                v.co = hinv @ p
            hair_obj.data.update()
    world = [hmw @ v.co for v in hair_obj.data.vertices]
    bm = bmesh.new()
    bm.from_mesh(hair_obj.data)
    bm.edges.ensure_lookup_table()
    boundary = {v.index for e in bm.edges if e.is_boundary for v in e.verts}
    bm.free()
    # The bun's hairline ring sits on the crown (y â‰ˆ head center), not on the forehead.
    frontish = [i for i, p in enumerate(world) if p.y < head_cy + 0.03 and abs(p.x - head_cx) < 0.08]
    if len(frontish) < 8:
        return
    edge_z = sorted(world[i].z for i in frontish)[max(0, len(frontish) // 5)]
    dest_z = brow_z + 0.016
    drop = min(0.016, max(0.0, edge_z - dest_z))
    rim = [i for i in frontish if world[i].z <= edge_z + 0.014]
    if drop <= 0.0 or len(rim) < 4:
        return
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    try:
        body_bvh = BVHTree.FromObject(human, deps)
    except Exception:
        body_bvh = None
    for i in rim:
        v = hair_obj.data.vertices[i]
        p = hmw @ v.co
        p.z -= drop
        if body_bvh is not None:
            loc, normal, _idx, _dist = body_bvh.find_nearest(p, 0.03)
            if loc is not None and normal is not None and Vector(normal).length > 1e-8:
                n = Vector(normal).normalized()
                signed = (p - loc).dot(n)
                if signed < 0.0035:
                    p = loc + n * 0.0035
        v.co = hinv @ p
    hair_obj.data.update()


def _attach_soft_brow_card(human, assets_dir: Path, hair_hex: str, eyebrow_id: str | None, rig=None, out_objects: list | None = None) -> None:
    """Soft blended brow card tinted to the user's hair. Used when photo brows are missing or faint."""
    mpfb_data = assets_dir / "mpfb2" / "data"
    brow_key = str(eyebrow_id or "eyebrow001").strip()
    brow_mhclo = mpfb_data / "eyebrows" / brow_key / f"{brow_key}.mhclo"
    if not brow_mhclo.is_file():
        brow_key = "eyebrow001"
        brow_mhclo = mpfb_data / "eyebrows" / "eyebrow001" / "eyebrow001.mhclo"
    if not brow_mhclo.is_file() or bpy.data.objects.get("MPFBEyebrows") is not None:
        return
    brows = attach_mhclo(human, brow_mhclo, "MPFBEyebrows", rig=rig)
    if rig is None:
        release_object(brows)
    _seat_brows_clear(brows, human, clearance=0.0013)
    assign_material(
        brows,
        _make_blend_hair_material(
            "MPFBEyebrows", hair_hex, brow_mhclo.parent / f"{brow_key}.png", roughness=0.78, alpha_scale=0.92
        ),
    )
    if out_objects is not None:
        out_objects.append(brows)


def _ensure_hair_skull_clearance(human, hair_obj, min_clearance: float = 0.0038) -> None:
    """Ensure hair cards sit cleanly outside the cranium so no strands are buried inside the skull."""
    from mathutils.bvhtree import BVHTree

    if human is None or hair_obj is None or not hair_obj.data.vertices:
        return
    deps = bpy.context.evaluated_depsgraph_get()
    try:
        body_bvh = BVHTree.FromObject(human, deps)
    except Exception:
        return
    hmw = hair_obj.matrix_world
    hinv = hmw.inverted()
    changed = False
    for v in hair_obj.data.vertices:
        p = hmw @ v.co
        loc, normal, _idx, dist = body_bvh.find_nearest(p, 0.025)
        if loc is None or normal is None or Vector(normal).length <= 1e-8:
            continue
        n = Vector(normal).normalized()
        signed = (p - loc).dot(n)
        if signed < min_clearance:
            p = loc + n * min_clearance
            v.co = hinv @ p
            changed = True
    if changed:
        hair_obj.data.update()


def _tighten_long_hair_cards(human, hair_obj) -> None:
    """Pull extreme floating cheek hair cards gently inward while preserving natural crown/side volume."""
    if human is None or hair_obj is None or not hair_obj.data.vertices:
        return
    zs = [(human.matrix_world @ v.co).z for v in human.data.vertices]
    if not zs:
        return
    z0, z1 = min(zs), max(zs)
    height = max(1e-4, z1 - z0)
    head = []
    mw = human.matrix_world
    for v in human.data.vertices:
        p = mw @ v.co
        if p.z > z0 + 0.86 * height:
            head.append(p)
    if len(head) < 24:
        return
    cx = sum(p.x for p in head) / len(head)
    cy = sum(p.y for p in head) / len(head)
    z_lo, z_hi = z0 + 0.84 * height, z0 + 0.93 * height
    radii = [math.hypot(p.x - cx, p.y - cy) for p in head if z_lo <= p.z <= z_hi]
    if not radii:
        return
    radii.sort()
    head_r = radii[min(len(radii) - 1, int(len(radii) * 0.90))]
    limit = head_r + 0.032
    hmw = hair_obj.matrix_world
    hinv = hmw.inverted()
    changed = False
    for v in hair_obj.data.vertices:
        p = hmw @ v.co
        dx, dy = p.x - cx, p.y - cy
        r = math.hypot(dx, dy)
        if z_lo <= p.z <= z_hi and r > limit and abs(dx) > 0.045 and p.y < cy + 0.015:
            scale = limit / r
            p.x = cx + dx * scale
            p.y = cy + dy * scale
            v.co = hinv @ p
            changed = True
    if changed:
        hair_obj.data.update()
    _seat_hairline_smoothly(human, hair_obj)
    _ensure_hair_skull_clearance(human, hair_obj, min_clearance=0.0038)


def _ensure_footwear_toe_clearance(shoes, human, clearance: float = 0.004) -> None:
    """Push closed footwear off the toes and keep at least 4 mm of toe-box air."""
    from mathutils.bvhtree import BVHTree

    if shoes is None or human is None or not shoes.data.vertices:
        return
    deps = bpy.context.evaluated_depsgraph_get()
    try:
        body_bvh = BVHTree.FromObject(human, deps)
    except Exception:
        return
    mw = shoes.matrix_world
    inv = mw.inverted()
    world = [(mw @ v.co) for v in shoes.data.vertices]
    ys = [p.y for p in world]
    zs = [p.z for p in world]
    if not ys or not zs:
        return
    z_foot_max = min(zs) + 0.095
    y_front = min(ys)
    y_span = max(ys) - y_front
    y_cut = y_front + 0.42 * y_span
    for v, p in zip(shoes.data.vertices, world):
        if p.z > z_foot_max:
            continue
        loc, _no, _idx, dist = body_bvh.find_nearest(p, 0.02)
        if loc is None:
            continue
        n = mw.to_3x3() @ v.normal
        if n.length < 1e-6:
            n = Vector((p.x, p.y, 0.0))
        if n.length < 1e-6:
            continue
        n.normalize()
        signed = (p - loc).dot(n)
        target = clearance if p.y <= y_cut else 0.0025
        if signed < target:
            push = min(0.009, target - signed)
            v.co = inv @ (p + n * push)
    shoes.data.update()


def add_mpfb_face_assets(
    human,
    assets_dir: Path,
    eye_hex: str,
    hair_hex: str,
    eyebrow_id: str | None = None,
    gender: str = "female",
    brows_occluded: bool = False,
    rig=None,
    out_objects: list | None = None,
):
    mpfb_data = assets_dir / "mpfb2" / "data"
    eye_mhclo = mpfb_data / "eyes" / "high-poly" / "high-poly.mhclo"
    if not eye_mhclo.is_file():
        return False
    eyes = attach_mhclo(human, eye_mhclo, "MPFBEyes", rig=rig)
    if rig is None:
        release_object(eyes)
    _strip_eye_cornea_shell(eyes)
    eye_tex = _pick_eye_texture(mpfb_data / "eyes" / "materials", eye_hex)
    eye_mat = make_material("MPFBEyes", eye_hex, 0.05, specular=0.55)
    nt = eye_mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.25
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if eye_tex is not None:
        try:
            img = _enhance_eye_texture(eye_tex, eye_hex)
        except Exception:
            img = bpy.data.images.load(str(eye_tex))
            cap_image(img, 1024)
            img.pack()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    assign_material(eyes, eye_mat)
    for poly in eyes.data.polygons:
        poly.use_smooth = True
    if out_objects is not None:
        out_objects.append(eyes)

    # Fit the brow card on the base mesh before subdivision. Photo brows remain; the card
    # is what keeps low-contrast atlas brows from reading as shaved.
    _attach_soft_brow_card(human, assets_dir, hair_hex, eyebrow_id, rig=rig, out_objects=out_objects)

    # Eyelashes: gender-appropriate single non-overlapping upper-lid ribbon with alphaMode="BLEND"
    lash_mhclo = mpfb_data / "eyelashes" / "eyelashes01" / "eyelashes01.mhclo"
    if lash_mhclo.is_file():
        lashes = attach_mhclo(human, lash_mhclo, "MPFBEyelashes", rig=rig)
        if rig is None:
            release_object(lashes)
        _strip_lower_eyelash_faces(lashes)
        lash_alpha = 0.48 if str(gender).lower() == "male" else 0.86
        assign_material(
            lashes,
            _make_blend_hair_material(
                "MPFBEyelashes", hair_hex, lash_mhclo.parent / "eyelashes01.png", roughness=0.68, alpha_scale=lash_alpha
            ),
        )
        if out_objects is not None:
            out_objects.append(lashes)
    return True


def add_eyes(body, eye_hex):
    ensure_object_mode()
    mat = make_material("MPFBEyes", eye_hex, 0.18, specular=0.35)
    radius = max(0.008, body.head_r * 0.11)
    for side, name in ((-1, "MPFBEye.L"), (1, "MPFBEye.R")):
        point = body.eye_points()[side]
        # Sit the sphere in the socket with the front cap toward -Y.
        loc = (point[0], point[1] + radius * 0.35, point[2])
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=16, ring_count=10, radius=radius, location=loc
        )
        eye = bpy.context.active_object
        eye.name = name
        assign_material(eye, mat)
        for poly in eye.data.polygons:
            poly.use_smooth = True


def _attach_sunglasses(human, landmarks):
    eyes = sorted(landmarks.get(key) for key in ("eye_l", "eye_r") if key in landmarks)
    if len(eyes) != 2:
        return
    (left_x, left_z), (right_x, right_z) = eyes
    span = right_x - left_x
    if not 0.038 <= span <= 0.085:
        return
    center_x = (left_x + right_x) * 0.5
    center_z = (left_z + right_z) * 0.5
    face_band = [
        v.co for v in human.data.vertices
        if abs(v.co.x - center_x) < span and abs(v.co.z - center_z) < 0.016
    ]
    if not face_band:
        return
    front_y = min(co.y for co in face_band) - 0.006
    rx, rz = 0.46 * span, 0.32 * span
    vertices, faces, lens_faces = [], [], []

    def depth(x):
        return front_y + 0.009 * ((x - center_x) / span) ** 2

    def add_bar(a, b, thickness):
        start = len(vertices)
        _axis, cross, up = _basis(tuple(b[i] - a[i] for i in range(3)))
        for point in (a, b):
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vertices.append(tuple(point[i] + thickness * (u * cross[i] + v * up[i]) for i in range(3)))
        faces.extend(_tube_faces(start, 2, 4))
        faces.extend([(start + 3, start + 2, start + 1, start), tuple(range(start + 4, start + 8))])

    steps = 24
    for eye_x, eye_z in eyes:
        start = len(vertices)
        for inset in (0.0, 0.0024):
            for i in range(steps):
                angle = 2.0 * math.pi * i / steps
                c, s = math.cos(angle), math.sin(angle)
                x = eye_x + (rx - inset) * math.copysign(abs(c) ** 0.55, c)
                z = eye_z + (rz - inset) * math.copysign(abs(s) ** 0.55, s)
                vertices.append((x, depth(x) + inset * 0.4, z))
        faces.extend(_tube_faces(start, 2, steps))
        lens_faces.append(len(faces))
        faces.append(tuple(range(start + steps, start + 2 * steps)))

    z_bridge = center_z + rz * 0.42
    inner_left, inner_right = left_x + rx - 0.001, right_x - rx + 0.001
    add_bar((inner_left, depth(inner_left), z_bridge), (inner_right, depth(inner_right), z_bridge), 0.0018)
    for side, (x, z) in zip((-1, 1), eyes):
        x_outer = x + side * rx
        add_bar((x_outer, depth(x_outer), z + rz * 0.46),
                (x_outer - side * 0.004, front_y + 0.106, z + rz * 0.15), 0.002)

    mesh = bpy.data.meshes.new("Sunglasses")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(make_material("SunglassesFrame", "#141519", 0.31, specular=0.40))
    mesh.materials.append(make_material("SunglassesLenses", "#24272b", 0.17, specular=0.46))
    for index in lens_faces:
        mesh.polygons[index].material_index = 1
    mesh.update()
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("MPFBSunglasses", mesh))


def shift_all(dx, dy, dz):
    for obj in meshes():
        bake_world(obj)
        for vert in obj.data.vertices:
            vert.co.x += dx
            vert.co.y += dy
            vert.co.z += dz
        obj.data.update()


def _world_points(obj):
    matrix = obj.matrix_world
    return [matrix @ vert.co for vert in obj.data.vertices]


def final_place(body=None):
    if body is None:
        body = bpy.data.objects.get("MPFBHuman")
    if body is None:
        candidates = [obj for obj in meshes() if obj.type == "MESH"]
        body = max(candidates, key=lambda obj: len(obj.data.vertices), default=None)
    all_meshes = meshes()
    if body is None or not all_meshes:
        return (0.0, 0.0, 0.0)
    body_pts = _world_points(body)
    cx = 0.5 * (min(p.x for p in body_pts) + max(p.x for p in body_pts))
    cy = 0.5 * (min(p.y for p in body_pts) + max(p.y for p in body_pts))
    zmin = min(p.z for obj in all_meshes for p in _world_points(obj))
    shift_all(-cx, -cy, -zmin)
    return (-cx, -cy, -zmin)


def add_studio_lights(human) -> None:
    """Calibrated 3-point glTF studio light rig (warm 5200K key 35 deg high/40 deg right, 40% 6500K fill, rim separator)."""
    pts = _world_points(human)
    if not pts:
        return
    z_mid = 0.55 * max(p.z for p in pts) + 0.45 * min(p.z for p in pts)
    target = Vector((0.0, 0.0, z_mid))

    def _add_light(name: str, ltype: str, loc: tuple[float, float, float], energy: float, color: tuple[float, float, float]):
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "SPOT":
            ldata.spot_size = math.radians(65)
            ldata.spot_blend = 0.48
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        direction = target - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(lobj)

    el_key = math.radians(35.0)
    az_key = math.radians(40.0)
    key_dist = 2.8
    key_loc = (
        key_dist * math.cos(el_key) * math.sin(az_key),
        -key_dist * math.cos(el_key) * math.cos(az_key),
        z_mid + key_dist * math.sin(el_key),
    )
    # Key: soft warm 5200K; Fill: cool 6500K; Rim: crisp back-top separator (SUN avoids Watt->candela explosion)
    _add_light("StudioKey", "SUN", key_loc, 0.65, (1.0, 0.93, 0.85))
    _add_light("StudioFill", "SUN", (-2.1, -1.9, z_mid + 0.55), 0.28, (0.91, 0.95, 1.0))
    _add_light("StudioRim", "SUN", (0.65, 2.2, z_mid + 1.35), 0.40, (0.98, 0.99, 1.0))


def _macro_value(morph, default=0.5):
    return clamp(0.5 + 0.5 * clamp(morph, -1.0, 1.0), 0.0, 1.0)


def create_mpfb_human(
    gender,
    measurements,
    body_morphs,
    age=None,
    body_shape=None,
    side_profile=None,
    face_morphs=None,
    face_profile=None,
    *,
    assets_dir=None,
    face_asymmetry=None,
    brow_metrics=None,
):
    height_cm = fnum(measurements, "height_cm", 0.0)
    if height_cm < 80:
        height_cm = 175.0 if gender == "male" else 165.0
    chest = fnum(measurements, "chest_cm", 0.0)
    waist = fnum(measurements, "waist_cm", 0.0)
    if gender == "female" and chest > 40 and waist > 30:
        cup = clamp((chest - waist) / 40.0, 0.22, 0.85)
    elif gender == "male":
        cup = 0.2
    else:
        cup = 0.45
    mpfb_age, mpfb_firm = anatomy_morphs.map_age_macro(age)
    macro = {
        "gender": 0.0 if gender == "female" else 1.0,
        "age": mpfb_age,
        "muscle": _macro_value(fnum(body_morphs, "muscle", 0.0)),
        "weight": _macro_value(fnum(body_morphs, "weight", 0.0)),
        "proportions": _macro_value(fnum(body_morphs, "proportions", 0.0)),
        "height": clamp((height_cm - 145.0) / 60.0, 0.0, 1.0),
        "cupsize": cup,
        "firmness": mpfb_firm,
        "race": {"asian": 0.33, "caucasian": 0.34, "african": 0.33},
    }

    human = None
    used_cache = False
    cache_blend = (Path(assets_dir) / "cache" / "hm08_base.blend") if assets_dir else None
    if cache_blend is not None and cache_blend.is_file():
        try:
            bpy.ops.wm.open_mainfile(filepath=str(cache_blend))
            cand = bpy.data.objects.get("MPFBHuman")
            if cand is not None and cand.type == "MESH":
                human = cand
                used_cache = True
        except Exception:
            human = None
            used_cache = False

    human_service = _mpfb_symbol("services.humanservice", "HumanService")
    target_service = _mpfb_symbol("services.targetservice", "TargetService")

    if human is None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        human_service = _mpfb_symbol("services.humanservice", "HumanService")
        target_service = _mpfb_symbol("services.targetservice", "TargetService")
        kwargs = {
            "mask_helpers": True,
            "detailed_helpers": True,
            "extra_vertex_groups": True,
            "feet_on_ground": True,
            "macro_detail_dict": macro,
        }
        try:
            human = human_service.create_human(scale=0.1, **kwargs)
        except TypeError:
            human = human_service.create_human(scale_factor=0.1, **kwargs)
        human.name = "MPFBHuman"

    anatomy_morphs.apply_mpfb_body_targets(
        human,
        target_service,
        body_morphs,
        body_shape=body_shape,
        side_profile=side_profile,
        measurements=measurements,
        gender=gender,
        age=age,
        macro_details=(macro if used_cache else None),
        assets_dir=assets_dir,
    )
    _fit_mpfb_measure_targets(human, measurements, height_cm)
    loaded_face = anatomy_morphs.apply_mpfb_face_targets(
        human,
        target_service,
        face_morphs or {},
        face_profile=face_profile,
        age=age,
        face_asymmetry=face_asymmetry,
        brow_metrics=brow_metrics,
        gender=gender,
        assets_dir=assets_dir,
    )
    return human, height_cm, human_service, loaded_face


def _fit_mpfb_measure_targets(human, measurements, height_cm):
    req = {
        "waist": fnum(measurements, "waist_cm", 0.0),
        "hip": fnum(measurements, "hip_cm", 0.0),
        "chest": fnum(measurements, "chest_cm", 0.0),
        "thigh": fnum(measurements, "thigh_cm", 0.0),
    }
    if not any(v >= 25.0 for v in req.values()):
        return

    target_service = _mpfb_symbol("services.targetservice", "TargetService")
    body_ids = _verts_in_group(human, ["body"])
    target_h = height_cm / 100.0

    keys = {}
    pair_defs = {
        "waist": ("measure-waist-circ-incr", "measure-waist-circ-decr"),
        "hip": ("measure-hips-circ-incr", "measure-hips-circ-decr"),
        "chest": ("measure-bust-circ-incr", "measure-bust-circ-decr"),
        "thigh": ("measure-thigh-circ-incr", "measure-thigh-circ-decr"),
    }
    for key, (incr_name, decr_name) in pair_defs.items():
        if req[key] < 25.0:
            continue
        incr_path = target_service.target_full_path(incr_name)
        decr_path = target_service.target_full_path(decr_name)
        if incr_path and decr_path:
            sk_incr = target_service.load_target(human, incr_path, weight=0.0, name=incr_name)
            sk_decr = target_service.load_target(human, decr_path, weight=0.0, name=decr_name)
            sk_incr.slider_max = 2.5
            sk_decr.slider_max = 2.5
            keys[key] = (sk_incr, sk_decr)

    if not keys:
        return

    weights = {key: 0.0 for key in keys}
    inseam_cm = fnum(measurements, "inseam_cm", 0.0)
    for _step in range(6):
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = human.evaluated_get(depsgraph)
        eval_verts = eval_obj.data.vertices
        vs = [eval_verts[i] for i in body_ids] if len(body_ids) >= 100 else list(eval_verts)
        z0 = min(v.co.z for v in vs)
        eval_h = max(1e-4, max(v.co.z for v in vs) - z0)
        full_zs = [v.co.z for v in eval_verts]
        full_h = max(1e-4, max(full_zs) - min(full_zs))
        post_inseam_h = full_h
        if inseam_cm >= 40.0:
            current_inseam = 0.40 * full_h * 100.0
            if current_inseam >= 1.0:
                in_fac = clamp(inseam_cm / current_inseam, 0.90, 1.10)
                post_inseam_h = full_h * (1.0 + 0.46 * (in_fac - 1.0))
        scale = target_h / max(1e-4, post_inseam_h)
        half = 0.22 * (eval_h / 1.70)

        measured = {}
        for name, frac in (("waist", 0.615), ("hip", 0.510), ("chest", 0.725)):
            if name not in keys:
                continue
            zc = z0 + frac * eval_h
            band_r = 0.05 / max(0.5, scale)
            stats = _band_stats(vs, zc - band_r, zc + band_r, lambda v, half=half: abs(v.co.x) < half)
            if stats:
                measured[name] = stats[2] * scale * 100.0
        if "thigh" in keys:
            thigh_z = z0 + 0.40 * eval_h
            band_r = 0.04 / max(0.5, scale)
            thigh_circs = []
            for side in (-1, 1):
                stats = _band_stats(
                    vs,
                    thigh_z - band_r,
                    thigh_z + band_r,
                    lambda v, side=side, eval_h=eval_h: v.co.x * side > 0.03 * (eval_h / 1.70) and abs(v.co.x) < 0.26 * (eval_h / 1.70),
                )
                if stats:
                    thigh_circs.append(stats[2] * scale * 100.0)
            if thigh_circs:
                measured["thigh"] = sum(thigh_circs) / len(thigh_circs)

        if measured and all(abs(req[k] - measured[k]) <= 1.0 for k in measured):
            break

        for name, current_cm in measured.items():
            diff = req[name] - current_cm
            if abs(diff) <= 0.4:
                continue
            gain = 9.0 if name != "thigh" else 7.0
            delta_w = clamp(diff / gain, -1.0, 1.0)
            min_w = -0.48 if name == "chest" else (-0.65 if name == "waist" else -0.90)
            weights[name] = clamp(weights[name] + delta_w, min_w, 2.5)
            sk_incr, sk_decr = keys[name]
            if weights[name] >= 0.0:
                sk_incr.value = weights[name]
                sk_decr.value = 0.0
            else:
                sk_incr.value = 0.0
                sk_decr.value = -weights[name]


CUT_GAP = {
    "skinny": (0.008, 0.007, 0.008, 0.010),
    "slim": (0.014, 0.013, 0.014, 0.016),
    "straight": (0.020, 0.020, 0.020, 0.020),
    "bootcut": (0.036, 0.022, 0.016, 0.018),
    "relaxed": (0.028, 0.030, 0.032, 0.030),
    "wide": (0.048, 0.050, 0.052, 0.040),
}
TOP_SPEC = {
    "tank_top": {"hem": 0.57, "collar": 0.825, "ease": 0.015, "sleeve": "none"},
    "tshirt_fitted": {"hem": 0.56, "collar": 0.845, "ease": 0.017, "sleeve": "short"},
    "tshirt_relaxed": {"hem": 0.55, "collar": 0.845, "ease": 0.032, "sleeve": "short"},
    "longsleeve_tee": {"hem": 0.56, "collar": 0.845, "ease": 0.018, "sleeve": "long"},
    "button_shirt": {"hem": 0.54, "collar": 0.850, "ease": 0.024, "sleeve": "long"},
    "hoodie_sweater": {"hem": 0.55, "collar": 0.845, "ease": 0.040, "sleeve": "long", "hood": True},
}
_GAP_KNOTS = (0.0, 0.35, 0.62, 1.0)


def _gap_at(cut, t):
    return _sample_curve(_GAP_KNOTS, CUT_GAP.get(cut, CUT_GAP["straight"]), t)


def _body_cloud(obj):
    ids = _verts_in_group(obj, ["body"])
    if len(ids) < 100:
        ids = [vert.index for vert in obj.data.vertices]
    cloud = []
    for index in ids:
        co = obj.data.vertices[index].co
        cloud.append((index, co.x, co.y, co.z))
    return cloud


def _cloud_span(cloud):
    z0 = min(p[3] for p in cloud)
    z1 = max(p[3] for p in cloud)
    return z0, max(1e-4, z1 - z0)


def _median_axis(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _slice_points(cloud, z, band, pred):
    return [p for p in cloud if abs(p[3] - z) <= band and pred(p)]


def _angular_ring(slice_pts, cx, cy, z, gap, segs):
    ring = []
    if not slice_pts:
        return ring
    for step in range(segs):
        ang = 2.0 * math.pi * step / segs
        dx, dy = math.cos(ang), math.sin(ang)
        sector = []
        nearest = slice_pts[0]
        nearest_da = 1e9
        for point in slice_pts:
            vx, vy = point[1] - cx, point[2] - cy
            da = abs((math.atan2(vy, vx) - ang + math.pi) % (2.0 * math.pi) - math.pi)
            if da < nearest_da:
                nearest_da = da
                nearest = point
            if da <= math.pi / segs:
                sector.append(math.hypot(vx, vy))
        if sector:
            radius = max(sector)
        else:
            radius = math.hypot(nearest[1] - cx, nearest[2] - cy)
        radius = max(0.012, radius)
        px = cx + dx * (radius + gap)
        py = cy + dy * (radius + gap)
        ring.append((nearest[0], px, py, z, px - nearest[1], py - nearest[2], z - nearest[3]))
    return ring


def _tube_faces(start, n_rings, segs):
    faces = []
    for ring_i in range(n_rings - 1):
        for step in range(segs):
            a = start + ring_i * segs + step
            b = start + ring_i * segs + (step + 1) % segs
            c = start + (ring_i + 1) * segs + (step + 1) % segs
            d = start + (ring_i + 1) * segs + step
            faces.append((a, b, c, d))
    return faces


def _crotch_z(cloud, z0, height):
    scale = height / 1.70
    z = z0 + 0.53 * height
    limit = z0 + 0.41 * height
    step = 0.008 * height
    while z >= limit:
        band = [p for p in cloud if abs(p[3] - z) < 0.010 * height and abs(p[1]) < 0.24 * scale]
        mid = [p for p in band if abs(p[1]) < 0.014 * scale]
        left = [p for p in band if p[1] < -0.020 * scale]
        right = [p for p in band if p[1] > 0.020 * scale]
        if left and right and len(mid) <= 1:
            return min(z0 + 0.50 * height, z + 0.012 * height)
        z -= step
    return z0 + 0.47 * height


def _narrow_z(cloud, z0, height, z_a, z_b):
    best_z = (z_a + z_b) * 0.5
    best_r = None
    z = z_a
    while z <= z_b:
        band = [p for p in cloud if abs(p[3] - z) < 0.02 * height and abs(p[1]) < 0.22 * (height / 1.70)]
        if len(band) >= 8:
            cx = _median_axis([p[1] for p in band])
            cy = _median_axis([p[2] for p in band])
            radius = _median_axis([math.hypot(p[1] - cx, p[2] - cy) for p in band])
            if best_r is None or radius < best_r:
                best_r = radius
                best_z = z
        z += 0.02 * height
    return best_z


def build_closed_pants(cloud, cut, rise, length, *, join_legs=False, product_fit=None, measurements=None):
    segs = 16
    z0, height = _cloud_span(cloud)
    crotch = _crotch_z(cloud, z0, height)
    ankle = z0 + 0.055 * height
    waist = _narrow_z(cloud, z0, height, crotch + 0.03 * height, crotch + 0.18 * height)
    if length == "shorts":
        hem = crotch - 0.18 * height
    elif length == "cropped":
        hem = ankle + 0.42 * (crotch - ankle)
    elif length == "ankle":
        hem = ankle + 0.01
    elif length == "extra_long":
        hem = max(z0 + 0.012, ankle - 0.040 * (height / 1.70))
    else:
        hem = max(z0 + 0.012, ankle - 0.012)
    hem = min(hem, crotch - 0.08)
    if rise == "low_rise":
        rise_z = crotch + 0.055 * height
    elif rise == "high_rise":
        rise_z = min(z0 + 0.72 * height, waist + 0.055 * height)
    else:
        rise_z = waist
    rise_z = max(rise_z, crotch + 0.035 * height)
    if length != "shorts":
        product_inseam = fnum(product_fit, "product_inseam_cm")
        product_length = fnum(product_fit, "product_length_cm")
        if product_inseam > 0:
            hem = clamp(crotch - product_inseam / 100.0, z0 + 0.012, crotch - 0.08)
        elif product_length > 0:
            hem = clamp(rise_z - product_length / 100.0, z0 + 0.012, crotch - 0.08)

    def product_gap(region):
        size = fnum(product_fit, f"product_{region}_cm")
        body_size = fnum(measurements, f"{region}_cm")
        if size > 0 and body_size > 0:
            return clamp((size - body_size) / (200.0 * math.pi), 0.0, 0.065)
        return 0.0

    hip_gap, waist_gap = product_gap("hip"), product_gap("waist")
    verts = []
    faces = []
    covered = []
    leg_rings = 10
    leg_tops = []
    leg_top_z = crotch - 0.015 * height if join_legs else crotch + 0.025 * height
    for side in (-1, 1):
        start = len(verts)
        for step in range(leg_rings):
            t = step / (leg_rings - 1)
            z = hem + t * (leg_top_z - hem)
            band = _slice_points(
                cloud,
                z,
                0.03 * height,
                lambda p, side=side: p[1] * side > 0.02 and abs(p[1]) < 0.26,
            )
            if len(band) < 6:
                cx, cy, radius = side * 0.11 * (height / 1.70), 0.0, 0.055 * (height / 1.70)
                dummy = (band[0][0] if band else cloud[0][0], cx, cy, z)
                band = [dummy]
            else:
                cx = _median_axis([p[1] for p in band])
                cy = _median_axis([p[2] for p in band])
            gap = _gap_at(cut, t)
            if join_legs and cut == "straight":
                # Give denim room around the knee so it hangs past the joint.
                gap += 0.009 * math.exp(-((t - 0.46) / 0.22) ** 2)
            ring = _angular_ring(band, cx, cy, z, gap, segs)
            if join_legs:
                # Keep the two leg surfaces from crossing at the inseam.
                ring = [
                    (index, side * max(0.003, side * x), y, zz,
                     dx + side * max(0.0, 0.003 - side * x), dy, dz)
                    for index, x, y, zz, dx, dy, dz in ring
                ]
            verts.extend(ring)
            if 0.08 < t < 0.96:
                covered.extend(p[0] for p in band)
        faces.extend(_tube_faces(start, leg_rings, segs))
        leg_tops.append(start + (leg_rings - 1) * segs)

    if join_legs:
        left, right = leg_tops
        quarter, three_quarters = segs // 4, 3 * segs // 4
        outer = (
            list(range(right, right + quarter + 1))
            + list(range(left + quarter, left + three_quarters + 1))
            + list(range(right + three_quarters, right + segs))
        )
        for step in range(segs // 2):
            left_a = left + (three_quarters + step) % segs
            left_b = left + (three_quarters + step + 1) % segs
            right_a = right + three_quarters - step
            right_b = right_a - 1
            faces.append((left_a, left_b, right_b, right_a))
        segs = len(outer)

    hip_rings = 7
    start = len(verts)
    hip_start_z = crotch + 0.03 * height if join_legs else crotch - 0.02 * height
    for step in range(hip_rings):
        t = step / (hip_rings - 1)
        z = lerp(hip_start_z, rise_z, t)
        band = _slice_points(cloud, z, 0.035 * height, lambda p: abs(p[1]) < 0.28)
        if len(band) < 8:
            band = _slice_points(cloud, z, 0.06 * height, lambda p: abs(p[1]) < 0.32)
        if not band:
            continue
        cx = _median_axis([p[1] for p in band])
        cy = _median_axis([p[2] for p in band])
        cut_gap = _gap_at(cut, 1.0)
        default_gap = lerp(0.65 * cut_gap, 0.007 + 0.10 * cut_gap, t) if join_legs else cut_gap + 0.012
        gap = max(default_gap, lerp(hip_gap, waist_gap, t))
        ring = _angular_ring(band, cx, cy, z, gap, segs)
        if len(ring) == segs:
            verts.extend(ring)
            if 0.05 < t < 0.92:
                covered.extend(p[0] for p in band)
    hip_count = (len(verts) - start) // segs
    if join_legs and hip_count:
        for step, lower in enumerate(outer):
            nxt = (step + 1) % segs
            faces.append((lower, outer[nxt], start + nxt, start + step))
    if hip_count >= 2:
        faces.extend(_tube_faces(start, hip_count, segs))
    return verts, faces, sorted(set(covered)), hem, rise_z


def _arm_ends(cloud, z0, height, side):
    scale = height / 1.70
    shoulder_band = [
        p for p in cloud if p[3] > z0 + 0.74 * height and p[1] * side > 0.08 * scale and abs(p[1]) < 0.32 * scale
    ]
    if len(shoulder_band) < 6:
        shoulder = (side * 0.18 * scale, -0.02 * scale, z0 + 0.80 * height)
    else:
        shoulder = (
            _median_axis([p[1] for p in shoulder_band]),
            _median_axis([p[2] for p in shoulder_band]),
            _median_axis([p[3] for p in shoulder_band]),
        )
    upper = [p for p in cloud if z0 + 0.42 * height < p[3] < shoulder[2] - 0.04]
    max_x = max((p[1] * side for p in upper), default=0.0)
    cands = [p for p in upper if p[1] * side > max(0.24 * scale, max_x - 0.08 * scale)]
    if not cands:
        wrist = (side * 0.42 * scale, 0.02 * scale, z0 + 0.56 * height)
    else:
        wrist_p = max(cands, key=lambda p: dist3((p[1], p[2], p[3]), shoulder))
        wrist = (wrist_p[1], wrist_p[2], wrist_p[3])
    return shoulder, wrist


def _arm_elbow(cloud, shoulder, wrist, side):
    sh_x = shoulder[0] * side
    wr_x = wrist[0] * side
    arm_len = max(0.20, dist3(shoulder, wrist))
    x_min = max(sh_x + 0.06, lerp(sh_x, wr_x, 0.22))
    z_min = lerp(wrist[2], shoulder[2], 0.28)
    z_max = shoulder[2] - 0.04
    max_dev = 0.22 * arm_len
    cands = [
        p
        for p in cloud
        if p[1] * side > x_min
        and z_min < p[3] < z_max
        and 0.35 <= _segment_t((p[1], p[2], p[3]), shoulder, wrist)[0] <= 0.65
        and _point_line_dist((p[1], p[2], p[3]), shoulder, wrist) <= max_dev
    ]
    if not cands:
        return tuple(lerp(shoulder[i], wrist[i], 0.48) for i in range(3))
    ep = max(cands, key=lambda p: _point_line_dist((p[1], p[2], p[3]), shoulder, wrist))
    if _point_line_dist((ep[1], ep[2], ep[3]), shoulder, wrist) < 0.01:
        return tuple(lerp(shoulder[i], wrist[i], 0.48) for i in range(3))
    return (ep[1], ep[2], ep[3])


def _sleeve_tube(cloud, z0, height, side, gap, t_end, segs, *, arm_cloud=None):
    shoulder, wrist = _arm_ends(cloud, z0, height, side)
    fitted = arm_cloud is not None
    steps = 5 if t_end < 0.5 else 8
    rings = []
    covered = []
    for step in range(steps):
        progress = step / (steps - 1)
        # The first sleeve ring sits beyond the shoulder. The torso's armhole
        # supplies the shoulder cap when the two surfaces are sewn together.
        t = lerp(0.18, t_end, progress) if fitted else t_end * progress
        origin = tuple(lerp(shoulder[i], wrist[i], t) for i in range(3))
        axis = tuple(wrist[i] - shoulder[i] for i in range(3))
        uu, vv, ww = _basis(axis)
        near = []
        for point in (arm_cloud if fitted else cloud):
            if point[1] * side < 0.06:
                continue
            if _point_axis_dist((point[1], point[2], point[3]), origin, axis) > 0.07:
                continue
            if fitted and abs(sum((point[i + 1] - origin[i]) * uu[i] for i in range(3))) > 0.022:
                continue
            if dist3((point[1], point[2], point[3]), origin) > 0.08:
                continue
            near.append(point)
        if len(near) < 4:
            radius = 0.04 * (height / 1.70)
            bind = min(cloud, key=lambda p: dist3((p[1], p[2], p[3]), origin))
        else:
            if fitted and progress > 0.25:
                # Follow the cross-section of the arm instead of flaring around
                # an off-centre shoulder-to-wrist line.
                offsets = []
                for direction in (vv, ww):
                    projected = [sum((p[i + 1] - origin[i]) * direction[i] for i in range(3)) for p in near]
                    offsets.append(clamp(0.5 * (min(projected) + max(projected)), -0.020, 0.020))
                origin = tuple(origin[i] + offsets[0] * vv[i] + offsets[1] * ww[i] for i in range(3))
            radii = sorted(_point_axis_dist((p[1], p[2], p[3]), origin, axis) for p in near)
            radius = radii[int((len(radii) - 1) * 0.98)] if fitted else radii[-1]
            bind = min(near, key=lambda p: dist3((p[1], p[2], p[3]), origin))
            if 0.05 < t < 0.82:
                covered.extend(p[0] for p in near)
        ease = lerp(gap, gap * 0.48, progress) if fitted else gap
        ring = []
        for step_s in range(segs):
            ang = 2.0 * math.pi * step_s / segs
            offset = tuple((vv[i] * math.cos(ang) + ww[i] * math.sin(ang)) * (radius + ease) for i in range(3))
            pos = tuple(origin[i] + offset[i] for i in range(3))
            ring.append(
                (
                    bind[0],
                    pos[0],
                    pos[1],
                    pos[2],
                    pos[0] - bind[1],
                    pos[1] - bind[2],
                    pos[2] - bind[3],
                )
            )
        rings.append(ring)
    return rings, covered


def _sew_sleeve(verts, faces, armhole, rings):
    """Join the sleeve rings to the existing torso boundary vertices."""
    count = len(armhole)
    first_ring = rings[0]
    # Choose the seam direction and rotation with the least twist.
    order = min(
        ([(shift + direction * i) % count for i in range(count)]
         for shift in range(count) for direction in (1, -1)),
        key=lambda indices: sum(
            dist3(verts[torso_index][1:4], first_ring[sleeve_index][1:4]) ** 2
            for torso_index, sleeve_index in zip(armhole, indices)
        ),
    )
    start = len(verts)
    for ring in rings:
        verts.extend(ring[i] for i in order)
    for i, a in enumerate(armhole):
        j = (i + 1) % count
        faces.append((a, armhole[j], start + j, start + i))
    faces.extend(_tube_faces(start, len(rings), count))


def build_closed_top(cloud, top_id, *, torso_cloud=None, arm_cloud=None, ease_scale=1.0, sleeve_length=None):
    spec = TOP_SPEC.get(top_id, TOP_SPEC["tshirt_fitted"])
    segs = 16
    z0, height = _cloud_span(cloud)
    hem = z0 + spec["hem"] * height
    collar = z0 + spec["collar"] * height
    ease = spec["ease"] * ease_scale
    sleeve = spec["sleeve"]
    if sleeve != "none" and sleeve_length:
        sleeve = sleeve_length
    verts = []
    faces = []
    covered = []
    n_rings = 9
    start = 0
    torso_points = torso_cloud or cloud
    for step in range(n_rings):
        t = step / (n_rings - 1)
        z = hem + t * (collar - hem)
        band_width = lerp(0.03, 0.01, t) if torso_cloud else 0.03
        band = _slice_points(torso_points, z, band_width * height, lambda p: abs(p[1]) < 0.23 * (height / 1.70))
        if len(band) < 8:
            band = _slice_points(torso_points, z, 0.05 * height, lambda p: abs(p[1]) < 0.28)
        if len(band) < 4:
            continue
        cx = _median_axis([p[1] for p in band])
        cy = _median_axis([p[2] for p in band])
        ring = _angular_ring(band, cx, cy, z, ease, segs)
        if len(ring) != segs:
            continue
        verts.extend(ring)
        if 0.06 < t < 0.9:
            covered.extend(p[0] for p in band)
    made = len(verts) // segs
    sewn = arm_cloud is not None and sleeve != "none" and made >= 6
    armholes = {}
    if made >= 2:
        faces.extend(_tube_faces(start, made, segs))
    if sewn:
        lower, upper = made - 5, made - 2
        omitted_faces = set()
        for side, center in ((1, 0), (-1, segs // 2)):
            columns = [(center + offset) % segs for offset in range(-2, 3)]
            omitted_faces.update(row * segs + col for row in range(lower, upper) for col in columns[:-1])
            armholes[side] = (
                [lower * segs + col for col in columns]
                + [row * segs + columns[-1] for row in range(lower + 1, upper)]
                + [upper * segs + col for col in reversed(columns)]
                + [row * segs + columns[0] for row in range(upper - 1, lower, -1)]
            )
        faces = [face for i, face in enumerate(faces) if i not in omitted_faces]
    if sleeve != "none":
        if sewn:
            t_end = {"short": 0.36, "three_quarter": 0.68}.get(sleeve, 0.87)
        else:
            t_end = 0.42 if sleeve == "short" else 0.9
        for side in (-1, 1):
            armhole = armholes.get(side)
            sleeve_segs = len(armhole) if armhole else 10
            rings, arm_ids = _sleeve_tube(
                cloud, z0, height, side, ease + 0.006, t_end, sleeve_segs,
                arm_cloud=arm_cloud if sewn else None,
            )
            if len(rings) < 2:
                continue
            if armhole:
                _sew_sleeve(verts, faces, armhole, rings)
            else:
                s0 = len(verts)
                for ring in rings:
                    verts.extend(ring)
                faces.extend(_tube_faces(s0, len(rings), sleeve_segs))
            covered.extend(arm_ids)
    if spec.get("hood"):
        head = [p for p in cloud if p[3] > z0 + 0.84 * height]
        if len(head) > 20:
            cx = _median_axis([p[1] for p in head])
            cy = _median_axis([p[2] for p in head])
            cz = _median_axis([p[3] for p in head])
            back = [p for p in head if p[2] > cy]
            if len(back) > 8:
                s0 = len(verts)
                hood_rings = []
                for step in range(5):
                    lift = step / 4.0
                    band = [p for p in back if abs(p[3] - (cz + 0.04 * lift * height)) < 0.05 * height] or back
                    hx = _median_axis([p[1] for p in band])
                    hy = _median_axis([p[2] for p in band])
                    hz = cz + lift * 0.08 * height
                    hood_rings.append(_angular_ring(band, hx, hy, hz, 0.02 + ease, 12))
                for ring in hood_rings:
                    if len(ring) == 12:
                        verts.extend(ring)
                if (len(verts) - s0) // 12 >= 2:
                    faces.extend(_tube_faces(s0, (len(verts) - s0) // 12, 12))
    if sewn:
        # Removing the torso panels leaves unused vertices inside the armholes.
        used = sorted({index for face in faces for index in face})
        remap = {old: new for new, old in enumerate(used)}
        verts = [verts[index] for index in used]
        faces = [tuple(remap[index] for index in face) for face in faces]
    return verts, faces, sorted(set(i for i in covered if isinstance(i, int)))


def _scale_header(human):
    verts = human.data.vertices
    count = len(verts)

    def pair(component):
        i0 = min(range(count), key=lambda i: verts[i].co[component])
        i1 = max(range(count), key=lambda i: verts[i].co[component])
        dist = abs(verts[i0].co[component] - verts[i1].co[component]) or 1.0
        return i0, i1, dist

    x0, x1, dx = pair(0)
    z0, z1, dz = pair(2)
    y0, y1, dy = pair(1)
    return (
        f"x_scale {x0} {x1} {dx:.4f}",
        f"y_scale {z0} {z1} {dz:.4f}",
        f"z_scale {y0} {y1} {dy:.4f}",
    )


def write_bound_mhclo(path: Path, human, bound_verts, faces, delete_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj_path = path.with_suffix(".obj")
    obj_lines = [f"o {path.stem}"]
    clo_lines = [
        "# author: multifitz",
        "# license: CC0",
        f"# description: closed {path.stem} shell bound to the MPFB2 basemesh",
        "basemesh hm08",
        f"name {path.stem}",
        f"obj_file {obj_path.name}",
        "z_depth 50",
        "max_pole 4",
        "tag fit:mpfb_mhclo",
    ]
    clo_lines.extend(_scale_header(human))
    clo_lines.append("verts 0")
    for bind, x, y, z, ox, oy, oz in bound_verts:
        obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        clo_lines.append(
            f"{int(bind)} {int(bind)} {int(bind)} 1.0000 0.0000 0.0000 {ox:.5f} {oz:.5f} {-oy:.5f}"
        )
    for face in faces:
        obj_lines.append("f " + " ".join(str(i + 1) for i in face))
    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    if delete_ids:
        clo_lines.append("")
        clo_lines.append("delete_verts")
        chunk = []
        limit = len(human.data.vertices)
        for index in delete_ids:
            if 0 <= int(index) < limit:
                chunk.append(str(int(index)))
            if len(chunk) == 24:
                clo_lines.append(" ".join(chunk))
                chunk = []
        if chunk:
            clo_lines.append(" ".join(chunk))
    path.write_text("\n".join(clo_lines) + "\n", encoding="utf-8")
    return path


def ensure_basis_key(obj):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)


def restore_authored_positions(obj, mhclo_path):
    """Keep the closed shell where it was built. add_mhclo_asset still binds and masks it."""
    coords = []
    obj_path = Path(mhclo_path).with_suffix(".obj")
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            _v, x, y, z = line.split()[:4]
            coords.append((float(x), float(y), float(z)))
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            for index, co in enumerate(coords):
                if index < len(key.data):
                    key.data[index].co = co
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    for vert, co in zip(obj.data.vertices, coords):
        vert.co.x, vert.co.y, vert.co.z = co
    obj.data.update()


def attach_mhclo(human, mhclo_path, name, rig=None):
    ensure_object_mode()
    ensure_basis_key(human)
    if rig is not None and rig.type == "ARMATURE":
        mhclo_cls = _mpfb_symbol("entities.clothes.mhclo", "Mhclo")
        clothes_service = _mpfb_symbol("services.clothesservice", "ClothesService")
        mhclo = mhclo_cls()
        mhclo.load(str(mhclo_path))
        clothes = mhclo.load_mesh(bpy.context)
        if clothes is not None:
            clothes.name = name
            clothes.data.name = name
            clothes.location = (0.0, 0.0, 0.0)
            clothes.rotation_euler = (0.0, 0.0, 0.0)
            clothes.scale = (1.0, 1.0, 1.0)
            clothes_service.fit_clothes_to_human(clothes, human, mhclo, set_parent=False)
            mhclo.set_scalings(bpy.context, human)
            clothes.parent = rig
            clothes.matrix_parent_inverse = Matrix.Identity(4)
            try:
                clothes_service.interpolate_weights(human, clothes, rig, mhclo)
            except Exception:
                garment_builder._copy_nearest_bone_weights(human, clothes, rig)
            arm_mod = clothes.modifiers.new(name="Armature", type="ARMATURE")
            arm_mod.object = rig
            return clothes

    bpy.context.view_layer.objects.active = human
    human.select_set(True)
    human_service = _mpfb_symbol("services.humanservice", "HumanService")
    clothes = human_service.add_mhclo_asset(
        str(mhclo_path),
        human,
        asset_type="clothes",
        subdiv_levels=0,
        material_type="NONE",
        set_up_rigging=False,
        interpolate_weights=False,
        import_subrig=False,
        import_weights=False,
    )
    clothes.name = name
    if clothes.data is not None:
        clothes.data.name = name
    return clothes


def release_object(obj):
    coords = [(vert.co.x, vert.co.y, vert.co.z) for vert in obj.data.vertices]
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    for vert, co in zip(obj.data.vertices, coords):
        vert.co.x, vert.co.y, vert.co.z = co
    obj.data.update()


def flatten_meshes():
    for obj in list(meshes()):
        release_object(obj)


def boundary_edges(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    count = sum(1 for edge in bm.edges if edge.is_boundary)
    bm.free()
    return count


def _ang_diff(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def leg_is_inside(body_obj, pants, z0, height):
    """True when every sampled skin vertex sits inside the pant tube and the hips are bridged."""
    cloud = _body_cloud(body_obj)
    crotch = _crotch_z(cloud, z0, height)
    pants_pts = [(v.co.x, v.co.y, v.co.z) for v in pants.data.vertices]
    gaps = []
    for side in (-1, 1):
        for frac in (0.25, 0.5, 0.75):
            z = (z0 + 0.08 * height) + frac * (crotch - (z0 + 0.08 * height))
            body_band = _slice_points(
                cloud, z, 0.025 * height, lambda p, side=side: p[1] * side > 0.03 and abs(p[1]) < 0.24
            )
            cloth_band = [
                p for p in pants_pts if abs(p[2] - z) < 0.04 * height and p[0] * side > 0.02
            ]
            if len(body_band) < 6 or len(cloth_band) < 8:
                continue
            cx = _median_axis([p[1] for p in body_band])
            cy = _median_axis([p[2] for p in body_band])
            for point in body_band:
                ang = math.atan2(point[2] - cy, point[1] - cx)
                nearest = min(
                    cloth_band,
                    key=lambda cloth: _ang_diff(math.atan2(cloth[1] - cy, cloth[0] - cx), ang),
                )
                cloth_r = math.hypot(nearest[0] - cx, nearest[1] - cy)
                gaps.append(cloth_r - math.hypot(point[1] - cx, point[2] - cy))
    hip_z = crotch + 0.03 * height
    bridge = [p for p in pants_pts if abs(p[2] - hip_z) < 0.04 * height and abs(p[0]) < 0.045]
    if not gaps or len(bridge) < 4:
        print(f"AVATAR_CHECK clearance=none bridge={len(bridge)}", flush=True)
        return False
    print(f"AVATAR_CHECK clearance_min={min(gaps):.4f} bridge={len(bridge)}", flush=True)
    return min(gaps) > 0.004


CUT_RADIAL = {
    "skinny": (1.03, 1.04, 1.04),
    "slim": (1.08, 1.10, 1.10),
    "straight": (1.30, 1.24, 1.18),
    "bootcut": (1.72, 1.14, 1.14),
    "relaxed": (1.58, 1.48, 1.34),
    "wide": (1.92, 1.72, 1.46),
}


def _smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _radial_factor(cut, ankle_to_thigh):
    ankle, knee, thigh = CUT_RADIAL.get(cut, CUT_RADIAL["straight"])
    t = clamp(ankle_to_thigh, 0.0, 1.0)
    if t < 0.52:
        base = lerp(ankle, knee, _smoothstep(0.0, 0.52, t))
    else:
        base = lerp(knee, thigh, _smoothstep(0.52, 1.0, t))
    # Smoothly taper toward hip/crotch fit at the top of the thigh
    if t > 0.84:
        base = lerp(base, 1.06, _smoothstep(0.84, 1.0, t))
    return base


def _min_leg_radius(cut, ankle_to_thigh, r_knee):
    t = clamp(ankle_to_thigh, 0.0, 1.0)
    if cut == "straight":
        return r_knee * 1.20 * (1.0 - _smoothstep(0.42, 0.72, t))
    if cut == "bootcut":
        flare = lerp(1.56, 1.12, _smoothstep(0.0, 0.48, t))
        return r_knee * flare * (1.0 - _smoothstep(0.48, 0.72, t))
    if cut == "relaxed":
        return r_knee * 1.44 * (1.0 - _smoothstep(0.48, 0.80, t))
    if cut == "wide":
        return r_knee * 1.70 * (1.0 - _smoothstep(0.55, 0.86, t))
    return 0.0


def _region_faces(mesh, chosen):
    faces = []
    for poly in mesh.polygons:
        vids = tuple(poly.vertices)
        if vids and all(index in chosen for index in vids):
            faces.append(vids)
    return faces


def _outward_normals(mesh, faces):
    accum = {}
    for vids in faces:
        poly_n = Vector((0.0, 0.0, 0.0))
        if len(vids) >= 3:
            a = mesh.vertices[vids[0]].co
            b = mesh.vertices[vids[1]].co
            c = mesh.vertices[vids[2]].co
            poly_n = (b - a).cross(c - a)
        for index in vids:
            accum[index] = accum.get(index, Vector((0.0, 0.0, 0.0))) + poly_n
    normals = {}
    for index, normal in accum.items():
        co = mesh.vertices[index].co
        if normal.length < 1e-10:
            normal = Vector((co.x, co.y, 0.05))
        normal.normalize()
        outward = Vector((co.x, co.y, 0.0))
        if outward.length > 1e-4 and normal.dot(outward) < 0.0:
            normal.negate()
        normals[index] = normal
    return normals


def _boundary_loops(bm):
    bm.edges.ensure_lookup_table()
    adj = {}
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


def _cap_boundaries(bm):
    for _pass in range(4):
        loops = _boundary_loops(bm)
        if not loops:
            return
        for loop in loops:
            ref = Vector((0.0, 0.0, 0.0))
            center = Vector((0.0, 0.0, 0.0))
            for vert in loop:
                center += vert.co
                for face in vert.link_faces:
                    ref += face.normal
            center /= len(loop)
            if ref.length > 1e-8:
                ref.normalize()
                center += ref * 0.004
            hub = bm.verts.new(center)
            for index in range(len(loop)):
                a = loop[index]
                b = loop[(index + 1) % len(loop)]
                winding = (b.co - a.co).cross(hub.co - a.co)
                if winding.dot(ref) < 0.0:
                    order = (a, hub, b)
                else:
                    order = (a, b, hub)
                try:
                    bm.faces.new(order)
                except ValueError:
                    continue
        bm.normal_update()


def _select_skin_faces(human, predicate):
    mesh = human.data
    body_ids = set(_verts_in_group(human, ["body"]))
    faces = []
    for poly in mesh.polygons:
        vids = tuple(poly.vertices)
        if len(vids) < 3:
            continue
        if body_ids and not all(index in body_ids for index in vids):
            continue
        center = Vector((0.0, 0.0, 0.0))
        for index in vids:
            center += mesh.vertices[index].co
        center /= len(vids)
        if predicate(center):
            faces.append(vids)
    return faces


def _smooth_boundary_loops(bm, passes=2, z_min=None):
    for _ in range(passes):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        updates = {}
        for vert in bm.verts:
            if not vert.is_boundary:
                continue
            if z_min is not None and vert.co.z < z_min:
                continue
            nbrs = [e.other_vert(vert) for e in vert.link_edges if e.is_boundary]
            if len(nbrs) != 2:
                continue
            avg_x = 0.5 * (nbrs[0].co.x + nbrs[1].co.x)
            avg_y = 0.5 * (nbrs[0].co.y + nbrs[1].co.y)
            avg_z = 0.5 * (nbrs[0].co.z + nbrs[1].co.z)
            updates[vert] = (
                lerp(vert.co.x, avg_x, 0.45),
                lerp(vert.co.y, avg_y, 0.45),
                lerp(vert.co.z, avg_z, 0.45),
            )
        for vert, (nx, ny, nz) in updates.items():
            vert.co.x = nx
            vert.co.y = ny
            vert.co.z = nz


def _smooth_interior_xy(bm, z_max, passes=3):
    for _ in range(passes):
        bm.verts.ensure_lookup_table()
        updates = {}
        for vert in bm.verts:
            if vert.is_boundary or vert.co.z >= z_max:
                continue
            nbrs = [e.other_vert(vert) for e in vert.link_edges]
            if len(nbrs) < 3:
                continue
            avg_x = sum(n.co.x for n in nbrs) / len(nbrs)
            avg_y = sum(n.co.y for n in nbrs) / len(nbrs)
            updates[vert] = (
                lerp(vert.co.x, avg_x, 0.50),
                lerp(vert.co.y, avg_y, 0.50),
            )
        for vert, (nx, ny) in updates.items():
            vert.co.x = nx
            vert.co.y = ny


def _convex_hull_2d(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _filter_torso_slice(slice_verts, torso_x_max=None):
    if torso_x_max is not None:
        slice_verts = [v for v in slice_verts if abs(v.co.x) <= torso_x_max]
    pos_xs = sorted(v.co.x for v in slice_verts if v.co.x >= 0.0)
    neg_xs = sorted(-v.co.x for v in slice_verts if v.co.x < 0.0)
    x_max = 1e9
    for i in range(len(pos_xs) - 1):
        if pos_xs[i + 1] - pos_xs[i] > 0.025:
            x_max = pos_xs[i] + 0.005
            break
    x_min = -1e9
    for i in range(len(neg_xs) - 1):
        if neg_xs[i + 1] - neg_xs[i] > 0.025:
            x_min = -(neg_xs[i] + 0.005)
            break
    return [v for v in slice_verts if x_min <= v.co.x <= x_max]


def _lower_hull_zy(pts):
    """Lower convex hull in (z, y) sorted by ascending z; keeps smaller (more-front) y."""
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    if len(ordered) < 2:
        return ordered

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    hull = []
    for p in ordered:
        while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0.0:
            hull.pop()
        hull.append(p)
    return hull


def _hull_y_at(hull, z):
    if not hull:
        return None
    if z <= hull[0][0]:
        return hull[0][1]
    if z >= hull[-1][0]:
        return hull[-1][1]
    for i in range(len(hull) - 1):
        z0, y0 = hull[i]
        z1, y1 = hull[i + 1]
        if z <= z1:
            span = z1 - z0
            if span <= 1e-8:
                return min(y0, y1)
            return lerp(y0, y1, (z - z0) / span)
    return hull[-1][1]


def _apply_slice_convex_hull(bm, z_lo, z_hi, keep_torso=False, torso_x_max=None):
    def x_lim_at(z):
        if isinstance(torso_x_max, tuple):
            upper_x, lower_x, z_split = torso_x_max
            return upper_x if z >= z_split else lower_x
        return torso_x_max

    slices = {}
    for vert in bm.verts:
        if z_lo <= vert.co.z <= z_hi:
            bucket = int((vert.co.z - z_lo) / 0.015)
            slices.setdefault(bucket, []).append(vert)
    for slice_verts in slices.values():
        z_slice = sum(v.co.z for v in slice_verts) / len(slice_verts) if slice_verts else z_lo
        verts = _filter_torso_slice(slice_verts, torso_x_max=x_lim_at(z_slice)) if keep_torso else slice_verts
        if len(verts) < 3:
            continue
        hull = _convex_hull_2d([(round(v.co.x, 6), round(v.co.y, 6)) for v in verts])
        if len(hull) < 3:
            continue
        cx = sum(p[0] for p in hull) / len(hull)
        cy = sum(p[1] for p in hull) / len(hull)
        edges = [(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))]
        for vert in verts:
            dx = vert.co.x - cx
            dy = vert.co.y - cy
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                continue
            best_t = None
            for (ax, ay), (bx, by) in edges:
                ex = bx - ax
                ey = by - ay
                denom = dx * ey - dy * ex
                if abs(denom) < 1e-10:
                    continue
                rx = ax - cx
                ry = ay - cy
                t = (rx * ey - ry * ex) / denom
                u = (rx * dy - ry * dx) / denom
                if t > 0.0 and -1e-4 <= u <= 1.0 + 1e-4:
                    if best_t is None or t < best_t:
                        best_t = t
            if best_t is not None and best_t > 1.0:
                blend_h = 1.0 if keep_torso else _smoothstep(z_lo, z_lo + 0.045, vert.co.z)
                t_eff = 1.0 + (best_t - 1.0) * blend_h
                vert.co.x = cx + dx * t_eff
                vert.co.y = cy + dy * t_eff
    if keep_torso:
        torso_verts = [
            v
            for v in bm.verts
            if (z_lo + 0.008) <= v.co.z <= (z_hi + 0.045) and (x_lim_at(v.co.z) is None or abs(v.co.x) <= x_lim_at(v.co.z))
        ]
        if torso_verts:
            cy_all = sum(v.co.y for v in torso_verts) / len(torso_verts)
            for pass_i in range(30):
                updates = {}
                for vert in torso_verts:
                    if vert.is_boundary:
                        continue
                    lim = x_lim_at(vert.co.z)
                    nbrs = [
                        e.other_vert(vert)
                        for e in vert.link_edges
                        if lim is None or abs(e.other_vert(vert).co.x) <= lim
                    ]
                    if len(nbrs) < 3:
                        continue
                    avg_y = sum(n.co.y for n in nbrs) / len(nbrs)
                    if pass_i < 8:
                        updates[vert] = lerp(vert.co.y, avg_y, 0.55)
                    else:
                        ny = vert.co.y
                        if vert.co.y < cy_all and avg_y < vert.co.y:
                            ny = lerp(vert.co.y, avg_y, 0.78)
                        elif vert.co.y > cy_all and avg_y > vert.co.y:
                            ny = lerp(vert.co.y, avg_y, 0.78)
                        updates[vert] = ny
                for vert, ny in updates.items():
                    vert.co.y = ny
            # Drape front fabric straight down from chest apex in YZ strips & bridge X bust contour
            garment_builder.bridge_chest_drape(bm, z_lo, z_hi, x_lim_at(z_hi) or 0.18)
            strips = {}
            for vert in torso_verts:
                if vert.co.y < cy_all:
                    strips.setdefault(int(round(vert.co.x / 0.025)), []).append(vert)
            for strip in strips.values():
                if len(strip) < 4:
                    continue
                zy_hull = _lower_hull_zy([(v.co.z, v.co.y) for v in strip])
                for vert in strip:
                    y_h = _hull_y_at(zy_hull, vert.co.z)
                    if y_h is not None and y_h < vert.co.y:
                        vert.co.y = lerp(vert.co.y, y_h, 0.92)


def _add_front_back_atlas_uv(mesh, is_pants: bool = False, crotch_z: float | None = None):
    if not mesh.vertices or not mesh.polygons:
        return
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)
    x_span = max(1e-5, x_max - x_min)
    y_span = max(1e-5, y_max - y_min)
    z_span = max(1e-5, z_max - z_min)
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    x_half = 0.5 * x_span
    y_half = 0.5 * y_span

    # Use true crotch Z when provided and per-leg elliptical angular parameterization so side views never stretch
    crotch_val = float(crotch_z) if crotch_z is not None else (z_min + 0.68 * z_span)
    left_pts = [(v.co.x, v.co.y) for v in mesh.vertices if v.co.z < crotch_val and v.co.x < 0.0]
    right_pts = [(v.co.x, v.co.y) for v in mesh.vertices if v.co.z < crotch_val and v.co.x >= 0.0]
    lx_min = min((p[0] for p in left_pts), default=x_min)
    lx_max = max((p[0] for p in left_pts), default=0.0)
    ly_min = min((p[1] for p in left_pts), default=y_min)
    ly_max = max((p[1] for p in left_pts), default=y_max)
    rx_min = min((p[0] for p in right_pts), default=0.0)
    rx_max = max((p[0] for p in right_pts), default=x_max)
    ry_min = min((p[1] for p in right_pts), default=y_min)
    ry_max = max((p[1] for p in right_pts), default=y_max)

    lx_mid, lx_half = 0.5 * (lx_min + lx_max), max(1e-5, 0.5 * (lx_max - lx_min))
    ly_mid, ly_half = 0.5 * (ly_min + ly_max), max(1e-5, 0.5 * (ly_max - ly_min))
    rx_mid, rx_half = 0.5 * (rx_min + rx_max), max(1e-5, 0.5 * (rx_max - rx_min))
    ry_mid, ry_half = 0.5 * (ry_min + ry_max), max(1e-5, 0.5 * (ry_max - ry_min))

    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    uv_data = uv_layer.data
    v_coords = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    loop_vidx = [lp.vertex_index for lp in mesh.loops]
    inv_z = 1.0 / z_span
    inv_pi = 1.0 / math.pi
    for poly in mesh.polygons:
        is_front = poly.normal.y <= 0.0
        below_crotch = is_pants and poly.center.z < crotch_val
        is_left_leg = poly.center.x < 0.0
        for li in poly.loop_indices:
            cx, cy, cz = v_coords[loop_vidx[li]]
            v = 0.02 + 0.96 * clamp((cz - z_min) * inv_z, 0.0, 1.0)
            if below_crotch:
                if is_left_leg:
                    dx = (cx - lx_mid) / lx_half
                    dy = (cy - ly_mid) / ly_half
                    u_ang = 1.0 - abs(math.atan2(-dy, dx)) * inv_pi
                    u_leg = 0.06 + 0.88 * u_ang
                    u_norm = 0.5 * u_leg
                else:
                    dx = (cx - rx_mid) / rx_half
                    dy = (cy - ry_mid) / ry_half
                    u_ang = 1.0 - abs(math.atan2(-dy, dx)) * inv_pi
                    u_leg = 0.06 + 0.88 * u_ang
                    u_norm = 0.5 + 0.5 * u_leg
            else:
                dx = (cx - x_mid) / x_half
                dy = (cy - y_mid) / y_half
                u_ang = 1.0 - abs(math.atan2(-dy, dx)) * inv_pi
                u_norm = 0.06 + 0.88 * u_ang
            if is_front:
                u = 0.02 + 0.46 * u_norm
            else:
                u = 0.52 + 0.46 * (1.0 - u_norm)
            uv_data[li].uv = (u, v)


def _garment_object(
    human,
    faces,
    name,
    move_vert=None,
    offset=0.012,
    bisect_planes=None,
    arm_planes=None,
    solidify=0.0025,
    smooth_below_z=None,
    smooth_passes=0,
    hull_range=None,
    hull_keep_torso=False,
    hull_torso_x_max=None,
    cut_neck=None,
    flatten_ids=None,
    crotch_z=None,
    arm_info=None,
    pants_trim=None,
):
    src = human.data
    if len(faces) < 30:
        raise RuntimeError(f"{name} region has {len(faces)} faces")
    src.update()
    used = [index for face in faces for index in face]
    bm = bmesh.new()
    made = {}
    flatten_verts = set()
    for index in dict.fromkeys(used):
        co = src.vertices[index].co.copy()
        normal = src.vertices[index].normal.copy()
        if normal.length < 1e-8:
            normal = Vector((co.x, co.y, 0.05))
        v_offset = offset
        if hull_keep_torso and hull_range is not None and co.z <= hull_range[1] + 0.055:
            x_lim = hull_torso_x_max[0] if isinstance(hull_torso_x_max, tuple) else hull_torso_x_max
            if x_lim is None or abs(co.x) <= x_lim + 0.035:
                normal.z = clamp(normal.z, -0.06, 0.25)
                if normal.length < 1e-8:
                    normal = Vector((co.x, co.y, 0.0))
            if x_lim is not None and abs(co.x) > x_lim + 0.05 and v_offset > 0.022:
                v_offset = 0.022
        normal.normalize()
        pos = co + normal * v_offset
        if move_vert is not None:
            pos = move_vert(index, pos, co)
        v = bm.verts.new(pos)
        made[index] = v
        if flatten_ids and index in flatten_ids:
            flatten_verts.add((v, co.y))
    bm.verts.ensure_lookup_table()
    for face in faces:
        try:
            bm.faces.new([made[index] for index in face])
        except ValueError:
            continue

    if flatten_verts:
        for _ in range(10):
            updates = {}
            for v, src_y in flatten_verts:
                nbrs = [e.other_vert(v) for e in v.link_edges]
                if nbrs:
                    avg_co = sum((n.co for n in nbrs), Vector((0.0, 0.0, 0.0))) / len(nbrs)
                    next_co = v.co.lerp(avg_co, 0.75)
                    next_co.y = min(src_y - 0.012, next_co.y)
                    updates[v] = next_co
            for v, nco in updates.items():
                v.co = nco

    if bisect_planes:
        for plane_co, plane_no, clear_inner, clear_outer in bisect_planes:
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            if not geom:
                break
            bmesh.ops.bisect_plane(
                bm,
                geom=geom,
                plane_co=plane_co,
                plane_no=plane_no,
                clear_inner=clear_inner,
                clear_outer=clear_outer,
            )
        try:
            bmesh.ops.dissolve_degenerate(bm, dist=0.0015)
        except Exception:
            pass

    if cut_neck is not None:
        neck_cx, neck_cy, neck_cut_r, neck_z_min, neck_z_max = cut_neck
        add_collar = bool(arm_info[3]) if arm_info is not None and len(arm_info) >= 4 else True
        garment_builder.cut_curved_neckline_and_collar(
            bm, neck_cx, neck_cy, neck_cut_r, neck_z_min, neck_z_max, add_collar=add_collar
        )

    if arm_planes:
        for plane_co, plane_no, side, min_arm_x, seg_a, seg_b in arm_planes:
            arm_verts = set()
            z_floor = min(seg_a[2], seg_b[2]) - 0.08
            axis_v = (seg_b[0] - seg_a[0], seg_b[1] - seg_a[1], seg_b[2] - seg_a[2])
            len2 = axis_v[0] ** 2 + axis_v[1] ** 2 + axis_v[2] ** 2
            for v in bm.verts:
                if v.co.x * side <= min_arm_x or v.co.z < z_floor:
                    continue
                if len2 > 1e-10:
                    along_raw = (
                        (v.co.x - seg_a[0]) * axis_v[0]
                        + (v.co.y - seg_a[1]) * axis_v[1]
                        + (v.co.z - seg_a[2]) * axis_v[2]
                    ) / len2
                else:
                    along_raw = 0.0
                _along, gap = _segment_t((v.co.x, v.co.y, v.co.z), seg_a, seg_b)
                if 0.38 < along_raw < 1.35 and gap < 0.115:
                    arm_verts.add(v)
            if len(arm_verts) < 6:
                continue
            arm_faces = [f for f in bm.faces if any(v in arm_verts for v in f.verts)]
            arm_edges = list({e for f in arm_faces for e in f.edges} | {e for e in bm.edges if e.verts[0] in arm_verts and e.verts[1] in arm_verts})
            geom = list({v for f in arm_faces for v in f.verts} | arm_verts) + arm_edges + arm_faces
            if geom:
                bmesh.ops.bisect_plane(
                    bm,
                    geom=geom,
                    plane_co=plane_co,
                    plane_no=plane_no,
                    clear_inner=False,
                    clear_outer=True,
                )

    bm.faces.ensure_lookup_table()
    # Keep only the largest connected component so stray arm/bisect chips never float
    if len(bm.faces) > 20:
        visited = set()
        comps = []
        for start_f in bm.faces:
            if start_f in visited:
                continue
            comp = []
            stack = [start_f]
            visited.add(start_f)
            while stack:
                f = stack.pop()
                comp.append(f)
                for e in f.edges:
                    for nf in e.link_faces:
                        if nf not in visited:
                            visited.add(nf)
                            stack.append(nf)
            comps.append(comp)
        if len(comps) > 1:
            keep_comp = max(comps, key=len)
            keep_set = set(keep_comp)
            stray_faces = [f for f in bm.faces if f not in keep_set]
            if stray_faces:
                bmesh.ops.delete(bm, geom=stray_faces, context="FACES")
            stray_verts = [v for v in bm.verts if not v.link_faces]
            if stray_verts:
                bmesh.ops.delete(bm, geom=stray_verts, context="VERTS")

    if hull_range is not None:
        _apply_slice_convex_hull(
            bm,
            hull_range[0],
            hull_range[1],
            keep_torso=hull_keep_torso,
            torso_x_max=hull_torso_x_max,
        )

    if arm_info is not None:
        garment_builder.polish_arm_sleeves(bm, arm_info[0], arm_info[1], arm_info[2])
        garment_builder.relax_sleeve_armhole(bm, arm_info[0], arm_info[1], arm_info[2])
    if pants_trim is not None:
        garment_builder.polish_pants_trims(bm, pants_trim[0], pants_trim[1])

    if smooth_passes > 0 and smooth_below_z is not None:
        _smooth_interior_xy(bm, smooth_below_z, passes=smooth_passes)
    _smooth_boundary_loops(bm, passes=2)
    if cut_neck is not None:
        _smooth_boundary_loops(bm, passes=5, z_min=cut_neck[3] - 0.03)
    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True
    if solidify and solidify > 0.0:
        ensure_object_mode()
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mod = obj.modifiers.new(name="Solidify", type="SOLIDIFY")
        mod.thickness = float(solidify)
        mod.offset = 0.0
        mod.use_rim = True
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass
        obj.select_set(False)
    if name in ("MPFBTop", "MPFBBottom"):
        ensure_object_mode()
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        try:
            bpy.ops.object.modifier_apply(modifier=sub.name)
        except Exception:
            pass
        obj.select_set(False)
    _add_front_back_atlas_uv(obj.data, is_pants=(name == "MPFBBottom"), crotch_z=crotch_z)
    return obj


def _cover_fraction(human, garment, z_lo, z_hi, pred=None, reach=0.10):
    cells = {}
    cell_xy = max(0.05, reach * 0.5)
    inv_xy = 1.0 / cell_xy
    inv_z = 1.0 / 0.04
    for vert in garment.data.vertices:
        key = (int(vert.co.x * inv_xy), int(vert.co.y * inv_xy), int(vert.co.z * inv_z))
        cells.setdefault(key, []).append(vert.co)
    body_ids = set(_verts_in_group(human, ["body"]))
    hit = 0
    total = 0
    for vert in human.data.vertices:
        if body_ids and vert.index not in body_ids:
            continue
        if not (z_lo <= vert.co.z <= z_hi):
            continue
        if pred is not None and not pred(vert.co):
            continue
        total += 1
        key = (int(vert.co.x * inv_xy), int(vert.co.y * inv_xy), int(vert.co.z * inv_z))
        found = False
        for dx in (-2, -1, 0, 1, 2):
            if found:
                break
            for dy in (-2, -1, 0, 1, 2):
                if found:
                    break
                for dz in (-1, 0, 1):
                    for co in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if abs(co.z - vert.co.z) <= 0.045 and math.hypot(co.x - vert.co.x, co.y - vert.co.y) <= reach:
                            found = True
                            break
                    if found:
                        break
        if found:
            hit += 1
    if total < 40:
        return 0.0
    return hit / total


def _body_index_cloud(human):
    ids = _verts_in_group(human, ["body"])
    if len(ids) < 100:
        ids = list(range(len(human.data.vertices)))
    cloud = []
    for index in ids:
        co = human.data.vertices[index].co
        cloud.append((index, co.x, co.y, co.z))
    return cloud


def _segment_t(point, start, end):
    axis = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
    length2 = axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2
    if length2 < 1e-10:
        return 0.0, dist3(point, start)
    t = ((point[0] - start[0]) * axis[0] + (point[1] - start[1]) * axis[1] + (point[2] - start[2]) * axis[2]) / length2
    t = clamp(t, 0.0, 1.0)
    closest = (start[0] + axis[0] * t, start[1] + axis[1] * t, start[2] + axis[2] * t)
    return t, dist3(point, closest)


def _rise_z(z0, height, rise):
    if rise == "low_rise":
        return z0 + 0.56 * height
    if rise == "high_rise":
        return z0 + 0.62 * height
    return z0 + 0.59 * height


def build_shirt_from_body(human, top_id, rise="mid_rise"):
    spec = TOP_SPEC.get(top_id, TOP_SPEC["tshirt_fitted"])
    cloud = _body_index_cloud(human)
    z0, height = _cloud_span(cloud)
    rise_z = _rise_z(z0, height, rise)
    hem = max(z0 + 0.52 * height, min(z0 + spec["hem"] * height, rise_z - 0.020))
    collar = z0 + spec["collar"] * height
    upper_accept = z0 + 0.88 * height
    scale = height / 1.70
    torso_limit = 0.34 * scale
    sleeve = spec.get("sleeve", "none")
    t_end = 0.0
    reach = 0.12 * scale
    arms = {}
    if sleeve != "none":
        for side in (-1, 1):
            shoulder, wrist = _arm_ends(cloud, z0, height, side)
            elbow = _arm_elbow(cloud, shoulder, wrist, side)
            arms[side] = (shoulder, elbow, wrist)
        t_end = 0.65 if sleeve == "short" else 0.72

    armpit_z = z0 + 0.745 * height
    mid_chest = [p for p in cloud if z0 + 0.70 * height <= p[3] <= z0 + 0.74 * height]
    pos_xs = sorted(p[1] for p in mid_chest if p[1] >= 0.0)
    torso_x_max = 0.195 * scale
    for i in range(len(pos_xs) - 1):
        if pos_xs[i + 1] - pos_xs[i] > 0.022:
            torso_x_max = max(0.175 * scale, min(0.24 * scale, pos_xs[i] + 0.025))
            break
    hip_band = [p for p in cloud if z0 + 0.52 * height <= p[3] <= z0 + 0.62 * height]
    hip_pos_xs = sorted(p[1] for p in hip_band if p[1] >= 0.0)
    hip_x_max = max(torso_x_max, 0.21 * scale)
    for i in range(len(hip_pos_xs) - 1):
        if hip_pos_xs[i + 1] - hip_pos_xs[i] > 0.03:
            hip_x_max = clamp(hip_pos_xs[i] + 0.028, torso_x_max, 0.30 * scale)
            break

    neck_pts = [p for p in cloud if abs(p[3] - (z0 + 0.86 * height)) < 0.015 * scale and abs(p[1]) < 0.12 * scale]
    if len(neck_pts) >= 6:
        neck_cx = sum(p[1] for p in neck_pts) / len(neck_pts)
        neck_cy = sum(p[2] for p in neck_pts) / len(neck_pts)
        neck_r = sum(math.hypot(p[1] - neck_cx, p[2] - neck_cy) for p in neck_pts) / len(neck_pts)
    else:
        neck_cx, neck_cy, neck_r = 0.0, 0.047 * scale, 0.050 * scale

    margin = 0.035
    armhole_x = torso_x_max * 0.92
    def accept(center):
        if (hem - margin) <= center.z <= upper_accept and abs(center.x) <= torso_limit:
            if sleeve == "none":
                if center.z >= z0 + 0.64 * height and abs(center.x) > armhole_x:
                    return False
                if abs(center.x) > hip_x_max + 0.015 * scale:
                    return False
            return True
        if sleeve == "none":
            return False
        for side, (shoulder, elbow, wrist) in arms.items():
            if sleeve == "short":
                along, gap = _segment_t((center.x, center.y, center.z), shoulder, elbow)
                if -0.04 <= along <= 0.85 and gap <= reach:
                    return True
            else:
                along1, gap1 = _segment_t((center.x, center.y, center.z), shoulder, elbow)
                along2, gap2 = _segment_t((center.x, center.y, center.z), elbow, wrist)
                if (-0.04 <= along1 <= 1.05 and gap1 <= reach) or (-0.05 <= along2 <= 0.88 and gap2 <= reach):
                    return True
        return False

    faces = _select_skin_faces(human, accept)
    bisect_planes = [
        (Vector((0.0, 0.0, hem)), Vector((0.0, 0.0, 1.0)), True, False),
    ]
    arm_planes = []
    if sleeve != "none":
        for side, (shoulder, elbow, wrist) in arms.items():
            seg_a = Vector(shoulder if sleeve == "short" else elbow)
            seg_b = Vector(elbow if sleeve == "short" else wrist)
            axis = seg_b - seg_a
            if axis.length > 1e-4:
                cut_pt = seg_a + axis * t_end
                min_arm_x = max(abs(seg_a[0]) + 0.03, torso_x_max * 0.96)
                arm_planes.append((cut_pt, axis.normalized(), side, min_arm_x, tuple(seg_a), tuple(seg_b)))

    top_offset = max(0.016, float(spec.get("ease") or 0.016))
    neck_cut_r = 1.25 * neck_r + top_offset
    neck_z_min = z0 + 0.795 * height
    nipple_ids = set(_verts_in_group(human, ["nipple", "nippleTip"]))
    obj = _garment_object(
        human,
        faces,
        "MPFBTop",
        offset=top_offset,
        bisect_planes=bisect_planes,
        arm_planes=arm_planes,
        solidify=0.0025,
        hull_range=(hem, armpit_z),
        hull_keep_torso=True,
        hull_torso_x_max=(torso_x_max, hip_x_max, z0 + 0.65 * height),
        cut_neck=(neck_cx, neck_cy, neck_cut_r, neck_z_min, z0 + 0.852 * height),
        flatten_ids=nipple_ids,
        arm_info=(arms, sleeve, torso_x_max, top_id != "tank_top"),
    )
    neck_hole = (neck_cx, neck_cy, neck_cut_r * 1.18, neck_z_min - 0.015)
    return obj, hem, collar, torso_x_max, arms, sleeve, reach, neck_hole


def build_pants_from_body(human, cut, rise, length, product_fit=None, measurements=None, shoe_key="sneakers", shoes_obj=None):
    cloud = _body_index_cloud(human)
    z0, height = _cloud_span(cloud)
    crotch = _crotch_z(cloud, z0, height)
    scale = height / 1.70
    if length == "shorts":
        hem = z0 + 0.40 * height
    elif length == "cropped":
        hem = z0 + 0.16 * height
    elif length == "ankle":
        hem = z0 + 0.10 * height
    elif length == "extra_long":
        hem = z0 + (0.040 if shoe_key in ("with_boots", "boots") else 0.025) * height
    else:
        hem = z0 + 0.05 * height
    rise_z = _rise_z(z0, height, rise)

    pfit = product_fit or {}
    meas = measurements or {}
    body_waist_cm = fnum(meas, "waist_cm", 78.0)
    body_hip_cm = fnum(meas, "hip_cm", 96.0)
    body_inseam_cm = fnum(meas, "inseam_cm", height * 100.0 * 0.45)

    prod_waist_cm = fnum(pfit, "product_waist_cm", 0.0)
    prod_hip_cm = fnum(pfit, "product_hip_cm", 0.0)
    prod_inseam_cm = fnum(pfit, "product_inseam_cm", 0.0)
    stretch_pct = clamp(fnum(pfit, "fabric_stretch_percentage", 2.0), 0.0, 40.0)

    if prod_inseam_cm > 0.0 and body_inseam_cm > 0.0:
        inseam_delta_m = clamp((prod_inseam_cm - body_inseam_cm) / 100.0, -0.14, 0.08)
        hem = clamp(hem - inseam_delta_m, z0 + 0.02 * height, crotch - 0.12 * height)

    waist_ease_r = clamp((prod_waist_cm - body_waist_cm) / 100.0 / (2.0 * math.pi), -0.012, 0.035) if prod_waist_cm > 0.0 else 0.0
    hip_ease_r = clamp((prod_hip_cm - body_hip_cm) / 100.0 / (2.0 * math.pi), -0.012, 0.035) if prod_hip_cm > 0.0 else 0.0
    min_clearance = 0.004 if stretch_pct >= 5.0 else 0.006

    margin = 0.035
    arm_hand_ids = set(
        _verts_in_group(
            human,
            ["l-hand", "r-hand", "l-lowerarm", "r-lowerarm", "hand.L", "hand.R", "lowerarm01.L", "lowerarm01.R", "lowerarm02.L", "lowerarm02.R", "wrist.L", "wrist.R"],
        )
    )
    hip_band_x = [abs(p[1]) for p in cloud if (crotch - 0.02) <= p[3] <= (rise_z + 0.02) and p[0] not in arm_hand_ids]
    # Detect clear pelvis edge gap from hanging arms even if vertex groups omit lowerarm
    pos_hx = sorted(abs(p[1]) for p in cloud if (crotch - 0.02) <= p[3] <= (rise_z + 0.02))
    pelvis_x_lim = 0.29 * scale
    for i in range(len(pos_hx) - 1):
        if pos_hx[i] >= 0.14 * scale and (pos_hx[i + 1] - pos_hx[i]) > 0.025:
            pelvis_x_lim = min(0.34 * scale, pos_hx[i] + 0.015)
            break

    def accept(center):
        if not ((hem - margin) <= center.z <= (rise_z + margin)):
            return False
        # Arms hang beside the hips. Exclude hanging arms/hands from pelvis/leg cloth selection.
        if center.z > crotch - 0.02 and abs(center.x) > pelvis_x_lim:
            return False
        return True

    faces = _select_skin_faces(human, accept)
    chosen = {index for face in faces for index in face}

    # Compute smooth per-Z-slice centers and knee reference radius for each leg
    n_bins = 12
    z_lo = hem - margin
    z_span = max(1e-4, crotch - z_lo)
    leg_span = max(1e-4, crotch - hem)
    slice_centers = {}
    knee_radii = {}
    for side in (-1, 1):
        pts = [p for p in cloud if p[0] in chosen and p[1] * side > 0.015 and p[3] < crotch]
        bins = []
        for b in range(n_bins):
            bz0 = z_lo + (b / n_bins) * z_span
            bz1 = z_lo + ((b + 1) / n_bins) * z_span
            band = [p for p in pts if bz0 <= p[3] <= bz1]
            if len(band) >= 4:
                bins.append((_median_axis(p[1] for p in band), _median_axis(p[2] for p in band)))
            elif bins:
                bins.append(bins[-1])
            else:
                bins.append((side * 0.11 * scale, 0.0))
        slice_centers[side] = bins
        k_lo = hem + 0.42 * leg_span
        k_hi = hem + 0.58 * leg_span
        k_pts = [p for p in pts if k_lo <= p[3] <= k_hi]
        if len(k_pts) >= 6:
            kcx = _median_axis(p[1] for p in k_pts)
            kcy = _median_axis(p[2] for p in k_pts)
            knee_radii[side] = _median_axis(math.hypot(p[1] - kcx, p[2] - kcy) for p in k_pts)
        else:
            knee_radii[side] = 0.056 * scale

    def leg_center_at(side, z):
        bins = slice_centers[side]
        u = clamp((z - z_lo) / z_span, 0.0, 0.999) * (n_bins - 1)
        i0 = int(u)
        i1 = min(n_bins - 1, i0 + 1)
        frac = u - i0
        return (
            lerp(bins[i0][0], bins[i1][0], frac),
            lerp(bins[i0][1], bins[i1][1], frac),
        )

    boot_env = None
    if shoe_key in ("with_boots", "boots") and shoes_obj is not None:
        boot_env = {}
        n_sec = 16
        z_boot_hi = z0 + 0.18 * height
        for sv in shoes_obj.data.vertices:
            sz = sv.co.z
            if sz < hem - 0.015 or sz > z_boot_hi:
                continue
            b_side = 1 if sv.co.x >= 0.0 else -1
            bcx, bcy = leg_center_at(b_side, sz)
            if sv.co.y < bcy - 0.095 * scale:
                continue
            br = math.hypot(sv.co.x - bcx, sv.co.y - bcy)
            if br > 0.095 * scale:
                continue
            zb = int(clamp((sz - z_lo) / max(1e-4, z_boot_hi - z_lo), 0.0, 0.999) * 8)
            sec = int(((math.atan2(sv.co.y - bcy, sv.co.x - bcx) + math.pi) / (2.0 * math.pi)) * n_sec) % n_sec
            key_b = (b_side, zb, sec)
            if br > boot_env.get(key_b, 0.0):
                boot_env[key_b] = br

    def move_vert(index, pos, co):
        if co.z >= crotch:
            taper = _smoothstep(rise_z - 0.055 * scale, rise_z, co.z)
            if abs(waist_ease_r) > 1e-4 or abs(hip_ease_r) > 1e-4:
                pelvis_t = clamp((co.z - crotch) / max(1e-4, rise_z - crotch), 0.0, 1.0)
                pelvis_ease = lerp(hip_ease_r, waist_ease_r, pelvis_t)
                rl = max(1e-4, math.hypot(pos.x, pos.y))
                nx = pos.x + (pos.x / rl) * pelvis_ease
                ny = pos.y + (pos.y / rl) * pelvis_ease
                dx, dy = nx - co.x, ny - co.y
                if math.hypot(dx, dy) < min_clearance:
                    srl = max(1e-4, math.hypot(co.x, co.y))
                    nx = co.x + (co.x / srl) * min_clearance
                    ny = co.y + (co.y / srl) * min_clearance
                return Vector((nx, ny, pos.z))
            if taper > 0.0:
                dx, dy = pos.x - co.x, pos.y - co.y
                d = math.hypot(dx, dy)
                target_d = lerp(d, max(min_clearance, 0.005), taper)
                if d > 1e-5:
                    s = target_d / d
                    return Vector((co.x + dx * s, co.y + dy * s, pos.z))
            return pos
        side = 1 if co.x >= 0.0 else -1
        cx, cy = leg_center_at(side, co.z)
        t = clamp((co.z - hem) / leg_span, 0.0, 1.0)
        raw_factor = _radial_factor(cut, t)
        blend = 1.0 - _smoothstep(crotch - 0.09 * height, crotch, co.z)
        factor = lerp(1.0, raw_factor, blend)
        rx, ry = pos.x - cx, pos.y - cy
        if rx * side < 0.0 and t > 0.50:
            inner_damp = _smoothstep(0.50, 0.90, t)
            factor = lerp(factor, 1.0, 0.85 * inner_damp)
        r = math.hypot(rx, ry)
        r_target = r * factor + hip_ease_r * lerp(0.35, 0.75, t)
        if length == "extra_long" and t < 0.18:
            r_target += 0.004 * math.sin((t / 0.18) * 3.0 * math.pi) * (1.0 - t / 0.18)
        min_r = _min_leg_radius(cut, t, knee_radii[side])
        if min_r > 0.0:
            if rx * side < 0.0 and t > 0.50:
                min_r = lerp(min_r, r, _smoothstep(0.50, 0.90, t))
            r_target = max(r_target, lerp(r, min_r, blend))
        if shoe_key in ("with_boots", "boots") and co.z < z0 + 0.18 * height:
            boot_t = 1.0 - clamp((co.z - (z0 + 0.03 * height)) / (0.14 * height), 0.0, 1.0)
            r_target += 0.007 * boot_t
            if boot_env is not None:
                zb = int(clamp((co.z - z_lo) / max(1e-4, z0 + 0.18 * height - z_lo), 0.0, 0.999) * 8)
                sec = int(((math.atan2(ry, rx) + math.pi) / (2.0 * math.pi)) * 16) % 16
                b_r = max(
                    boot_env.get((side, zb, sec), 0.0),
                    boot_env.get((side, zb, (sec - 1) % 16), 0.0),
                    boot_env.get((side, zb, (sec + 1) % 16), 0.0),
                )
                if b_r > 0.0:
                    r_target = max(r_target, b_r + 0.006)
        if r > 1e-4:
            scale_r = max(0.25, r_target / r)
            nx = cx + rx * scale_r
            ny = cy + ry * scale_r
        else:
            nx, ny = pos.x, pos.y
        if co.x * side > 0.002:
            min_ix = max(0.007, abs(co.x) - 0.002) if (rx * side < 0.0 and abs(co.x) < 0.025) else min(abs(co.x), 0.008)
            nx = side * max(nx * side, min(abs(co.x), min_ix))
        # Guarantee >= min_clearance outside underlying skin
        dx, dy = nx - co.x, ny - co.y
        if math.hypot(dx, dy) < min_clearance:
            srx, sry = co.x - cx, co.y - cy
            rl = max(1e-4, math.hypot(srx, sry))
            nx = co.x + (srx / rl) * min_clearance
            ny = co.y + (sry / rl) * min_clearance
            if co.x * side > 0.002:
                min_ix = max(0.007, abs(co.x) - 0.002) if (rx * side < 0.0 and abs(co.x) < 0.025) else min(abs(co.x), 0.008)
                nx = side * max(nx * side, min(abs(co.x), min_ix))
        return Vector((nx, ny, pos.z))

    smooth_passes = 5 if cut in ("relaxed", "wide") else (3 if cut in ("straight", "bootcut") else 0)
    bisect_planes = [
        (Vector((0.0, 0.0, hem)), Vector((0.0, 0.0, 1.0)), True, False),
        (Vector((0.0, 0.0, rise_z)), Vector((0.0, 0.0, 1.0)), False, True),
    ]
    pants_offset = clamp(0.010 + max(0.0, (waist_ease_r + hip_ease_r) * 0.25), 0.005, 0.025)
    hull_hi = max(crotch + 0.035 * scale, min(rise_z - 0.042 * scale, z0 + 0.55 * height))
    obj = _garment_object(
        human,
        faces,
        "MPFBBottom",
        move_vert,
        offset=pants_offset,
        bisect_planes=bisect_planes,
        solidify=0.0025,
        smooth_below_z=crotch - 0.02 * height,
        smooth_passes=smooth_passes,
        hull_range=(crotch + 0.035 * scale, hull_hi),
        hull_keep_torso=False,
        crotch_z=crotch,
        pants_trim=(hem, rise_z),
    )
    return obj, hem, rise_z


def _garment_boundary_points_world(gobj, extra_points=None) -> list:
    """Collect world-space open-boundary vertices/midpoints for a garment mesh (pre- or post-Solidify)."""
    pts = list(extra_points or ())
    mesh = gobj.data
    mw = gobj.matrix_world
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    b_edges = [e for e in bm.edges if e.is_boundary]
    if not b_edges:
        # Post-Solidify fallback: sharp rim edges connecting outer & inner shells
        thresh = math.radians(68.0)
        b_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thresh]
    for e in b_edges:
        v0 = mw @ e.verts[0].co
        v1 = mw @ e.verts[1].co
        pts.append(v0)
        pts.append(v1)
        pts.append((v0 + v1) * 0.5)
    bm.free()
    # Also include explicit open_boundary vertex group if provided by garment_builder
    for vg_name in ("open_boundary", "boundary_rim"):
        vg = gobj.vertex_groups.get(vg_name)
        if vg is not None:
            gi = vg.index
            for v in mesh.vertices:
                if any(g.group == gi and g.weight > 0.1 for g in v.groups):
                    pts.append(mw @ v.co)
    return pts


def _delete_covered_body_faces(
    human,
    garment_objs=None,
    boundary_margin_mm: float = 12.0,
    open_boundary_pts_map: dict | None = None,
    single_sided_bvh_map: dict | None = None,
    enclosed_footwear: bool = False,
):
    """Hide body polygons strictly beneath opaque garments and >= 12 mm inward from open boundaries via BVHTree."""
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    if garment_objs is None:
        garment_objs = [
            o
            for o in meshes()
            if o != human
            and o.name not in ("MPFBHair", "MPFBHairCore", "MPFBEyes", "MPFBEyebrows", "MPFBEyelashes", "MPFBBeard")
        ]
    garment_entries = []
    deps = bpy.context.evaluated_depsgraph_get()
    b_map = open_boundary_pts_map or {}
    bvh_map = single_sided_bvh_map or {}

    for item in garment_objs:
        if isinstance(item, tuple):
            gobj, m_mm = item[0], float(item[1])
        else:
            gobj, m_mm = item, float(boundary_margin_mm)
        if gobj is None or gobj.type != "MESH" or len(gobj.data.polygons) == 0:
            continue
        bvh = bvh_map.get(gobj.name)
        if bvh is None:
            try:
                bvh = BVHTree.FromObject(gobj, deps)
            except Exception:
                continue
        pts = _garment_boundary_points_world(gobj, extra_points=b_map.get(gobj.name))
        kd = None
        if pts:
            kd = KDTree(len(pts))
            for idx, p in enumerate(pts):
                kd.insert(p, idx)
            kd.balance()
        inv_m = gobj.matrix_world.inverted()
        margin_m = max(0.042, max(12.0, m_mm) / 1000.0)
        garment_entries.append((gobj, bvh, kd, inv_m, margin_m))

    if not garment_entries:
        return

    mesh = human.data
    mw = human.matrix_world
    rot_m = mw.to_3x3()
    body_ids = set(_verts_in_group(human, ["body"]))
    hand_ids = set(_verts_in_group(human, ["l-hand", "r-hand", "hand.L", "hand.R", "LeftHand", "RightHand"]))
    zs = [(mw @ v.co).z for v in mesh.vertices]
    z0, z1 = min(zs), max(zs)
    height = max(1e-4, z1 - z0)
    neck_protect_z = z0 + 0.815 * height
    foot_max_z = z0 + 0.068 * height

    delete_indices = []
    for poly in mesh.polygons:
        vids = poly.vertices
        if body_ids and not all(idx in body_ids for idx in vids):
            continue
        if hand_ids and any(idx in hand_ids for idx in vids):
            continue
        c_world = mw @ poly.center
        if c_world.z >= neck_protect_z:
            continue
        n_world = (rot_m @ poly.normal).normalized()
        v_worlds = [mw @ mesh.vertices[idx].co for idx in vids]

        covered = False
        for gobj, bvh, kd, inv_m, margin_m in garment_entries:
            if gobj.name == "MPFBFootwear" and c_world.z >= foot_max_z:
                continue
            if gobj.name == "MPFBFootwear" and c_world.z < foot_max_z:
                if enclosed_footwear and c_world.z < z0 + 0.048 * height:
                    _loc, _nrm, _idx, near_d = bvh.find_nearest(c_world, 0.060)
                    if _loc is not None and near_d <= 0.055:
                        covered = True
                        break
                _loc, _nrm, _idx, near_d = bvh.find_nearest(c_world, 0.012)
                if _loc is not None and near_d <= 0.008:
                    covered = True
                    break
            if kd is not None:
                _co, _idx, bdist = kd.find(c_world)
                if bdist < margin_m:
                    continue
                if any(kd.find(vw)[2] < margin_m * 0.90 for vw in v_worlds):
                    continue
            o_loc = inv_m @ (c_world + n_world * 0.001)
            d_loc = (inv_m.to_3x3() @ n_world).normalized()
            hit_loc, hit_nrm, _hit_idx, hit_dist = bvh.ray_cast(o_loc, d_loc, 0.095)
            if hit_loc is not None and hit_dist <= 0.095 and d_loc.dot(hit_nrm) > 0.35:
                covered = True
                break
        if covered:
            delete_indices.append(poly.index)

    if delete_indices:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        to_del = [bm.faces[i] for i in delete_indices if i < len(bm.faces)]
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
            bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    # Gently recess any remaining body vertices poking 0..8 mm outside an opaque garment interior
    recessed = False
    inv_hw = mw.inverted().to_3x3()
    for vert in mesh.vertices:
        vi = vert.index
        if body_ids and vi not in body_ids:
            continue
        if hand_ids and vi in hand_ids:
            continue
        vw = mw @ vert.co
        if vw.z >= neck_protect_z:
            continue
        vn = (rot_m @ vert.normal).normalized()
        for gobj, bvh, kd, inv_m, _margin_m in garment_entries:
            if gobj.name == "MPFBFootwear" and vw.z >= foot_max_z:
                continue
            if kd is not None and kd.find(vw)[2] < 0.010:
                continue
            d_loc = (inv_m.to_3x3() @ vn).normalized()
            o_in = inv_m @ (vw + vn * 0.002)
            hit_loc, hit_nrm, _hit_idx, hit_dist = bvh.ray_cast(o_in, -d_loc, 0.012)
            if hit_loc is not None and hit_dist <= 0.012 and d_loc.dot(hit_nrm) > 0.30:
                vert.co -= (inv_hw @ (vn * (hit_dist + 0.003)))
                recessed = True
                break
    if recessed:
        mesh.update()


def _rasterize_beard_boundary_fade(beard_obj, size: int = 512):
    """Compute smooth 0->1 UV alpha mask fading inward from open cheek/lip/neck boundary edges."""
    import numpy as np
    from collections import deque

    fade = np.ones((size, size), dtype=np.float32)
    if beard_obj is None or not beard_obj.data.uv_layers or beard_obj.data.uv_layers.active is None:
        return fade

    mesh = beard_obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    dist = [-1] * len(bm.verts)
    q = deque()
    for e in bm.edges:
        if e.is_boundary:
            for v in e.verts:
                if dist[v.index] != 0:
                    dist[v.index] = 0
                    q.append(v)
    while q:
        cur = q.popleft()
        nd = dist[cur.index] + 1
        if nd > 5:
            continue
        for e in cur.link_edges:
            oth = e.other_vert(cur)
            if dist[oth.index] == -1 or nd < dist[oth.index]:
                dist[oth.index] = nd
                q.append(oth)
    bm.free()

    v_alpha = np.array([clamp((d if d >= 0 else 5) / 3.2, 0.0, 1.0) for d in dist], dtype=np.float32)
    uv_data = mesh.uv_layers.active.data
    fade.fill(0.0)
    for poly in mesh.polygons:
        loops = list(poly.loop_indices)
        if len(loops) < 3:
            continue
        tris = [(loops[0], loops[i], loops[i + 1]) for i in range(1, len(loops) - 1)]
        for l0, l1, l2 in tris:
            u0, v0 = uv_data[l0].uv.x, uv_data[l0].uv.y
            u1, v1 = uv_data[l1].uv.x, uv_data[l1].uv.y
            u2, v2 = uv_data[l2].uv.x, uv_data[l2].uv.y
            a0 = float(v_alpha[mesh.loops[l0].vertex_index])
            a1 = float(v_alpha[mesh.loops[l1].vertex_index])
            a2 = float(v_alpha[mesh.loops[l2].vertex_index])
            px0 = max(0, int(math.floor(min(u0, u1, u2) * size)) - 1)
            px1 = min(size - 1, int(math.ceil(max(u0, u1, u2) * size)) + 1)
            py0 = max(0, int(math.floor(min(v0, v1, v2) * size)) - 1)
            py1 = min(size - 1, int(math.ceil(max(v0, v1, v2) * size)) + 1)
            if px1 < px0 or py1 < py0:
                continue
            gx = (np.arange(px0, px1 + 1, dtype=np.float32)[None, :] + 0.5) / float(size)
            gy = (np.arange(py0, py1 + 1, dtype=np.float32)[:, None] + 0.5) / float(size)
            denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
            if abs(denom) < 1e-10:
                continue
            w0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) / denom
            w1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
            if not np.any(inside):
                continue
            vals = np.clip(w0 * a0 + w1 * a1 + w2 * a2, 0.0, 1.0)
            patch = fade[py0 : py1 + 1, px0 : px1 + 1]
            patch[inside] = np.maximum(patch[inside], vals[inside])

    # Soft 5x5 blur for silky cheek/neck edge transition
    pad = np.pad(fade, 2, mode="edge")
    fade = sum(pad[dy : dy + size, dx : dx + size] for dy in range(5) for dx in range(5)) / 25.0
    return np.clip(fade, 0.0, 1.0)


def _make_beard_material(hair_hex: str, beard_obj=None):
    """Soft alphaMode='BLEND' organic follicle 3D beard PBR material matched to hair color."""
    mat = make_material("MPFBBeard", hair_hex, 0.76, specular=0.07)
    try:
        import numpy as np

        size = 512
        v = (np.arange(size, dtype=np.float32)[:, None] + 0.5) / float(size)
        rng = np.random.default_rng(77)
        noise_fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        noise_med = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        # Anisotropic vertical follicle streaking (zero periodic diagonal stripes)
        follicle = np.zeros_like(noise_fine)
        for dy in range(-5, 6):
            follicle += np.roll(noise_fine, dy, axis=0)
        follicle /= 11.0
        follicle_med = np.zeros_like(noise_med)
        for dy in range(-9, 10):
            follicle_med += np.roll(noise_med, dy, axis=0)
        follicle_med /= 19.0
        strand_tex = np.clip(0.65 * follicle + 0.35 * follicle_med, -1.5, 1.5)

        strand_alpha = np.clip(0.72 + 0.22 * strand_tex, 0.25, 0.96)
        neck_taper = np.clip((v - 0.20) / 0.18, 0.0, 1.0)
        edge_fade = _rasterize_beard_boundary_fade(beard_obj, size=size) * neck_taper
        # Additional 9x9 Gaussian-like feather to erase any hard mouth/cheek polygonal edge
        ef_pad = np.pad(edge_fade, 4, mode="edge")
        edge_soft = sum(ef_pad[dy : dy + size, dx : dx + size] for dy in range(0, 9, 2) for dx in range(0, 9, 2)) / 25.0
        alpha = np.clip(edge_soft * strand_alpha * 0.80, 0.0, 1.0)

        root_dark = 1.0 - 0.14 * np.clip((v - 0.55) / 0.45, 0.0, 1.0)
        target_rgb = np.array(hex_to_rgb(hair_hex, fallback=(0.14, 0.11, 0.09)), dtype=np.float32).reshape(1, 1, 3)
        rgb = np.clip(target_rgb * np.clip(1.0 + 0.07 * strand_tex, 0.88, 1.12)[:, :, None] * root_dark[:, :, None], 0.0, 1.0)
        out = np.empty((size, size, 4), dtype=np.float32)
        out[:, :, :3] = _bleed_alpha_rgb(rgb, np.maximum(alpha, 0.05))
        out[:, :, 3] = alpha
        diff_img = _pack_numpy_image("MPFBBeardTex", out, colorspace="sRGB")

        nt = mat.node_tree
        bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = diff_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if "Alpha" in bsdf.inputs:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass

        du = np.roll(strand_tex, -1, axis=1) - np.roll(strand_tex, 1, axis=1)
        dv = np.roll(strand_tex, -1, axis=0) - np.roll(strand_tex, 1, axis=0)
        nx, ny = -du * 0.9, -dv * 0.35
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        npx = np.stack([0.5 + 0.5 * nx * inv_l, 0.5 + 0.5 * ny * inv_l, 0.5 + 0.5 * inv_l], axis=-1)
        nimg = _pack_numpy_jpeg("MPFBBeardNorm", npx, colorspace="Non-Color", quality=86)
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = nimg
        nnode = nt.nodes.new("ShaderNodeNormalMap")
        nnode.inputs["Strength"].default_value = 0.55
        nt.links.new(ntex.outputs["Color"], nnode.inputs["Color"])
        if "Normal" in bsdf.inputs:
            nt.links.new(nnode.outputs["Normal"], bsdf.inputs["Normal"])

        orm = np.zeros((size, size, 3), dtype=np.float32)
        orm[:, :, 0] = np.clip(root_dark * 0.92, 0.70, 1.0)
        orm[:, :, 1] = np.clip(0.74 - 0.06 * strand_tex, 0.62, 0.84)
        orm_img = _pack_numpy_jpeg("MPFBBeardORM", orm, colorspace="Non-Color", quality=86)
        _connect_orm_texture(nt, bsdf, orm_img)
    except Exception:
        pass
    return mat


def _attach_beard_proxy(human, assets_dir: Path, catalog: dict, facial_hair, hair_hex: str, rig=None):
    """Attach CC0 3D .mhclo beard proxy for short_boxed_beard / full_beard matched to hair color."""
    if isinstance(facial_hair, dict):
        fh_type = str(facial_hair.get("type") or facial_hair.get("style") or "none").lower().strip()
        fh_hex = str(hair_hex or facial_hair.get("hex") or "#1b1817")
    else:
        fh_type = str(facial_hair or "none").lower().strip()
        fh_hex = str(hair_hex or "#1b1817")
    if fh_type not in ("short_boxed_beard", "full_beard"):
        return None
    fh_map = catalog.get("facial_hair") or {}
    rel = fh_map.get(fh_type) or f"garments/facial_hair/{fh_type}.mhclo"
    beard_path = assets_dir / rel
    if not beard_path.is_file():
        return None
    beard = attach_mhclo(human, beard_path, "MPFBBeard", rig=rig)
    if rig is None:
        release_object(beard)
    assign_material(beard, _make_beard_material(fh_hex, beard_obj=beard))
    for poly in beard.data.polygons:
        poly.use_smooth = True
    return beard


def _collect_posed_boundary_points(garment_objs: list) -> tuple[dict, dict]:
    """Collect world-space open-boundary points and single-sided pre-Solidify BVHTrees."""
    from mathutils.bvhtree import BVHTree

    pts_out = {}
    bvh_out = {}
    if not garment_objs:
        return pts_out, bvh_out
    toggled = []
    for gobj in garment_objs:
        if gobj is None or gobj.type != "MESH":
            continue
        mod = gobj.modifiers.get("MF_RimSolidify")
        if mod is not None and mod.show_viewport:
            mod.show_viewport = False
            toggled.append(mod)
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    for gobj in garment_objs:
        if gobj is None or gobj.type != "MESH":
            continue
        try:
            eval_obj = gobj.evaluated_get(deps)
            eval_mesh = eval_obj.to_mesh()
            bm = bmesh.new()
            bm.from_mesh(eval_mesh)
            bm.edges.ensure_lookup_table()
            mw = gobj.matrix_world
            pts = []
            for e in bm.edges:
                if e.is_boundary:
                    v0 = mw @ e.verts[0].co
                    v1 = mw @ e.verts[1].co
                    pts.append(v0)
                    pts.append(v1)
                    pts.append((v0 + v1) * 0.5)
            bvh_out[gobj.name] = BVHTree.FromBMesh(bm)
            bm.free()
            eval_obj.to_mesh_clear()
            if pts:
                pts_out[gobj.name] = pts
        except Exception:
            pass
    for mod in toggled:
        mod.show_viewport = True
    return pts_out, bvh_out


def _resolve_footwear_key(cfg: dict, catalog: dict, clothing_mode: str, wear_style: str) -> str:
    """Resolve canonical footwear archetype across all 5 CC0 shoe models."""
    canonical = ("sneakers_low", "boots_ankle", "loafers_dress", "heels", "sandals_flats")
    aliases = (catalog.get("aliases") or {}).get("footwear") or {}
    ws_map = {
        "with_boots": "boots_ankle",
        "boots": "boots_ankle",
        "boots_ankle": "boots_ankle",
        "heels": "heels",
        "with_heels": "heels",
        "dress": "loafers_dress",
        "loafers": "loafers_dress",
        "loafers_dress": "loafers_dress",
        "sandals": "sandals_flats",
        "flats": "sandals_flats",
        "sandals_flats": "sandals_flats",
        "sneakers": "sneakers_low",
        "sneakers_low": "sneakers_low",
    }

    def _norm(val: str) -> str | None:
        v = str(val or "").lower().strip()
        if not v:
            return None
        v = aliases.get(v, v)
        v = ws_map.get(v, v)
        return v if v in canonical else None

    detected = cfg.get("detected_outfit") or {}
    selected = cfg.get("selected_assets") or {}
    if clothing_mode == "tryon_catalog":
        for tok in str(wear_style or "").split(","):
            hit = _norm(tok)
            if hit:
                return hit
        return "sneakers_low"

    # preserve_user: a real detected shoe wins. wear_style applies when no photo
    # detected one (folded_hem is a cuff, not a shoe, so it is not in ws_map).
    hit = _norm(detected.get("footwear_archetype"))
    if hit:
        return hit
    for tok in str(wear_style or "").split(","):
        hit = _norm(tok)
        if hit:
            return hit
    hit = _norm(selected.get("footwear_id"))
    if hit:
        return hit
    return "sneakers_low"


def publish_closed_library(human, assets_dir, rise, length):
    cloud = _body_cloud(human)
    written = {}
    for name in TOP_SPEC:
        verts, faces, delete_ids = build_closed_top(cloud, name)
        path = assets_dir / "library" / "tops" / f"{name}.mhclo"
        write_bound_mhclo(path, human, verts, faces, delete_ids)
        written[("tops", name)] = path
    for name in CUT_GAP:
        verts, faces, delete_ids, _hem, _rise = build_closed_pants(cloud, name, rise, length)
        path = assets_dir / "library" / "bottoms" / f"{name}.mhclo"
        write_bound_mhclo(path, human, verts, faces, delete_ids)
        written[("bottoms", name)] = path
    return written


def _highpoly_top_id(outfit: dict, selected: dict) -> str:
    """Map the vision vocabulary onto the procedural high-poly clothing cuts."""
    raw = str(outfit.get("top_archetype") or selected.get("top_id") or "tshirt_crew").lower()
    sleeve = str(outfit.get("sleeve_length") or "").lower()
    if raw in ("crop_top", "sports_bra", "tank_top", "camisole") or sleeve == "sleeveless":
        return "tank_top"
    if "hood" in raw:
        return "hoodie_sweater"
    if raw == "sweater_knit":
        return "longsleeve_tee"
    if "button" in raw or "shirt" in raw and sleeve == "long":
        return "button_shirt"
    if sleeve == "long" or "long" in raw:
        return "longsleeve_tee"
    if "relaxed" in raw or "oversized" in raw:
        return "tshirt_relaxed"
    return "tshirt_fitted"


def _highpoly_bottom_cut(outfit: dict, fit: dict, selected: dict) -> str:
    raw = str(fit.get("cut") or selected.get("bottom_cut") or outfit.get("bottom_archetype") or "straight").lower()
    if "skinny" in raw or "legging" in raw:
        return "skinny"
    if "boot" in raw:
        return "bootcut"
    if "wide" in raw or "baggy" in raw:
        return "wide"
    if "relaxed" in raw or "loose" in raw:
        return "relaxed"
    if "slim" in raw:
        return "slim"
    return "straight"


def _relax_scan_hand(human, name, wrist):
    group = human.vertex_groups.get(name)
    if group is None:
        return
    hand = [
        (human.data.vertices[index], weight)
        for index in _verts_in_group(human, [name])
        for weight in (group.weight(index),)
    ]
    if len(hand) < 20:
        return
    ordered = sorted((vert.co - wrist for vert, _weight in hand), key=lambda delta: delta.length_squared)
    fingertips = ordered[-max(3, len(ordered) // 20):]
    direction = (sum(fingertips, Vector()) / len(fingertips))
    reach = direction.length
    if not 0.08 <= reach <= 0.26:
        return
    direction.normalize()
    inward = Vector((-math.copysign(1.0, wrist.x), 0.0, 0.0))
    axis = direction.cross(inward)
    if axis.length < 0.15:
        return
    knuckles = wrist + direction * (reach * 0.53)
    axis.normalize()
    for vert, weight in hand:
        offset = vert.co - knuckles
        amount = clamp(offset.dot(direction) / (reach * 0.47), 0.0, 1.0)
        if amount > 0:
            bend = Quaternion(axis, math.radians(19.0) * amount * amount * weight)
            vert.co = knuckles + bend @ offset
    human.data.update()


def _import_realistic_base(path: Path, height_cm: float):
    if not path.is_file():
        raise FileNotFoundError(f"Realistic base not found: {path}")
    bpy.ops.import_scene.gltf(filepath=str(path))
    for obj in list(bpy.context.scene.objects):
        if obj.type in {"LIGHT", "CAMERA"} or (
            obj.type == "MESH" and obj.name == "Icosphere" and not obj.data.materials
        ):
            bpy.data.objects.remove(obj, do_unlink=True)

    bodies = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not bodies:
        raise RuntimeError(f"The realistic base has no mesh: {path}")
    by_name = {obj.name: obj for obj in bodies}
    human = by_name.get("MPFBHuman") or max(bodies, key=lambda obj: len(obj.data.vertices))
    human.name = "MPFBHuman"
    rig = human.find_armature()
    if rig is not None:
        rig.animation_data_clear()
        for bone in rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    # The fitted MPFB export has missing skin under its original clothing.
    # Keep those layers as part of the base when generating from that export.
    source_outfit = {
        slot: by_name[name]
        for slot, name in (("top", "MPFBTop"), ("bottom", "MPFBBottom"))
        if name in by_name
    }
    body_points = _world_points(human)
    if source_outfit:
        z_min = min((obj.matrix_world @ Vector(corner)).z for obj in bodies for corner in obj.bound_box)
        z_max = max((obj.matrix_world @ Vector(corner)).z for obj in bodies for corner in obj.bound_box)
    else:
        z_min = min(p.z for p in body_points)
        z_max = max(p.z for p in body_points)
    if z_max - z_min < 1e-4:
        raise RuntimeError(f"The realistic base has no usable height: {path}")
    center = Vector((
        0.5 * (min(p.x for p in body_points) + max(p.x for p in body_points)),
        0.5 * (min(p.y for p in body_points) + max(p.y for p in body_points)),
        z_min,
    ))
    factor = (height_cm / 100.0) / (z_max - z_min) if height_cm >= 80 else 1.0
    placement = Matrix.Scale(factor, 4) @ Matrix.Translation(-center)
    # The fitted garments and face are static. Bake the matching body in its
    # rest position so a GLB importer does not draw bone shapes over the model.
    for obj in bodies:
        obj.data.transform(placement @ obj.matrix_world, shape_keys=True)
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        for modifier in list(obj.modifiers):
            if modifier.type == "ARMATURE":
                obj.modifiers.remove(modifier)
        obj.data.update()
    hand_anchors = {}
    if rig is not None:
        for name in ("LeftHand", "RightHand"):
            bone = rig.data.bones.get(name)
            if bone is not None:
                hand_anchors[name] = placement @ rig.matrix_world @ bone.head_local
    for armature in [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]:
        bpy.data.objects.remove(armature, do_unlink=True)
    bpy.context.view_layer.update()
    return human, bodies, source_outfit, hand_anchors


def _recolor_realistic_outfit(source_outfit, colors, outfit):
    detected_colors = outfit.get("colors") or {}
    for slot, obj in source_outfit.items():
        color = colors.get(slot) or detected_colors.get(f"{slot}_hex")
        if not color:
            continue
        for index, material in enumerate(obj.data.materials):
            if material is None or material.node_tree is None:
                continue
            material = material.copy()
            obj.data.materials[index] = material
            shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
            if shader is None:
                continue
            base = shader.inputs["Base Color"]
            for link in list(base.links):
                material.node_tree.links.remove(link)
            base.default_value = (*hex_to_linear_rgb(str(color)), 1.0)


def _apply_highpoly_face_decal(human, face_path: str | None, face_mask_path: str | None = None) -> bool:
    """Project the normalized portrait onto a thin front-face decal.

    The realistic bases do not share MPFB's UV layout, so ``paint_face_2k``
    cannot safely be used on them. This topology-independent projection keeps
    a user's visible facial detail without modifying the supplied base UVs.
    """
    if not face_path or not face_mask_path:
        return False
    try:
        image = bpy.data.images.load(str(face_path), check_existing=False)
        mask_image = bpy.data.images.load(str(face_mask_path), check_existing=False)
    except Exception:
        return False
    if tuple(image.size) != tuple(mask_image.size) or min(image.size) < 16:
        return False

    verts = list(human.data.vertices)
    if len(verts) < 20:
        return False
    z0 = min(v.co.z for v in verts)
    z1 = max(v.co.z for v in verts)
    height = max(1e-4, z1 - z0)
    head = [v for v in verts if v.co.z > z0 + 0.80 * height]
    if len(head) < 20:
        return False
    cx = sum(v.co.x for v in head) / len(head)
    # The source bases face -Y. Select only the facial hemisphere, not the
    # rear scalp, before making a separate textured surface.
    y_front = min(v.co.y for v in head)
    y_back = max(v.co.y for v in head)
    depth = max(1e-4, y_back - y_front)
    xs = [v.co.x for v in head]
    face_half_width = max(0.035, 0.47 * (max(xs) - min(xs)))
    face_z0 = z0 + 0.815 * height
    face_z1 = z0 + 0.992 * height
    selected = {
        v.index
        for v in head
        if abs(v.co.x - cx) <= face_half_width
        and face_z0 <= v.co.z <= face_z1
        and v.co.y <= y_front + 0.43 * depth
    }
    polys = [p for p in human.data.polygons if len(p.vertices) >= 3 and all(i in selected for i in p.vertices)]
    if len(polys) < 8:
        return False

    old_to_new = {}
    positions = []
    uvs = []
    for poly in polys:
        for index in poly.vertices:
            if index in old_to_new:
                continue
            v = human.data.vertices[index].co
            old_to_new[index] = len(positions)
            positions.append((v.x, v.y - 0.0008, v.z))
            u = clamp(0.5 + 0.5 * (v.x - cx) / face_half_width, 0.0, 1.0)
            w = clamp((v.z - face_z0) / max(1e-4, face_z1 - face_z0), 0.0, 1.0)
            uvs.append((u, w))
    faces = [tuple(old_to_new[i] for i in poly.vertices) for poly in polys]
    mesh = bpy.data.meshes.new("PersonalizedFaceProjection")
    mesh.from_pydata(positions, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for loop_index in poly.loop_indices:
            vertex_index = mesh.loops[loop_index].vertex_index
            uv_layer.data[loop_index].uv = uvs[vertex_index]
    decal = bpy.data.objects.new("MPFBPersonalizedFace", mesh)
    bpy.context.scene.collection.objects.link(decal)

    material = make_material("MPFBPersonalizedFaceMaterial", "#d4ab98", 0.52, specular=0.28)
    nt = material.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mask_tex = nt.nodes.new("ShaderNodeTexImage")
    mask_tex.image = mask_image
    nt.links.new(mask_tex.outputs["Color"], bsdf.inputs["Alpha"])
    material.surface_render_method = "DITHERED"
    mesh.materials.append(material)
    return True


def _portrait_for_projection(cfg, option):
    quality = (cfg.get("pose_quality") or {}).get("face_reference_quality") or {}
    face_path = cfg.get("face_crop_path")
    mask_path = cfg.get("face_parse_mask_path")
    if cfg.get(option) and quality.get("usable") and face_path and mask_path:
        if Path(face_path).is_file() and Path(mask_path).is_file():
            return face_path
    return None


def _calibrate_base_complexion(human, skin_hex):
    """Tint warm skin texels without replacing the base face, hair, or UVs."""
    import numpy as np

    material = human.active_material
    if material is None or material.node_tree is None:
        return
    shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if shader is None or not shader.inputs["Base Color"].links:
        return
    texture = shader.inputs["Base Color"].links[0].from_node
    if texture.type != "TEX_IMAGE" or texture.image is None:
        return
    source = texture.image
    width, height = source.size
    if min(width, height) < 16 or source.channels != 4:
        return

    values = np.empty(width * height * 4, dtype=np.float32)
    source.pixels.foreach_get(values)
    rgb = values.reshape((-1, 4))[:, :3]
    red, green, blue = rgb.T
    warmth = np.minimum(red - green, green - blue)
    luma = 0.21 * red + 0.72 * green + 0.07 * blue
    mask = np.clip((warmth - 0.018) * 21.0, 0.0, 1.0) * np.clip((luma - 0.24) * 7.0, 0.0, 1.0)
    sample = rgb[mask > 0.55][::8]
    if len(sample) < 100:
        return
    delta = np.clip(
        (np.asarray(hex_to_rgb(skin_hex)) - np.median(sample, axis=0)) * 0.35,
        -0.04, 0.04,
    )
    rgb[:] = np.clip(rgb + mask[:, None] * delta, 0.0, 1.0)
    image = bpy.data.images.new("CalibratedBaseColor", width, height, alpha=True)
    image.colorspace_settings.name = source.colorspace_settings.name
    image.pixels.foreach_set(values)
    image.pack()
    texture.image = image


def _export_highpoly_avatar(output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        bpy.ops.export_scene.gltf(
            filepath=output_path,
            export_format="GLB",
            export_lights=True,
            export_apply=False,
            export_animations=False,
            export_skins=False,
            export_normals=True,
            export_tangents=True,
            export_image_format="AUTO",
        )
    except TypeError:
        bpy.ops.export_scene.gltf(
            filepath=output_path, export_format="GLB", export_lights=True,
            export_apply=False, export_animations=False, export_skins=False,
        )
    _strip_optional_extensions_required(output_path)


def _clear_fitted_sleeves(shirt, body, arm_ids):
    from mathutils.bvhtree import BVHTree

    # High-poly garments and their body share the same baked coordinates.
    zs = [v.co.z for v in body.data.vertices]
    ground = min(zs)
    height = max(zs) - ground
    scale = height / 1.70
    surface = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    for vert in shirt.data.vertices:
        x, _, z = vert.co
        level = (z - ground) / height
        shoulder = 0.08 * scale < abs(x) < 0.31 * scale and 0.72 < level < 0.86
        sleeve = 0.12 * scale < abs(x) < 0.49 * scale and 0.48 < level < 0.83
        if not (shoulder or sleeve):
            continue
        hit, normal, face_index, _ = surface.find_nearest(vert.co, 0.055 * scale)
        if hit is None:
            continue
        if not shoulder and not all(index in arm_ids for index in body.data.polygons[face_index].vertices):
            continue
        separation = (vert.co - hit).dot(normal)
        clearance = 0.007 * scale
        if separation < clearance:
            vert.co += normal * min(clearance - separation, 0.042 * scale)
    shirt.data.update()


def _closed_shell_object(name: str, bound_verts, faces, *, is_pants: bool, crotch_z=None, arm_fit=None):
    """Create a clean, independent garment shell from body contour rings.

    High-detail scan bases may include baked underwear geometry and do not share
    MPFB topology.  Copying their individual faces produces holes and detached
    fragments.  Contour shells are deliberately independent and opaque.
    """
    if not bound_verts or not faces:
        raise RuntimeError(f"Could not build {name}: no usable contour shell")
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(v[1], v[2], v[3]) for v in bound_verts], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True
    _add_front_back_atlas_uv(mesh, is_pants=is_pants, crotch_z=crotch_z)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    stages = ("SUBSURF", "SOLIDIFY") if arm_fit else ("SOLIDIFY", "SUBSURF")
    for stage in stages:
        if stage == "SUBSURF":
            modifier = obj.modifiers.new(name="Fabric smoothing", type=stage)
            modifier.levels = 2
            modifier.render_levels = 2
        else:
            modifier = obj.modifiers.new(name="Fabric thickness", type=stage)
            modifier.thickness = 0.0025
            modifier.offset = 0.0
            modifier.use_rim = True
        try:
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        except Exception:
            pass
        if stage == "SUBSURF" and arm_fit:
            _clear_fitted_sleeves(obj, *arm_fit)
    obj.select_set(False)
    return obj


def build_highpoly_avatar_360(cfg: dict) -> None:
    """Generate a fitted, coloured outfit directly over the realistic base.

    Unlike MPFB clothing, these shells are sampled from the high-detail body
    surface itself. Therefore height, inseam, girths and clothing cuts stay in
    the same coordinate system rather than relying on MPFB-only topology.
    """
    output_path = str(cfg["output_path"])
    measurements = cfg.get("measurements") or {}
    body_morphs = cfg.get("body_morphs") or {}
    face_morphs = cfg.get("face_morphs") or {}
    colors = cfg.get("colors") or {}
    selected = cfg.get("selected_assets") or {}
    outfit = dict(cfg.get("detected_outfit") or {})
    fit = dict(cfg.get("fit_options") or {})
    product_fit = cfg.get("product_fit") or {}
    human, base_meshes, source_outfit, hand_anchors = _import_realistic_base(
        Path(str(cfg["realistic_base_path"])), fnum(measurements, "height_cm", 0.0)
    )
    inseam_cm = fnum(measurements, "inseam_cm", 0.0)

    if source_outfit:
        apply_inseam(
            human, inseam_cm, [obj for obj in base_meshes if obj != human], preserve_height=True,
        )
        _recolor_realistic_outfit(source_outfit, colors, outfit)
        final_place(human)
        add_studio_lights(human)
        _export_highpoly_avatar(output_path)
        print(f"HIGH_POLY_DYNAMIC_OK:{output_path}:source_outfit=true", flush=True)
        return

    # Body features are applied before sampling the garment surfaces.
    arm_ids = set(_verts_in_group(
        human, ["LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"],
    ))
    upper_factor = apply_inseam(human, inseam_cm, preserve_height=True)
    girths = apply_girths(human, measurements, body_morphs, excluded_arm_ids=arm_ids, passes=3)
    report = {f"{region}_circ_cm": round(value, 1) for region, value in girths.items()}
    print(f"ANTHROPOMETRY_REPORT: {json.dumps(report)}", flush=True)
    apply_face_morphs(human, face_morphs)
    face_quality = (cfg.get("pose_quality") or {}).get("face_reference_quality") or {}
    if face_quality.get("usable") and colors.get("skin"):
        _calibrate_base_complexion(human, colors["skin"])
    # The topology-independent decal is experimental. On some high-poly base
    # variants it creates repeated horizontal bands across the face/neck, so
    # it remains an explicit opt-in rather than corrupting a delivered avatar.
    portrait_applied = False
    face_path = _portrait_for_projection(cfg, "enable_highpoly_face_decal")
    if face_path:
        portrait_applied = _apply_highpoly_face_decal(
            human,
            face_path,
            cfg.get("face_parse_mask_path"),
        )

    rise = str(fit.get("rise") or "mid_rise").lower()
    if rise not in ("low_rise", "mid_rise", "high_rise"):
        rise = "mid_rise"
    length = str(fit.get("length") or "full_length").lower()
    if length not in ("cropped", "ankle", "full_length", "extra_long", "shorts"):
        length = "shorts" if str(outfit.get("bottom_archetype") or "").lower() == "shorts" else "full_length"
    top_id = _highpoly_top_id(outfit, selected)
    cut = _highpoly_bottom_cut(outfit, fit, selected)

    cloud = _body_cloud(human)
    torso_cloud = [point for point in cloud if point[0] not in arm_ids] if arm_ids else cloud
    arm_cloud = [point for point in cloud if point[0] in arm_ids] if arm_ids else None
    look = str(fit.get("preferred_look") or "").lower()
    ease_scale = {"tight": 0.80, "relaxed": 1.30, "loose": 1.30}.get(look, 1.0)
    sleeve_length = str(outfit.get("sleeve_length") or "").lower()
    if sleeve_length not in ("short", "three_quarter", "long"):
        sleeve_length = None
    top_verts, top_faces, _top_covered = build_closed_top(
        cloud, top_id, torso_cloud=torso_cloud if arm_ids else None,
        arm_cloud=arm_cloud or None, ease_scale=ease_scale, sleeve_length=sleeve_length,
    )
    bottom_verts, bottom_faces, _bottom_covered, _bottom_hem, _bottom_rise = build_closed_pants(
        torso_cloud, cut, rise, length, join_legs=True, product_fit=product_fit, measurements=measurements,
    )
    _z0, _height = _cloud_span(torso_cloud)
    crotch_z = _crotch_z(torso_cloud, _z0, _height)
    bottom = _closed_shell_object(
        "RealisticBottom", bottom_verts, bottom_faces, is_pants=True,
        crotch_z=crotch_z,
    )
    top = _closed_shell_object(
        "RealisticTop", top_verts, top_faces, is_pants=False,
        arm_fit=(human, arm_ids) if arm_cloud and top_id != "tank_top" else None,
    )
    # Finger flex starts past the palm. It must not influence the direction
    # and length of a sleeve, which ends near the wrist.
    crown = _z0 + _height
    for name, wrist in hand_anchors.items():
        wrist.z = crown + (wrist.z - crown) * upper_factor
        _relax_scan_hand(human, name, wrist)
    top.name = "RealisticTop"
    bottom.name = "RealisticBottom"

    top_color = str(colors.get("top") or (outfit.get("colors") or {}).get("top_hex") or "#e3e4eb")
    bottom_color = str(colors.get("bottom") or (outfit.get("colors") or {}).get("bottom_hex") or "#315b81")
    tex_paths = {
        "top": cfg.get("top_tex_path"),
        "top_back": cfg.get("side_top_tex_path"),
        "bottom": cfg.get("bottom_tex_path"),
        "bottom_back": cfg.get("side_bottom_tex_path"),
    }
    pattern = outfit.get("patterns") or {}
    garment_source = str(cfg.get("garment_source") or "procedural")
    top_archetype = "sweater_knit" if outfit.get("top_archetype") == "sweater_knit" else top_id
    if cfg.get("catalog_top_uploaded"):
        garment_builder._ensure_waistband_over_top(
            bottom, top, _bottom_rise, crotch_z,
            top_archetype=str(outfit.get("top_archetype") or top_id),
        )
    top_mat = garment_builder.build_archetype_pbr_material(
        "RealisticTopMaterial", archetype=top_archetype, slot="top", hex_color=top_color,
        tex_path=tex_paths["top"], side_tex_path=tex_paths["top_back"],
        garment_source=garment_source, pattern=str(pattern.get("top") or "solid"),
        preferred_look=str(fit.get("preferred_look") or "perfect_fit"),
        wear_style=str(fit.get("wear_style") or "casual"),
    )
    bottom_mat = garment_builder.build_archetype_pbr_material(
        "RealisticBottomMaterial", archetype="jeans_" + cut, slot="bottom", hex_color=bottom_color,
        tex_path=tex_paths["bottom"], side_tex_path=tex_paths["bottom_back"],
        garment_source=garment_source, pattern=str(pattern.get("bottom") or "denim_twill"),
        preferred_look=str(fit.get("preferred_look") or "perfect_fit"),
        wear_style=str(fit.get("wear_style") or "casual"),
        wash_type=str(fit.get("wash_type") or ""),
        stretch_preference=str(fit.get("stretch_preference") or ""),
        folded_hem=bool(fit.get("folded_hem")),
        is_zip_front=True,
    )
    top.data.materials.append(top_mat)
    bottom.data.materials.append(bottom_mat)

    # Centre and ground body and newly created clothes together. The imported
    # base PBR material is deliberately retained, preserving its face/skin maps.
    z_min = min(p.z for obj in meshes() for p in _world_points(obj))
    for obj in bpy.context.scene.objects:
        if obj.parent is None:
            obj.location.z -= z_min
    bpy.context.view_layer.update()
    add_studio_lights(human)
    _export_highpoly_avatar(output_path)
    print(
        f"HIGH_POLY_DYNAMIC_OK:{output_path}:portrait_projection={str(portrait_applied).lower()}",
        flush=True,
    )


def build_mpfb2_avatar_360(cfg: dict) -> None:
    output_path = str(cfg["output_path"])
    assets_dir = Path(str(cfg["assets_dir"]))
    catalog = json.loads((assets_dir / "catalog.json").read_text(encoding="utf-8"))
    gender = str(cfg.get("gender") or "female").lower()
    if gender not in ("female", "male"):
        gender = "female"
    measurements = cfg.get("measurements") or {}
    body_morphs = cfg.get("body_morphs") or {}
    face_morphs = cfg.get("face_morphs") or {}
    selected = cfg.get("selected_assets") or {}
    colors = cfg.get("colors") or {}
    fit = cfg.get("fit_options") or {}
    rise = str(fit.get("rise") or "mid_rise").lower()
    if rise not in ("low_rise", "mid_rise", "high_rise"):
        rise = "mid_rise"
    raw_len = str(fit.get("length") or "full_length").lower()
    first_len = next((t.strip() for t in raw_len.split(",") if t.strip()), "full_length")
    if first_len not in ("extra_long", "full_length", "shorts"):
        first_len = first_len.replace("_length", "")
    if first_len == "full":
        first_len = "full_length"
    length = first_len if first_len in ("cropped", "ankle", "full_length", "extra_long", "shorts") else "full_length"
    wear_style = str(fit.get("wear_style") or "casual").lower().strip()
    preferred_look = str(fit.get("preferred_look") or "perfect_fit").lower().strip()
    wash_type = str(fit.get("wash_type") or "").lower().strip()

    clothing_mode = str(cfg.get("clothing_mode") or "auto").lower().strip()
    if clothing_mode == "auto":
        pfit = cfg.get("product_fit") or {}
        has_cat = bool(
            str(cfg.get("garment_source") or "").lower().strip() == "garment_photo"
            or pfit.get("product_waist_cm")
            or pfit.get("product_hip_cm")
            or pfit.get("product_inseam_cm")
            or pfit.get("fabric_stretch_percentage") is not None
            or pfit.get("size_label")
            or wash_type
        )
        clothing_mode = "tryon_catalog" if has_cat else "preserve_user"

    detected_outfit = dict(cfg.get("detected_outfit") or {})
    if str(selected.get("hair_id") or "").lower().strip() == "hijab":
        detected_outfit["hijab_detected"] = True
        detected_outfit["headwear_eyewear"] = "hijab"

    human, height_cm, human_service, loaded_face = create_mpfb_human(
        gender,
        measurements,
        body_morphs,
        age=cfg.get("age"),
        body_shape=cfg.get("body_shape"),
        side_profile=cfg.get("side_profile"),
        face_morphs=face_morphs,
        face_profile=cfg.get("face_profile"),
        assets_dir=assets_dir,
        face_asymmetry=cfg.get("face_asymmetry"),
        brow_metrics=cfg.get("brow_metrics"),
    )
    bpy.context.view_layer.objects.active = human
    human.select_set(True)
    bake_shape_keys(human)
    orient_body(human)
    apply_inseam(human, fnum(measurements, "inseam_cm", 0.0))
    scale_height(human, height_cm / 100.0)
    apply_girths(human, measurements, body_morphs, passes=2)
    if loaded_face == 0:
        apply_face_morphs(human, face_morphs)

    rig_res = anatomy_morphs.apply_relaxed_pose(
        human, human_service, gender=gender, keep_rig=True, subtle_asymmetry=True
    )
    rig = rig_res if (rig_res is not None and not isinstance(rig_res, bool) and getattr(rig_res, "type", None) == "ARMATURE") else None

    aliases = (catalog.get("aliases") or {}).get("bottoms") or {}
    cut = str(fit.get("cut") or cfg.get("cut") or selected.get("bottom_cut") or "straight").lower().strip()
    cut = aliases.get(cut, cut)
    fit_opts_eff = dict(fit)
    fit_opts_eff["cut"] = cut
    fit_opts_eff["length"] = length
    fit_opts_eff["rise"] = rise
    fit_opts_eff["category"] = str(fit.get("category") or cfg.get("category") or "").lower().strip()
    fit_opts_eff["category_name"] = str(fit.get("category_name") or cfg.get("category_name") or "").strip()

    hair_aliases = (catalog.get("aliases") or {}).get("hair") or {}
    hair_id = str(selected.get("hair_id") or ("short_crop" if gender == "male" else "layered_shoulder_waves_2c")).lower().strip()
    hair_id = hair_aliases.get(hair_id, hair_id)
    hair_key = hair_id if hair_id in catalog.get("hair", {}) else ("short_crop" if gender == "male" else "layered_shoulder_waves_2c")
    hair_path = assets_dir / catalog["hair"][hair_key]

    shoe_key = _resolve_footwear_key(cfg, catalog, clothing_mode, wear_style)
    shoe_rel = (catalog.get("footwear") or {}).get(shoe_key) or (catalog.get("footwear") or {}).get("sneakers_low")
    shoe_path = assets_dir / shoe_rel
    if not hair_path.is_file():
        raise FileNotFoundError(hair_path)
    if not shoe_path.is_file():
        raise FileNotFoundError(shoe_path)

    tex_paths = {
        "top_tex_path": cfg.get("top_tex_path"),
        "side_top_tex_path": cfg.get("side_top_tex_path"),
        "bottom_tex_path": cfg.get("bottom_tex_path"),
        "side_bottom_tex_path": cfg.get("side_bottom_tex_path"),
        "garment_source": cfg.get("garment_source"),
        "catalog_top_uploaded": cfg.get("catalog_top_uploaded"),
    }
    assembled = garment_builder.assemble_outfit(
        human,
        rig,
        outfit_spec=detected_outfit,
        clothing_mode=clothing_mode,
        fit_params=fit_opts_eff,
        assets_dir=assets_dir,
        catalog=catalog,
        gender=gender,
        measurements=measurements,
        selected_assets=selected,
        colors=colors,
        fit_options=fit_opts_eff,
        product_fit=cfg.get("product_fit"),
        tex_paths=tex_paths,
        shoes_obj=None,
    )
    shoe_key = _resolve_footwear_key(
        {**cfg, "detected_outfit": {**detected_outfit, "footwear_archetype": assembled.get("footwear_archetype") or shoe_key}},
        catalog,
        clothing_mode,
        wear_style,
    )
    shoe_rel = (catalog.get("footwear") or {}).get(shoe_key) or (catalog.get("footwear") or {}).get("sneakers_low")
    shoe_path = assets_dir / shoe_rel

    shoes = attach_mhclo(human, shoe_path, "MPFBFootwear", rig=rig)
    if rig is None:
        release_object(shoes)
    for poly in shoes.data.polygons:
        poly.use_smooth = True

    has_hijab = (
        assembled.get("headwear") is not None and assembled["headwear"].name == "MPFBHijab"
    ) or hair_key == "hijab"
    hair = None
    if not has_hijab:
        hair = attach_mhclo(human, hair_path, "MPFBHair", rig=rig)
        if rig is None:
            release_object(hair)
        for poly in hair.data.polygons:
            poly.use_smooth = True

    hair_hex = str(colors.get("hair") or "#31271d")
    eye_hex = str(colors.get("eye") or "#6b4a32")
    brows_occluded = bool(
        (cfg.get("brow_metrics") or {}).get("brows_occluded")
        or (cfg.get("face_profile") or {}).get("brows_occluded")
        or cfg.get("brows_occluded")
    )
    face_asset_objs = []
    face_assets_ok = add_mpfb_face_assets(
        human,
        assets_dir,
        eye_hex,
        hair_hex,
        eyebrow_id=selected.get("eyebrow_id"),
        gender=gender,
        brows_occluded=brows_occluded,
        rig=rig,
        out_objects=face_asset_objs,
    )
    beard = None
    if gender == "male":
        beard = _attach_beard_proxy(human, assets_dir, catalog, cfg.get("facial_hair"), hair_hex, rig=rig)

    rigged_extras = list(assembled.get("garments") or []) + [
        o for o in ([shoes, hair, beard] + face_asset_objs) if o is not None
    ]
    if rig is not None:
        anatomy_morphs.finalize_pose_and_ground(human, rig, extra_objects=rigged_extras, ground=True)
    for o in rigged_extras:
        if o is not None:
            release_object(o)

    garment_objs = list(assembled.get("garments") or [])
    final_place()
    open_boundary_pts_map, single_sided_bvh_map = _collect_posed_boundary_points(garment_objs)
    garment_builder.bake_garment_modifiers(garment_objs)

    # Post-pose clearance so posed knees/calves/elbows/shoulders/inner shirts never poke through garments
    def _post_pose_clear(
        garment_obj,
        ref_obj,
        min_clr: float,
        search_r: float = 0.035,
        max_clr: float | None = None,
    ) -> None:
        """Keep a garment outside its reference and, for fitted garments, nearby.

        The old pass only fixed intersections.  That leaves a visibly floating
        waistband or shirt hem when a pose/morph expands the body after the
        garment has been created.  ``max_clr`` is deliberately opt-in so
        relaxed pieces retain their designed ease and drape.
        """
        if garment_obj is None or ref_obj is None or not garment_obj.data.vertices:
            return
        from mathutils.bvhtree import BVHTree as _PostBVH
        _deps = bpy.context.evaluated_depsgraph_get()
        try:
            _r_bvh = _PostBVH.FromObject(ref_obj, _deps)
            _rmw = ref_obj.matrix_world
            _rinv = _rmw.inverted()
            _gmw = garment_obj.matrix_world
            _ginv = _gmw.inverted()
            _changed = False
            for _v in garment_obj.data.vertices:
                _pw = _gmw @ _v.co
                _pl = _rinv @ _pw
                _loc, _nrm, _idx, _dist = _r_bvh.find_nearest(_pl, search_r)
                if _loc is not None and _nrm is not None and Vector(_nrm).length > 1e-6:
                    _nw = (_rmw.to_3x3() @ Vector(_nrm)).normalized()
                    _lw = _rmw @ _loc
                    _signed = (_pw - _lw).dot(_nw)
                    if _signed < min_clr:
                        _pw = _lw + _nw * min_clr
                        _v.co = _ginv @ _pw
                        _changed = True
                    elif max_clr is not None and _signed > max_clr:
                        _pw = _lw + _nw * max_clr
                        _v.co = _ginv @ _pw
                        _changed = True
            if _changed:
                garment_obj.data.update()
        except Exception:
            pass

    _g_by_name = {g.name: g for g in garment_objs if g is not None}
    _close_fit = preferred_look in ("perfect_fit", "fitted", "tailored")
    # Only skinny styles are pulled tight against the leg.
    _bottom_arch = str(((assembled.get("slots") or {}).get("bottom") or {}).get("archetype") or "")
    if cfg.get("catalog_top_uploaded") and _bottom_arch == "jeans_straight":
        garment_builder.relax_straight_leg_drape(_g_by_name.get("MPFBBottom"), human)
    _post_pose_clear(
        _g_by_name.get("MPFBBottom"), human, 0.0040,
        0.050 if _close_fit else 0.035,
        max_clr=0.014 if _close_fit and _bottom_arch in ("jeans_skinny", "leggings") else None,
    )
    _post_pose_clear(
        _g_by_name.get("MPFBTop"), human, 0.0035,
        0.040 if _close_fit else 0.030,
        max_clr=0.011 if _close_fit else None,
    )
    _post_pose_clear(_g_by_name.get("MPFBOuterwear"), human, 0.0055, 0.035)
    _post_pose_clear(_g_by_name.get("MPFBOuterwear"), _g_by_name.get("MPFBTop"), 0.0050, 0.035)
    _post_pose_clear(_g_by_name.get("MPFBOuterwear"), _g_by_name.get("MPFBBottom"), 0.0060, 0.035)

    # Run toe-box clearance BEFORE upper shaft tucking so toes clear skin without inflating tucked boot shafts
    if shoes is not None and shoe_key != "sandals_flats":
        _ensure_footwear_toe_clearance(shoes, human, clearance=0.006)

    # Radially tuck upper boot shaft strictly inside non-skinny pants/jeans hems and ensure clean outer cuff clearance
    _bot_obj = _g_by_name.get("MPFBBottom")
    _bot_arch = str(((assembled.get("slots") or {}).get("bottom") or {}).get("archetype") or "")
    if (
        _bot_obj is not None
        and shoes is not None
        and _bot_arch not in ("jeans_skinny", "leggings", "shorts")
        and not _bot_arch.startswith("skirt_")
        and _bot_obj.data.vertices
        and shoes.data.vertices
    ):
        try:
            _hmw = human.matrix_world
            _hzs = [(_hmw @ _hv.co).z for _hv in human.data.vertices]
            _hz0 = min(_hzs) if _hzs else 0.0
            _hh = max(1e-4, (max(_hzs) - _hz0) if _hzs else 1.70)
            _bmw = _bot_obj.matrix_world
            _binv = _bmw.inverted()
            _smw = shoes.matrix_world
            _sinv = _smw.inverted()
            _bot_world = [_bmw @ _v.co for _v in _bot_obj.data.vertices]
            _shoe_world = [_smw @ _sv.co for _sv in shoes.data.vertices]
            _z_hem_w = min(_p.z for _p in _bot_world)
            _z_shoe_max = max(_p.z for _p in _shoe_world)
            _mid_x = 0.5 * (min(_p.x for _p in _shoe_world) + max(_p.x for _p in _shoe_world))
            _shaft_start_z = max(_z_hem_w - 0.004, _hz0 + 0.056 * _hh)
            if _z_shoe_max > _shaft_start_z + 0.015:
                _leg_rings = {}
                for _side in (-1, 1):
                    _side_bot = [
                        _p for _p in _bot_world
                        if (_p.x >= _mid_x if _side > 0 else _p.x < _mid_x)
                        and (_shaft_start_z <= _p.z <= _z_shoe_max + 0.03)
                    ]
                    if len(_side_bot) >= 12:
                        _cx = sum(_p.x for _p in _side_bot) / len(_side_bot)
                        _cy = sum(_p.y for _p in _side_bot) / len(_side_bot)
                        _rs = sorted(math.hypot(_p.x - _cx, _p.y - _cy) for _p in _side_bot)
                        _inner_r = max(0.025, _rs[int(0.15 * len(_rs))] - 0.007)
                        _leg_rings[_side] = (_cx, _cy, _inner_r)
                _changed_s = False
                for _sv, _pw in zip(shoes.data.vertices, _shoe_world):
                    if _pw.z < _shaft_start_z:
                        continue
                    _side = 1 if _pw.x >= _mid_x else -1
                    _ring = _leg_rings.get(_side)
                    if _ring is None:
                        continue
                    _cx, _cy, _max_r = _ring
                    _dx = _pw.x - _cx
                    _dy = _pw.y - _cy
                    _r = math.hypot(_dx, _dy)
                    if _r > _max_r > 1e-4:
                        _blend = max(0.0, min(1.0, (_pw.z - _shaft_start_z) / 0.025))
                        _new_r = _r + (_max_r - _r) * _blend
                        _scale = _new_r / _r
                        _sv.co = _sinv @ Vector((_cx + _dx * _scale, _cy + _dy * _scale, _pw.z))
                        _changed_s = True
                if _changed_s:
                    shoes.data.update()
                    _shoe_world = [_smw @ _sv.co for _sv in shoes.data.vertices]
                # Ensure lower jeans hem radially clears the tucked boot shaft by >= 4 mm
                _changed_b = False
                for _bv, _bw in zip(_bot_obj.data.vertices, _bot_world):
                    if _bw.z < _shaft_start_z - 0.005 or _bw.z > _z_shoe_max + 0.015:
                        continue
                    _side = 1 if _bw.x >= _mid_x else -1
                    _ring = _leg_rings.get(_side)
                    if _ring is None:
                        continue
                    _cx, _cy, _max_r = _ring
                    _dx = _bw.x - _cx
                    _dy = _bw.y - _cy
                    _r = math.hypot(_dx, _dy)
                    _req_r = _max_r + 0.005
                    if 1e-4 < _r < _req_r:
                        _fade = 1.0 - max(0.0, min(1.0, (_bw.z - (_z_shoe_max - 0.02)) / 0.035))
                        _new_r = _r + (_req_r - _r) * _fade
                        _scale = _new_r / _r
                        _bv.co = _binv @ Vector((_cx + _dx * _scale, _cy + _dy * _scale, _bw.z))
                        _changed_b = True
                if _changed_b:
                    _bot_obj.data.update()
        except Exception:
            pass

    anthropometry_report = anatomy_morphs.measure_avatar_anthropometry(human, rig)
    anthropometry_report["mesh_fit"] = measurement_fit_report(
        measurements,
        anthropometry_report,
        cfg.get("pose_quality"),
    )
    print(f"DETECTED_OUTFIT: {json.dumps(detected_outfit)}", flush=True)
    mesh_face_landmarks = skin_pbr.capture_mesh_face_landmarks(human)
    drop_helpers(human)
    cavity_ao = skin_pbr.bake_cpu_cavity_ao(human, uv_size=1024)

    margins = assembled.get("open_boundary_margins_mm") or {}
    hide_targets = [(gobj, float(margins.get(gobj.name, 12.0))) for gobj in garment_objs if gobj is not None]
    if shoes is not None and shoe_key != "sandals_flats":
        hide_targets.append((shoes, 12.0))
    _delete_covered_body_faces(
        human,
        garment_objs=hide_targets,
        boundary_margin_mm=12.0,
        open_boundary_pts_map=open_boundary_pts_map,
        single_sided_bvh_map=single_sided_bvh_map,
        enclosed_footwear=(shoe_key in ("boots_ankle", "sneakers_low", "loafers_dress")),
    )

    subdivide_skin(human)
    dx, _dy, dz = final_place()
    for k, (lx, lz) in list(mesh_face_landmarks.items()):
        mesh_face_landmarks[k] = (lx + dx, lz + dz)
    all_scene_meshes = meshes()
    if all_scene_meshes:
        anthropometry_report["grounded_min_z"] = round(
            float(min(p.z for obj in all_scene_meshes for p in _world_points(obj))), 4
        )
    print(f"ANTHROPOMETRY_REPORT: {json.dumps(anthropometry_report)}", flush=True)

    if detected_outfit.get("headwear_eyewear") == "sunglasses":
        _attach_sunglasses(human, mesh_face_landmarks)

    skin_hex = str(colors.get("skin") or "#d4ab98")
    skin = make_material("MPFBSkin", skin_hex, 0.56, specular=0.30)
    assign_material(human, skin)
    for poly in human.data.polygons:
        poly.use_smooth = True
    skin_rgb = hex_to_rgb(skin_hex)
    hair_rgb = hex_to_rgb(hair_hex)
    brow_contrast = 0.0
    face_projection_coverage = 0.0
    face_path = _portrait_for_projection(cfg, "enable_face_photo_projection")
    try:
        skin_meta = skin_pbr.paint_face_2k(
            human,
            skin,
            assets_dir=assets_dir,
            gender=gender,
            skin_rgb=skin_rgb,
            face_path=face_path,
            face_parse_mask_path=cfg.get("face_parse_mask_path"),
            hair_mask_path=cfg.get("face_hair_mask_path"),
            face_landmarks=cfg.get("face_landmarks"),
            mesh_landmarks=mesh_face_landmarks,
            age=cfg.get("age"),
            facial_hair=cfg.get("facial_hair"),
            hair_rgb=hair_rgb,
            brow_metrics=cfg.get("brow_metrics"),
            fitzpatrick_type=cfg.get("fitzpatrick_type"),
            cavity_ao=cavity_ao,
        )
        if isinstance(skin_meta, dict):
            brow_contrast = float(skin_meta.get("brow_contrast", 0.0))
            face_projection_coverage = float(skin_meta.get("projection_coverage", 0.0))
    except Exception:
        traceback.print_exc(file=sys.stderr)
        skin_tex_path = _pick_skin_texture(assets_dir, gender, skin_rgb)
        try:
            paint_face(
                human,
                skin,
                None,
                skin_rgb,
                skin_tex_path=skin_tex_path,
            )
        except Exception:
            traceback.print_exc(file=sys.stderr)
    print(
        f"FACE_IDENTITY projection_coverage={face_projection_coverage:.3f}",
        flush=True,
    )
    # Photo brows stay, and a soft card covers any atlas whose brow/forehead contrast is still weak.
    if bpy.data.objects.get("MPFBEyebrows") is None and (brows_occluded or brow_contrast < 0.28):
        _attach_soft_brow_card(human, assets_dir, hair_hex, selected.get("eyebrow_id"), rig=None)
    _brows_final = bpy.data.objects.get("MPFBEyebrows")
    if _brows_final is not None:
        _seat_brows_clear(_brows_final, human, clearance=0.0013)
    if not face_assets_ok:
        body = Body(human)
        add_eyes(body, eye_hex)
    if hair is not None:
        _tighten_long_hair_cards(human, hair)
        if hair_key == "afro":
            _h_zs = [(human.matrix_world @ v.co).z for v in human.data.vertices]
            if _h_zs:
                _hz0, _hz1 = min(_h_zs), max(_h_zs)
                _hh = max(1e-4, _hz1 - _hz0)
                _h_pts = [human.matrix_world @ v.co for v in human.data.vertices if (human.matrix_world @ v.co).z > _hz0 + 0.88 * _hh]
                if _h_pts:
                    _acx = sum(p.x for p in _h_pts) / len(_h_pts)
                    _acy = sum(p.y for p in _h_pts) / len(_h_pts)
                    _acz = sum(p.z for p in _h_pts) / len(_h_pts)
                    _hmw = hair.matrix_world
                    _hinv = _hmw.inverted()
                    for _v in hair.data.vertices:
                        _p = _hmw @ _v.co
                        if _p.z > _hz0 + 0.88 * _hh:
                            _p.x = _acx + (_p.x - _acx) * 1.16
                            _p.y = _acy + (_p.y - _acy) * 1.16
                            _p.z = _acz + (_p.z - _acz) * 1.16
                            _v.co = _hinv @ _p
                    hair.data.update()
        _add_hair_scalp_core(human, hair, hair_hex)
        assign_material(hair, _make_textured_hair_material(hair_path, hair_hex))
    if shoes is not None:
        shoe_hex_eff = str(colors.get("footwear") or "#adb0b1")
        if shoe_key == "boots_ankle" and clothing_mode == "tryon_catalog":
            # Avoid rendering leather ankle boots in white/light-gray sneaker color when switching in catalog try-on
            r_s, g_s, b_s = hex_to_rgb(shoe_hex_eff)
            if 0.299 * r_s + 0.587 * g_s + 0.114 * b_s > 0.52:
                shoe_hex_eff = "#2b211c"
        assign_material(
            shoes,
            _make_textured_footwear_material(
                shoe_path, shoe_hex_eff, shoe_key=shoe_key, assets_dir=assets_dir, shoes_obj=shoes
            ),
        )

    add_studio_lights(human)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        import addon_utils

        addon_utils.enable("io_scene_gltf2", default_set=False, persistent=False)
    except Exception:
        pass
    try:
        bpy.ops.export_scene.gltf(
            filepath=output_path,
            export_format="GLB",
            export_lights=True,
            export_apply=True,
            export_normals=True,
            export_tangents=True,
            export_image_format="AUTO",
        )
    except TypeError:
        bpy.ops.export_scene.gltf(
            filepath=output_path,
            export_format="GLB",
            export_lights=True,
            export_apply=True,
        )
    _strip_optional_extensions_required(output_path)
    print(f"WORKER_OK:{output_path}", flush=True)


def _strip_optional_extensions_required(glb_path: str) -> None:
    import struct

    data = Path(glb_path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        return
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    modified = False

    req = gltf.get("extensionsRequired")
    if isinstance(req, list):
        filtered = [ext for ext in req if ext != "KHR_lights_punctual"]
        if len(filtered) != len(req):
            modified = True
            if filtered:
                gltf["extensionsRequired"] = filtered
            else:
                gltf.pop("extensionsRequired", None)

    lights = gltf.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights")
    if isinstance(lights, list):
        for light in lights:
            if not isinstance(light, dict):
                continue
            ltype = str(light.get("type") or "").lower()
            cap = 1.2 if ltype == "directional" else 15.0
            raw_intensity = light.get("intensity")
            if isinstance(raw_intensity, (int, float)) and raw_intensity > cap:
                # Blender's glTF exporter scales Watt/Wm^-2 by 683 lm/W; recover calibrated ratio then clamp
                scaled = round(float(raw_intensity) / 683.0, 4)
                light["intensity"] = min(cap, scaled if scaled > 0 else cap)
                modified = True

    if not modified:
        return
    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (-len(new_json)) % 4
    if pad:
        new_json += b" " * pad
    rest = data[20 + json_len :]
    total_len = 12 + 8 + len(new_json) + len(rest)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    jhdr = struct.pack("<II", len(new_json), 0x4E4F534A)
    Path(glb_path).write_bytes(header + jhdr + new_json + rest)


def build_photo_avatar_3d(*_args, **_kwargs) -> None:
    """Retired 2.5D photo sheet. Live jobs call build_mpfb2_avatar_360."""
    raise RuntimeError("build_photo_avatar_3d is retired")


def main() -> None:
    cfg = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if cfg.get("realistic_base_path"):
        build_highpoly_avatar_360(cfg)
    else:
        build_mpfb2_avatar_360(cfg)


if __name__ == "__main__":
    main()
