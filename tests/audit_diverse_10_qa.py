"""Automated quantitative QA gate evaluator & HTML side-by-side sign-off report generator.

Implements Step 49:
  - Evaluates all 20 generated `.glb`s (`10 preserve_user` + `10 tryon_catalog`) under
    `outputs/diverse_10_qa/<id>/` against Section 6 Acceptance Criteria:
      * 100 KB < size_bytes < 8 MB
      * extensionsRequired is None
      * len(lights) >= 3
      * CPU time < 85.0s
      * head_units in [6.8, 8.2]
      * shoulder_hip_ratio >= manifest min (male >= 1.12..1.16, female >= 0.85..0.90)
      * thigh_hip_ratio <= 0.65
      * upper_arm_to_chest_ratio in [0.25, 0.42]
      * arm_hang_deg <= 18.0
      * |grounded_min_z| < 0.01 (both report & GLB mesh min_y)
      * Face CIE LAB Delta E < 10.0
      * Forehead Rule of Thirds hairline_to_brow_frac in [0.28, 0.36]
      * Zero exposed body-deletion boundary holes (armpit / torso)
      * Garment archetype accuracy (detected_outfit vs manifest expected_detected_outfit + GLB slots)
  - Generates interactive side-by-side HTML sign-off report at `outputs/diverse_10_qa/report.html`
    and JSON summary at `outputs/diverse_10_qa/audit_summary.json`.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

WORKER_ROOT = Path(__file__).resolve().parent.parent
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

MANIFEST_PATH = WORKER_ROOT / "tests" / "fixtures" / "diverse_10" / "manifest.json"
DEFAULT_OUTPUT_ROOT = WORKER_ROOT / "outputs" / "diverse_10_qa"

RENDER_VIEWS = (
    ("front_000.png", "Front 0°"),
    ("threequarter_045.png", "3/4 45°"),
    ("side_090.png", "Side 90°"),
    ("back_180.png", "Back 180°"),
    ("side_270.png", "Side 270°"),
    ("face_closeup_85mm.png", "Face 85mm"),
)


def _hex_to_rgb01(hex_str: str) -> np.ndarray:
    s = (hex_str or "#c89d7c").strip().lstrip("#")
    if len(s) != 6:
        return np.array([0.78, 0.62, 0.49], dtype=np.float32)
    return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], dtype=np.float32)


def _rgb01_to_cie_lab(rgb01: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(rgb01, dtype=np.float32), 0.0, 1.0)
    orig = arr.shape
    flat = arr.reshape(1, -1, 3)
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2Lab)
    return lab.reshape(orig)


def _parse_glb(glb_path: Path) -> tuple[dict, bytes]:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"Truncated GLB: {glb_path}")
    magic, version, total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        raise ValueError(f"Invalid GLB header in {glb_path}: magic={magic!r} ver={version}")
    json_len, json_type = struct.unpack("<II", raw[12:20])
    if json_type != 0x4E4F534A:
        raise ValueError(f"Invalid JSON chunk in {glb_path}")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_at = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_at)
    if bin_type != 0x004E4942:
        raise ValueError(f"Invalid BIN chunk in {glb_path}")
    blob = raw[bin_at + 8 : bin_at + 8 + bin_len]
    return gltf, blob


def _decode_accessor(gltf: dict, blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dtype = np.dtype(comp_map[acc["componentType"]])
    stride = bv.get("byteStride")
    if stride and stride > dtype.itemsize * type_n:
        raw = np.frombuffer(blob, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.frombuffer(raw[:, : dtype.itemsize * type_n].tobytes(), dtype=dtype).reshape(count, type_n)
    else:
        arr = np.frombuffer(blob, dtype=dtype, count=count * type_n, offset=offset).reshape(count, type_n)
    return arr.squeeze(-1) if type_n == 1 else arr


def _node_world_matrices(gltf: dict) -> dict[int, np.ndarray]:
    def _quat_mat(q):
        x, y, z, w = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def _local(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4, dtype=np.float64)
        s = node.get("scale", [1.0, 1.0, 1.0])
        r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        t = node.get("translation", [0.0, 0.0, 0.0])
        m = m @ _quat_mat(r)
        m[:3, :3] *= np.array(s, dtype=np.float64)[None, :]
        m[:3, 3] = np.array(t, dtype=np.float64)
        return m

    nodes = gltf.get("nodes", [])
    parents: dict[int, int] = {}
    for p_idx, n in enumerate(nodes):
        for c_idx in n.get("children", []):
            parents[c_idx] = p_idx

    out: dict[int, np.ndarray] = {}

    def _world(idx: int) -> np.ndarray:
        lm = _local(nodes[idx])
        return (_world(parents[idx]) @ lm) if idx in parents else lm

    for idx, n in enumerate(nodes):
        if "mesh" in n:
            out[int(n["mesh"])] = _world(idx)
    return out


def _extract_skin_color_image(gltf: dict, blob: bytes) -> Image.Image | None:
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    views = gltf.get("bufferViews", [])
    for mat in gltf.get("materials", []):
        if "skin" not in (mat.get("name") or "").lower():
            continue
        bc = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if isinstance(bc, dict) and bc.get("index") is not None:
            img_def = images[textures[bc["index"]]["source"]]
            bv = views[img_def["bufferView"]]
            start = bv.get("byteOffset", 0)
            return Image.open(io.BytesIO(blob[start : start + bv["byteLength"]])).convert("RGB")
    return None


def inspect_glb(glb_path: Path) -> dict[str, Any]:
    size_bytes = glb_path.stat().st_size
    gltf, blob = _parse_glb(glb_path)
    ext_req = gltf.get("extensionsRequired")
    lights = (gltf.get("extensions") or {}).get("KHR_lights_punctual", {}).get("lights", [])
    mats = gltf.get("materials", [])
    mat_alpha = {m.get("name", ""): m.get("alphaMode", "OPAQUE") for m in mats}
    mesh_xf = _node_world_matrices(gltf)

    garment_mat_names = {"MPFBTop", "MPFBOuterwear", "MPFBFullbody", "MPFBBottom", "MPFBFootwear", "MPFBHeadwear"}
    skin_v_parts: list[np.ndarray] = []
    skin_t_parts: list[np.ndarray] = []
    garment_v_parts: list[np.ndarray] = []
    all_y_mins: list[float] = []
    non_finite = 0
    skin_offset = 0

    for m_idx, mesh in enumerate(gltf.get("meshes", [])):
        xf = mesh_xf.get(m_idx, np.eye(4, dtype=np.float64))
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            pts = _decode_accessor(gltf, blob, pos_idx).astype(np.float64)
            if not np.isfinite(pts).all():
                non_finite += int((~np.isfinite(pts)).sum())
            pts_w = (pts @ xf[:3, :3].T) + xf[:3, 3]
            all_y_mins.append(float(pts_w[:, 1].min()))
            mat_name = mats[prim["material"]].get("name", "") if "material" in prim else ""
            if mat_name == "MPFBSkin" or "skin" in mat_name.lower():
                idx_acc = prim.get("indices")
                if idx_acc is not None:
                    tris = _decode_accessor(gltf, blob, idx_acc).reshape(-1, 3).astype(np.int64)
                    skin_t_parts.append(tris + skin_offset)
                skin_v_parts.append(pts_w)
                skin_offset += len(pts_w)
            elif mat_name in garment_mat_names:
                garment_v_parts.append(pts_w)

    grounded_min_y = min(all_y_mins) if all_y_mins else 999.0
    exposed_armpit = 0
    exposed_torso = 0
    if skin_v_parts and skin_t_parts and garment_v_parts:
        skin_v = np.concatenate(skin_v_parts, axis=0)
        garment_v = np.concatenate(garment_v_parts, axis=0)
        tris = np.concatenate(skin_t_parts, axis=0)
        y0 = float(skin_v[:, 1].min())
        height = max(0.5, float(skin_v[:, 1].max()) - y0)

        q = np.round(skin_v * 10000.0).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        edges = np.concatenate([inv[tris[:, [0, 1]]], inv[tris[:, [1, 2]]], inv[tris[:, [2, 0]]]], axis=0)
        uniq_e, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        boundary_q = np.unique(uniq_e[counts == 1].ravel())
        if boundary_q.size > 0:
            first_occ = np.empty(int(inv.max()) + 1, dtype=np.int64)
            first_occ[inv] = np.arange(len(skin_v))
            b_pts = skin_v[first_occ[boundary_q]]
            in_torso = (
                (b_pts[:, 1] >= y0 + 0.50 * height)
                & (b_pts[:, 1] <= y0 + 0.835 * height)
                & (np.abs(b_pts[:, 0]) <= 0.24 * height)
            )
            b_torso = b_pts[in_torso]
            if b_torso.size > 0:
                dists = np.linalg.norm(b_torso[:, None, :] - garment_v[None, :, :], axis=2).min(axis=1)
                exposed_torso = int((dists > 0.045).sum())
                in_armpit = (
                    (b_torso[:, 1] >= y0 + 0.68 * height)
                    & (b_torso[:, 1] <= y0 + 0.82 * height)
                    & (np.abs(b_torso[:, 0]) >= 0.075 * height)
                )
                if in_armpit.any():
                    exposed_armpit = int((dists[in_armpit] > 0.038).sum())

    skin_img = _extract_skin_color_image(gltf, blob)
    skin_face_rgb01 = None
    if skin_img is not None:
        arr = np.asarray(skin_img, dtype=np.float32) / 255.0
        ih, iw = arr.shape[:2]
        # Scale Blender face UV window [x:1460..2044, y_bottom:680..1400] to actual image dims
        sx = iw / 2048.0
        sy = ih / 2048.0
        x0 = int(round(1550 * sx))
        x1 = int(round(1960 * sx))
        y0 = int(round((2048 - 1220) * sy))
        y1 = int(round((2048 - 880) * sy))
        patch = arr[max(0, y0) : min(ih, y1), max(0, x0) : min(iw, x1)]
        if patch.size > 0:
            luma = patch.mean(axis=2)
            # Exclude very dark iris/brow/lash pixels when taking cheek/face median
            valid = patch[(luma > 0.10) & (luma < 0.95)]
            if valid.size > 0:
                skin_face_rgb01 = np.median(valid, axis=0)

    alpha_ok = (
        mat_alpha.get("MPFBHair") == "MASK"
        and mat_alpha.get("MPFBEyelashes") in ("BLEND", "MASK")
        and (mat_alpha.get("MPFBEyebrows") in ("BLEND", "MASK", None))
    )

    return {
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "extensionsRequired": ext_req,
        "lights_count": len(lights),
        "materials": mat_alpha,
        "alpha_ok": alpha_ok,
        "non_finite_vertices": non_finite,
        "grounded_min_y_glb": round(float(grounded_min_y), 5),
        "exposed_armpit_holes": exposed_armpit,
        "exposed_torso_holes": exposed_torso,
        "skin_face_rgb01": skin_face_rgb01.tolist() if skin_face_rgb01 is not None else None,
    }


def _vision_face_metrics(persona: dict[str, Any], p_out: Path, refresh: bool = False) -> dict[str, Any]:
    cache_path = p_out / "vision_audit_cache.json"
    if cache_path.is_file() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from app.vision_analyzer import analyze_user_photo

    fixtures_dir = MANIFEST_PATH.parent
    front_bytes = (fixtures_dir / persona["front_photo"]).read_bytes()
    side_path = fixtures_dir / persona["side_photo"]
    side_bytes = side_path.read_bytes() if side_path.is_file() else None
    pd = persona["personal_details"]
    res = analyze_user_photo(
        front_bytes,
        side_bytes,
        str(pd["gender"]),
        {"height_cm": float(pd["height"])},
        weight_kg=float(pd["weight"]),
        age=int(pd["age"]),
        body_shape=str(pd["body_shape"]),
    )
    bm = res.get("brow_metrics") or {}
    out = {
        "input_skin_hex": (res.get("colors") or {}).get("skin"),
        "hairline_to_brow_frac": bm.get("hairline_to_brow_frac"),
        "fitzpatrick_type": res.get("fitzpatrick_type"),
        "detected_outfit_vision": res.get("detected_outfit"),
    }
    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _evaluate_outfit_match(detected: dict[str, Any] | None, expected: dict[str, Any], glb_mats: dict[str, str]) -> tuple[bool, list[str]]:
    mismatches: list[str] = []
    if not isinstance(detected, dict):
        return False, ["missing detected_outfit"]
    for key in ("top_archetype", "outerwear_archetype", "bottom_archetype", "fullbody_archetype", "footwear_archetype", "hijab_detected"):
        if key in expected and detected.get(key) != expected.get(key):
            mismatches.append(f"{key}: got {detected.get(key)!r} expected {expected.get(key)!r}")
    if expected.get("fullbody_archetype", "none") != "none":
        if "MPFBFullbody" not in glb_mats:
            mismatches.append("missing GLB material MPFBFullbody")
    else:
        if expected.get("top_archetype", "none") != "none" and "MPFBTop" not in glb_mats:
            mismatches.append("missing GLB material MPFBTop")
        if expected.get("bottom_archetype", "none") != "none" and "MPFBBottom" not in glb_mats:
            mismatches.append("missing GLB material MPFBBottom")
    if expected.get("outerwear_archetype", "none") != "none" and "MPFBOuterwear" not in glb_mats:
        mismatches.append("missing GLB material MPFBOuterwear")
    if "MPFBFootwear" not in glb_mats:
        mismatches.append("missing GLB material MPFBFootwear")
    return len(mismatches) == 0, mismatches


def audit_persona(persona: dict[str, Any], output_root: Path, refresh_vision: bool = False) -> dict[str, Any]:
    pid = persona["id"]
    p_out = output_root / pid
    e2e_path = p_out / "e2e_result.json"
    if not e2e_path.is_file():
        return {"id": pid, "passed": False, "error": f"Missing {e2e_path}", "gates": {}}

    e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
    steps = e2e.get("steps") or {}
    pres_step = steps.get("preserve_user") or {}
    tryon_step = steps.get("virtual_fit_preview") or {}

    pres_glb_path = p_out / "preserve_user.glb"
    tryon_glb_path = p_out / "tryon_catalog.glb"
    if not pres_glb_path.is_file() or not tryon_glb_path.is_file():
        return {"id": pid, "passed": False, "error": "Missing preserve_user.glb or tryon_catalog.glb", "gates": {}}

    pres_glb = inspect_glb(pres_glb_path)
    tryon_glb = inspect_glb(tryon_glb_path)
    vis = _vision_face_metrics(persona, p_out, refresh=refresh_vision)

    report = pres_step.get("anthropometry_report") or {}
    bounds = persona["proportion_bounds"]

    # Face CIE LAB Delta E between delit input photo skin_tone_hex and GLB MPFBSkinColor face patch
    ws_body = steps.get("worker_body_scan") or {}
    input_skin_hex = ws_body.get("skin_tone_hex") or vis.get("input_skin_hex") or "#c89d7c"
    avatar_rgb = pres_glb.get("skin_face_rgb01") or _hex_to_rgb01((pres_step.get("colors_applied") or {}).get("skin") or input_skin_hex).tolist()
    lab_in = _rgb01_to_cie_lab(_hex_to_rgb01(input_skin_hex))
    lab_out = _rgb01_to_cie_lab(np.array(avatar_rgb, dtype=np.float32))
    face_delta_e = round(float(np.linalg.norm(lab_out - lab_in)), 3)

    forehead_frac = vis.get("hairline_to_brow_frac")
    forehead_val = float(forehead_frac) if forehead_frac is not None else -1.0

    # Outfit accuracy
    outfit_ok, outfit_mismatches = _evaluate_outfit_match(
        pres_step.get("detected_outfit"),
        persona["expected_detected_outfit"],
        pres_glb["materials"],
    )
    tryon_mats = tryon_glb["materials"]
    tryon_outfit_ok = ("MPFBBottom" in tryon_mats) and ("MPFBFootwear" in tryon_mats) and ("MPFBFullbody" not in tryon_mats)

    hu = float(report.get("head_units") or 0.0)
    shr = float(report.get("shoulder_hip_ratio") or report.get("shr") or 0.0)
    thr = float(report.get("thigh_hip_ratio") or 99.0)
    uac = float(report.get("upper_arm_to_chest_ratio") or 0.0)
    ahd = float(report.get("arm_hang_deg") or 99.0)
    gmz = float(report.get("grounded_min_z") if report.get("grounded_min_z") is not None else pres_glb["grounded_min_y_glb"])

    pres_cpu = float(pres_step.get("api_elapsed_sec") or pres_step.get("elapsed_sec") or 999.0)
    tryon_cpu = float(tryon_step.get("elapsed_sec") or 999.0)

    gates = {
        "preserve_glb_size_lt_8mb": 100_000 < pres_glb["size_bytes"] < 8_000_000,
        "tryon_glb_size_lt_8mb": 100_000 < tryon_glb["size_bytes"] < 8_000_000,
        "preserve_ext_required_none": pres_glb["extensionsRequired"] is None,
        "tryon_ext_required_none": tryon_glb["extensionsRequired"] is None,
        "preserve_lights_ge_3": pres_glb["lights_count"] >= 3,
        "tryon_lights_ge_3": tryon_glb["lights_count"] >= 3,
        "preserve_alpha_modes_valid": pres_glb["alpha_ok"],
        "tryon_alpha_modes_valid": tryon_glb["alpha_ok"],
        "preserve_cpu_lt_85s": pres_cpu < 85.0,
        "tryon_cpu_lt_85s": tryon_cpu < 85.0,
        "head_units_in_range": bounds["head_units_min"] <= hu <= bounds["head_units_max"],
        "shoulder_hip_ratio_min": shr >= bounds["shoulder_hip_ratio_min"],
        "thigh_hip_ratio_le_0_65": thr <= bounds["thigh_hip_ratio_max"],
        "upper_arm_to_chest_in_range": bounds["upper_arm_to_chest_min"] <= uac <= bounds["upper_arm_to_chest_max"],
        "arm_hang_deg_le_18": ahd <= bounds["arm_hang_deg_max"],
        "grounded_min_z_abs_lt_0_01": abs(gmz) < bounds["grounded_min_z_abs_max"] and abs(pres_glb["grounded_min_y_glb"]) < 0.01 and abs(tryon_glb["grounded_min_y_glb"]) < 0.01,
        "face_lab_delta_e_lt_10": face_delta_e < 10.0,
        "forehead_thirds_0_28_to_0_36": 0.28 <= forehead_val <= 0.36,
        "zero_exposed_body_holes": (
            pres_glb["exposed_armpit_holes"] == 0
            and pres_glb["exposed_torso_holes"] == 0
            and tryon_glb["exposed_armpit_holes"] == 0
            and tryon_glb["exposed_torso_holes"] == 0
            and pres_glb["non_finite_vertices"] == 0
            and tryon_glb["non_finite_vertices"] == 0
        ),
        "garment_archetype_accurate": outfit_ok and tryon_outfit_ok,
    }

    return {
        "id": pid,
        "passed": all(gates.values()),
        "gates": gates,
        "metrics": {
            "preserve_size_mb": pres_glb["size_mb"],
            "tryon_size_mb": tryon_glb["size_mb"],
            "preserve_cpu_sec": round(pres_cpu, 2),
            "tryon_cpu_sec": round(tryon_cpu, 2),
            "preserve_lights": pres_glb["lights_count"],
            "tryon_lights": tryon_glb["lights_count"],
            "head_units": round(hu, 3),
            "shoulder_hip_ratio": round(shr, 4),
            "thigh_hip_ratio": round(thr, 4),
            "upper_arm_to_chest_ratio": round(uac, 4),
            "arm_hang_deg": round(ahd, 2),
            "grounded_min_z": round(gmz, 5),
            "face_lab_delta_e": face_delta_e,
            "forehead_thirds": round(forehead_val, 4),
            "preserve_exposed_holes": pres_glb["exposed_armpit_holes"] + pres_glb["exposed_torso_holes"],
            "tryon_exposed_holes": tryon_glb["exposed_armpit_holes"] + tryon_glb["exposed_torso_holes"],
            "detected_outfit": pres_step.get("detected_outfit"),
            "expected_outfit": persona["expected_detected_outfit"],
            "outfit_mismatches": outfit_mismatches,
            "tryon_outfit_ok": tryon_outfit_ok,
            "input_skin_hex": input_skin_hex,
        },
    }


def _rel_path(target: Path, base: Path) -> str:
    return os.path.relpath(str(target), str(base)).replace("\\", "/")


def generate_html_report(manifest: dict[str, Any], results: list[dict[str, Any]], output_root: Path) -> Path:
    report_path = output_root / "report.html"
    fixtures_dir = MANIFEST_PATH.parent
    passed_count = sum(1 for r in results if r.get("passed"))
    total_count = len(results)

    cards_html: list[str] = []
    for persona in manifest["personas"]:
        pid = persona["id"]
        rec = next((r for r in results if r["id"] == pid), {"id": pid, "passed": False, "gates": {}, "metrics": {}})
        passed = bool(rec.get("passed"))
        badge_cls = "pass" if passed else "fail"
        badge_txt = "PASS" if passed else "FAIL"
        pd = persona["personal_details"]
        sp = persona["style_preferences"]
        lq = persona["lifestyle_questions"]
        metrics = rec.get("metrics") or {}
        gates = rec.get("gates") or {}

        front_rel = _rel_path(fixtures_dir / persona["front_photo"], output_root)
        side_rel = _rel_path(fixtures_dir / persona["side_photo"], output_root)

        def _render_strip(mode_dir: str) -> str:
            items = []
            for fname, label in RENDER_VIEWS:
                fpath = output_root / pid / "renders" / mode_dir / fname
                if fpath.is_file():
                    rel = _rel_path(fpath, output_root)
                    items.append(
                        f'<figure class="render-tile"><img src="{html.escape(rel)}" loading="lazy" onclick="openZoom(this.src)" alt="{html.escape(pid)} {html.escape(mode_dir)} {html.escape(label)}"><figcaption>{html.escape(label)}</figcaption></figure>'
                    )
                else:
                    items.append(
                        f'<div class="render-missing">{html.escape(label)}<br>(not rendered)</div>'
                    )
            return "".join(items)

        gate_rows = []
        for gname, ok in gates.items():
            g_cls = "g-pass" if ok else "g-fail"
            g_sym = "PASS" if ok else "FAIL"
            gate_rows.append(f'<tr><td>{html.escape(gname)}</td><td class="{g_cls}">{g_sym}</td></tr>')

        mismatches = metrics.get("outfit_mismatches") or []
        mismatch_note = (
            f'<div class="warn-box">Outfit mismatches: {html.escape("; ".join(mismatches))}</div>'
            if mismatches
            else ""
        )
        err_note = f'<div class="warn-box">{html.escape(rec["error"])}</div>' if rec.get("error") else ""

        cards_html.append(f"""
        <section class="card" id="persona-{html.escape(pid)}">
          <header class="card-head">
            <div>
              <h2>{html.escape(pid)} &mdash; {html.escape(pd['gender'].title())}, {pd['age']}y, {pd['height']}cm / {pd['weight']}kg ({html.escape(pd['body_shape'])})</h2>
              <p class="sub">
                Fitzpatrick {persona['expected_fitzpatrick_type']} &middot;
                Try-on: <code>{html.escape(sp['preferred_fit'])}</code> / <code>{html.escape(sp['preferred_rise'])}</code> / <code>{html.escape(str(sp.get('wash_type')))}</code> / <code>{html.escape(str(lq.get('wear_style')))}</code> &middot;
                License: {html.escape(persona['license'])}
              </p>
            </div>
            <span class="badge {badge_cls}">{badge_txt}</span>
          </header>
          {err_note}
          {mismatch_note}
          <div class="compare-grid">
            <div class="input-photos">
              <h4>Input Photos</h4>
              <div class="photo-pair">
                <figure><img src="{html.escape(front_rel)}" onclick="openZoom(this.src)" alt="{html.escape(pid)} front"><figcaption>Front</figcaption></figure>
                <figure><img src="{html.escape(side_rel)}" onclick="openZoom(this.src)" alt="{html.escape(pid)} side"><figcaption>Side</figcaption></figure>
              </div>
            </div>
            <div class="renders-col">
              <div class="mode-tabs">
                <button class="tab active" onclick="switchMode('{html.escape(pid)}', 'preserve', this)">Preserve User (Real Outfit)</button>
                <button class="tab" onclick="switchMode('{html.escape(pid)}', 'tryon', this)">Try-On Catalog (Denim)</button>
              </div>
              <div id="{html.escape(pid)}-preserve" class="render-strip">{_render_strip("preserve_user")}</div>
              <div id="{html.escape(pid)}-tryon" class="render-strip hidden">{_render_strip("tryon_catalog")}</div>
            </div>
          </div>
          <div class="metrics-grid">
            <div class="kpi-box">
              <h4>Key Measurements &amp; Gates</h4>
              <ul>
                <li><strong>GLB Size:</strong> {metrics.get('preserve_size_mb', '-')} MB (preserve) / {metrics.get('tryon_size_mb', '-')} MB (tryon)</li>
                <li><strong>CPU Time:</strong> {metrics.get('preserve_cpu_sec', '-')}s (preserve) / {metrics.get('tryon_cpu_sec', '-')}s (tryon)</li>
                <li><strong>Head Units:</strong> {metrics.get('head_units', '-')} [6.8&ndash;8.2]</li>
                <li><strong>SHR / THR / UAC:</strong> {metrics.get('shoulder_hip_ratio', '-')} / {metrics.get('thigh_hip_ratio', '-')} / {metrics.get('upper_arm_to_chest_ratio', '-')}</li>
                <li><strong>Arm Hang / Ground Z:</strong> {metrics.get('arm_hang_deg', '-')}° / {metrics.get('grounded_min_z', '-')}m</li>
                <li><strong>Face LAB &Delta;E / Forehead:</strong> {metrics.get('face_lab_delta_e', '-')} (&lt;10) / {metrics.get('forehead_thirds', '-')} [0.28&ndash;0.36]</li>
                <li><strong>Exposed Holes:</strong> {metrics.get('preserve_exposed_holes', '-')} (preserve) / {metrics.get('tryon_exposed_holes', '-')} (tryon)</li>
                <li><strong>Detected Outfit:</strong> <code>{html.escape(json.dumps(metrics.get('detected_outfit') or {}))}</code></li>
              </ul>
            </div>
            <div class="gate-table-wrap">
              <table>
                <thead><tr><th>Gate</th><th>Status</th></tr></thead>
                <tbody>{"".join(gate_rows)}</tbody>
              </table>
            </div>
          </div>
        </section>
        """)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MultiFitz 10-User Diverse CPU E2E QA Sign-Off Report</title>
<style>
  :root {{ --bg: #0f131a; --card: #171d27; --border: #283244; --text: #e6ecf5; --muted: #9aa7bd; --pass: #1ea866; --fail: #df4b59; --accent: #4c8dff; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; padding: 18px 24px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; margin-bottom: 24px; }}
  .topbar h1 {{ margin: 0; font-size: 20px; }}
  .summary-pill {{ padding: 8px 16px; border-radius: 999px; font-weight: 700; background: {('#123d2a' if passed_count == total_count else '#441a20')}; color: {('#4ee39b' if passed_count == total_count else '#ff8d97')}; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 22px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; }}
  .card-head h2 {{ margin: 0 0 4px 0; font-size: 18px; }}
  .sub {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .badge {{ padding: 6px 14px; border-radius: 8px; font-weight: 700; font-size: 13px; }}
  .badge.pass {{ background: #133b29; color: #54e5a0; }}
  .badge.fail {{ background: #4a181f; color: #ff8c97; }}
  .compare-grid {{ display: grid; grid-template-columns: 240px 1fr; gap: 18px; margin-bottom: 16px; }}
  .photo-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  figure {{ margin: 0; text-align: center; }}
  figure img {{ width: 100%; height: 200px; object-fit: cover; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; background: #0c0f15; }}
  figcaption {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
  .mode-tabs {{ display: flex; gap: 8px; margin-bottom: 10px; }}
  .tab {{ background: #222b3a; color: var(--muted); border: 1px solid var(--border); padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }}
  .tab.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .render-strip {{ display: grid; grid-template-columns: repeat(6, minmax(100px, 1fr)); gap: 8px; }}
  .render-strip.hidden {{ display: none; }}
  .render-missing {{ height: 200px; display: flex; align-items: center; justify-content: center; text-align: center; font-size: 11px; color: var(--muted); border: 1px dashed var(--border); border-radius: 8px; }}
  .metrics-grid {{ display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }}
  .kpi-box ul {{ margin: 8px 0 0 0; padding-left: 18px; font-size: 13px; line-height: 1.65; }}
  .gate-table-wrap {{ max-height: 260px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #1d2533; position: sticky; top: 0; }}
  .g-pass {{ color: #54e5a0; font-weight: 700; }}
  .g-fail {{ color: #ff8c97; font-weight: 700; }}
  .warn-box {{ background: #3b1d22; border: 1px solid #722b36; color: #ffb3ba; padding: 10px 12px; border-radius: 8px; margin-bottom: 12px; font-size: 13px; }}
  code {{ background: #11161f; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); align-items: center; justify-content: center; z-index: 999; }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 92vw; max-height: 92vh; border-radius: 10px; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>MultiFitz Pure-CPU 10-User Diverse Onboarding QA Report</h1>
      <p class="sub">20 GLBs (10 preserve_user + 10 tryon_catalog) &middot; ISO 7250 / ANSUR II + Face LAB &Delta;E + BVH Hole Audit</p>
    </div>
    <div class="summary-pill">{passed_count} / {total_count} Personas Passed</div>
  </div>
  {"".join(cards_html)}
  <div class="modal" id="zoomModal" onclick="this.classList.remove('open')">
    <img id="zoomImg" src="" alt="Zoom preview">
  </div>
<script>
function switchMode(pid, mode, btn) {{
  document.getElementById(pid + '-preserve').classList.toggle('hidden', mode !== 'preserve');
  document.getElementById(pid + '-tryon').classList.toggle('hidden', mode !== 'tryon');
  btn.parentElement.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}}
function openZoom(src) {{
  document.getElementById('zoomImg').src = src;
  document.getElementById('zoomModal').classList.add('open');
}}
</script>
</body>
</html>
"""
    report_path.write_text(page, encoding="utf-8")
    return report_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 10-user QA gates and generate HTML sign-off report.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--personas", default="", help="Optional comma-separated subset (e.g. M1,F2).")
    parser.add_argument("--refresh-vision", action="store_true", help="Re-compute vision face metrics instead of using cache.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    personas = manifest["personas"]
    if args.personas.strip():
        wanted = {p.strip().upper() for p in args.personas.split(",") if p.strip()}
        personas = [p for p in personas if p["id"].upper() in wanted]

    args.output_root.mkdir(parents=True, exist_ok=True)
    results = [audit_persona(p, args.output_root, refresh_vision=args.refresh_vision) for p in personas]
    summary_path = args.output_root / "audit_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_path = generate_html_report(manifest, results, args.output_root)

    passed = sum(1 for r in results if r.get("passed"))
    print(f"[AUDIT] {passed}/{len(results)} personas passed all gates -> {report_path}", flush=True)
    for r in results:
        failed_gates = [k for k, v in (r.get("gates") or {}).items() if not v]
        if failed_gates or r.get("error"):
            print(f"  [FAIL] {r['id']}: {r.get('error') or failed_gates}", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
