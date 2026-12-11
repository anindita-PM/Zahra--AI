"""Lightweight CPU ONNX facial parsing (BiSeNet CelebAMask-HQ) and 3DMM head pose/shape (3DDFA_V2)."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort

from app.config import settings

_ROOT = Path(__file__).resolve().parent.parent
_BISENET_PATH = _ROOT / "models" / "bisenet_face_parsing.onnx"
_TDDFA_PATH = _ROOT / "models" / "3ddfa_mb1_120x120.onnx"
_TDDFA_NORM_PATH = _ROOT / "models" / "param_mean_std_62d_120x120.pkl"

_SESSIONS: Dict[str, Any] = {}
_TDDFA_STATS: Optional[tuple[np.ndarray, np.ndarray]] = None

# CelebAMask-HQ 19-class index map matching yakhyo/face-parsing resnet18.onnx
_CLS_SKIN = 1
_CLS_L_BROW = 2
_CLS_R_BROW = 3
_CLS_L_EYE = 4
_CLS_R_EYE = 5
_CLS_GLASSES = 6
_CLS_NOSE = 10
_CLS_MOUTH = 11
_CLS_U_LIP = 12
_CLS_L_LIP = 13
_CLS_HAIR = 17
_CLS_HAT = 18


def _ort_session(path: Path) -> Any:
    key = str(path)
    if key not in _SESSIONS:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def _tddfa_norm() -> Optional[tuple[np.ndarray, np.ndarray]]:
    global _TDDFA_STATS
    if _TDDFA_STATS is None and _TDDFA_NORM_PATH.is_file():
        with _TDDFA_NORM_PATH.open("rb") as f:
            data = pickle.load(f)
        _TDDFA_STATS = (
            np.asarray(data["mean"], dtype=np.float32),
            np.asarray(data["std"], dtype=np.float32),
        )
    return _TDDFA_STATS


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def _median_lab_hex(img_bgr: np.ndarray, mask: np.ndarray) -> Optional[str]:
    pts = np.where(mask > 0)
    if len(pts[0]) < 32:
        return None
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    pix = lab[pts[0], pts[1]]
    med = np.median(pix, axis=0).astype(np.uint8).reshape(1, 1, 3)
    bgr = cv2.cvtColor(med, cv2.COLOR_LAB2BGR)[0, 0]
    return _bgr_to_hex(bgr)


def parse_face_crop(crop_bgr: np.ndarray, force: bool = False) -> Optional[Dict[str, Any]]:
    """Run BiSeNet CelebAMask-HQ ONNX on a square face crop; return clean skin/lip/brow/glasses masks."""
    if not force and not settings.enable_face_parsing:
        return None
    if crop_bgr is None or crop_bgr.size == 0 or not _BISENET_PATH.is_file():
        return None
    h, w = crop_bgr.shape[:2]
    if min(h, w) < 32:
        return None

    sess = _ort_session(_BISENET_PATH)
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    inp = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    tensor = inp.transpose(2, 0, 1)[None, ...].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
    pred_512 = np.argmax(out[0], axis=0).astype(np.uint8)
    pred = cv2.resize(pred_512, (w, h), interpolation=cv2.INTER_NEAREST)

    skin_raw = ((pred == _CLS_SKIN) | (pred == _CLS_NOSE)).astype(np.uint8) * 255
    brow_mask = ((pred == _CLS_L_BROW) | (pred == _CLS_R_BROW)).astype(np.uint8) * 255
    eye_mask = ((pred == _CLS_L_EYE) | (pred == _CLS_R_EYE)).astype(np.uint8) * 255
    glasses_mask = (pred == _CLS_GLASSES).astype(np.uint8) * 255
    lip_mask = ((pred == _CLS_U_LIP) | (pred == _CLS_L_LIP)).astype(np.uint8) * 255
    hair_mask = ((pred == _CLS_HAIR) | (pred == _CLS_HAT)).astype(np.uint8) * 255

    total_px = float(max(1, h * w))
    glasses_px = int((glasses_mask > 0).sum())
    glasses_frac = float(glasses_px) / total_px
    has_glasses = glasses_frac >= 0.008
    # Opaque sunglasses have consistently dark tinted lenses (low LAB Luma), unlike clear optical frames over eyes
    is_sunglasses = False
    if has_glasses:
        gl_luma = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)[:, :, 0][glasses_mask > 0]
        if gl_luma.size > 0 and float(np.median(gl_luma)) < 78.0 and float(np.percentile(gl_luma, 75)) < 98.0:
            is_sunglasses = True

    yy, xx = np.mgrid[0:h, 0:w]
    inner_oval = (((xx / float(w) - 0.5) / 0.28) ** 2 + ((yy / float(h) - 0.5) / 0.34) ** 2) <= 1.0
    hair_occ_frac = float(((hair_mask > 0) & inner_oval).sum()) / float(max(1, int(inner_oval.sum())))

    # Inpaint thin eyeglasses frames and forehead/cheek hair fringes; do not smear opaque sunglasses cones
    occluder = np.zeros((h, w), dtype=np.uint8)
    k_gl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    glasses_dil = cv2.dilate(glasses_mask, k_gl, iterations=1) if has_glasses else glasses_mask
    if has_glasses and not is_sunglasses:
        occluder = np.maximum(occluder, glasses_dil)
    hair_overlap = ((hair_mask > 0) & inner_oval).astype(np.uint8) * 255
    if int((hair_overlap > 0).sum()) >= 48:
        k_hr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        occluder = np.maximum(occluder, cv2.dilate(hair_overlap, k_hr, iterations=1))

    clean_bgr = crop_bgr
    if int((occluder > 0).sum()) >= 32:
        inpaint_rad = 3 if (has_glasses and not is_sunglasses) else 5
        clean_bgr = cv2.inpaint(crop_bgr, occluder, inpaintRadius=inpaint_rad, flags=cv2.INPAINT_TELEA)

    # Pixel-exact projection validity mask: keep clean skin + nose + lips, exclude open-mouth teeth, hair/hat, cloth, sunglasses
    keep = (
        (pred == _CLS_SKIN)
        | (pred == _CLS_NOSE)
        | (pred == _CLS_U_LIP)
        | (pred == _CLS_L_LIP)
        | (pred == _CLS_L_EYE)
        | (pred == _CLS_R_EYE)
        | (pred == _CLS_L_BROW)
        | (pred == _CLS_R_BROW)
    )
    if (has_glasses and not is_sunglasses) or int((hair_overlap > 0).sum()) >= 48:
        keep = keep | (occluder > 0)
    if is_sunglasses:
        keep = keep & (glasses_dil == 0)
    keep_u8 = keep.astype(np.uint8) * 255
    # Erode 2px at hair/background edge and soften slightly to avoid fringe halos
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep_er = cv2.erode(keep_u8, k_er, iterations=1)
    proj_mask = cv2.GaussianBlur(keep_er, (0, 0), sigmaX=max(2.0, min(w, h) * 0.008))

    # Sample skin strictly from central cheek/forehead skin (excluding shadow jaw & glasses)
    center_box = np.zeros((h, w), dtype=bool)
    center_box[int(h * 0.25) : int(h * 0.72), int(w * 0.26) : int(w * 0.74)] = True
    skin_sample_mask = ((skin_raw > 0) & center_box & (glasses_dil == 0)).astype(np.uint8) * 255
    parsed_skin_hex = _median_lab_hex(clean_bgr, skin_sample_mask)
    if parsed_skin_hex is None:
        parsed_skin_hex = _median_lab_hex(clean_bgr, skin_raw)
    lip_hex = _median_lab_hex(clean_bgr, lip_mask)

    skin_px = max(1, int((skin_raw > 0).sum()))
    brow_area_ratio = float((brow_mask > 0).sum()) / float(skin_px)
    mouth_px = int((pred == _CLS_MOUTH).sum())
    lip_px = int((lip_mask > 0).sum())
    mouth_open_frac = float(mouth_px) / float(max(1, mouth_px + lip_px))
    hat_frac = float((pred == _CLS_HAT).sum()) / total_px

    skin_rows = np.flatnonzero((skin_raw > 0).any(axis=1))
    eye_rows = np.flatnonzero((eye_mask > 0).any(axis=1))
    hairline_to_brow_frac = 0.32
    forehead_hair_frac = 0.0
    brows_occluded = False
    brow_occlusion_reason = "none"
    if skin_rows.size >= 8:
        face_top_y = float(skin_rows.min())
        chin_y = float(skin_rows.max())
        face_span_y = max(8.0, chin_y - face_top_y)
        cx0, cx1 = int(w * 0.34), max(int(w * 0.34) + 1, int(w * 0.66))
        center_skin_rows = np.flatnonzero((skin_raw[:, cx0:cx1] > 0).any(axis=1))
        forehead_top_y = float(center_skin_rows.min()) if center_skin_rows.size >= 4 else face_top_y
        if (brow_mask > 0).sum() >= 12:
            brow_y = float(np.median(np.where(brow_mask > 0)[0]))
        elif eye_rows.size:
            brow_y = float(eye_rows.min()) - 0.045 * face_span_y
        else:
            brow_y = forehead_top_y + 0.32 * face_span_y
        hairline_to_brow_frac = float(np.clip((brow_y - forehead_top_y) / face_span_y, 0.10, 0.48))

        by0 = max(0, int(round(brow_y - 0.06 * face_span_y)))
        by1 = min(h, max(by0 + 1, int(round(brow_y + 0.06 * face_span_y))))
        bx0, bx1 = int(w * 0.20), max(int(w * 0.20) + 1, int(w * 0.80))
        band_area = max(1, (by1 - by0) * (bx1 - bx0))
        hair_in_brow = float((hair_mask[by0:by1, bx0:bx1] > 0).sum()) / float(band_area)
        glasses_in_brow = float((glasses_mask[by0:by1, bx0:bx1] > 0).sum()) / float(band_area)
        fy0 = max(0, int(round(face_top_y)))
        fy1 = min(h, max(fy0 + 1, int(round(brow_y))))
        fh_area = max(1, (fy1 - fy0) * max(1, int(w * 0.40)))
        forehead_hair_frac = float((hair_mask[fy0:fy1, int(w * 0.30) : int(w * 0.70)] > 0).sum()) / float(fh_area)

        brow_occluded_by_hair = bool(
            (brow_area_ratio < 0.008 and hair_occ_frac > 0.06)
            or hair_in_brow > 0.22
            or forehead_hair_frac > 0.55
        )
        brow_occluded_by_glasses = bool(is_sunglasses or glasses_in_brow > 0.28)
        brows_occluded = bool(brow_occluded_by_hair or brow_occluded_by_glasses)
        if is_sunglasses:
            brow_occlusion_reason = "sunglasses"
        elif brow_occluded_by_glasses:
            brow_occlusion_reason = "glasses"
        elif brow_occluded_by_hair:
            brow_occlusion_reason = "bangs"

    return {
        "clean_bgr": clean_bgr,
        "proj_mask": proj_mask,
        "skin_mask": skin_raw,
        "brow_mask": brow_mask,
        "eye_mask": eye_mask,
        "lip_mask": lip_mask,
        "glasses_mask": glasses_mask,
        "hair_mask": hair_mask,
        "has_glasses": bool(has_glasses),
        "is_sunglasses": bool(is_sunglasses),
        "glasses_frac": round(glasses_frac, 4),
        "hair_occlusion_frac": round(hair_occ_frac, 4),
        "parsed_skin_hex": parsed_skin_hex,
        "lip_hex": lip_hex,
        "brow_area_ratio": round(brow_area_ratio, 4),
        "hairline_to_brow_frac": round(hairline_to_brow_frac, 4),
        "forehead_hair_frac": round(forehead_hair_frac, 4),
        "brows_occluded": bool(brows_occluded),
        "brow_occlusion_reason": brow_occlusion_reason,
        "mouth_open_frac": round(mouth_open_frac, 4),
        "hat_frac": round(hat_frac, 4),
    }


def predict_3ddfa_pose_and_shape(
    img_bgr: np.ndarray,
    box: Optional[tuple[int, int, int, int]],
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run 3DDFA_V2 MobileNetV1 ONNX on face box to estimate 3D head yaw/pitch/roll & 3DMM shape."""
    if not force and not settings.enable_3ddfa:
        return None
    if img_bgr is None or img_bgr.size == 0 or box is None:
        return None
    if not _TDDFA_PATH.is_file():
        return None
    norm = _tddfa_norm()
    if norm is None:
        return None
    p_mean, p_std = norm

    l, t, bw, bh = box
    if bw < 8 or bh < 8:
        return None
    r, b = l + bw, t + bh
    old_size = 0.5 * ((r - l) + (b - t))
    cx = l + 0.5 * bw
    cy = t + 0.5 * bh + old_size * 0.14
    size = max(16, int(old_size * 1.58))
    sx, sy = int(round(cx - size * 0.5)), int(round(cy - size * 0.5))
    ex, ey = sx + size, sy + size
    ih, iw = img_bgr.shape[:2]

    roi = np.zeros((size, size, 3), dtype=np.uint8)
    x0, y0 = max(0, sx), max(0, sy)
    x1, y1 = min(iw, ex), min(ih, ey)
    if x1 <= x0 or y1 <= y0:
        return None
    roi[y0 - sy : y1 - sy, x0 - sx : x1 - sx] = img_bgr[y0:y1, x0:x1]

    roi_120 = cv2.resize(roi, (120, 120), interpolation=cv2.INTER_LINEAR)
    inp = (roi_120.astype(np.float32).transpose(2, 0, 1)[None, ...] - 127.5) / 128.0

    sess = _ort_session(_TDDFA_PATH)
    raw = sess.run(None, {sess.get_inputs()[0].name: inp})[0].flatten().astype(np.float32)
    param = raw * p_std + p_mean

    P = param[:12].reshape(3, 4)
    R1 = P[0:1, :3]
    R2 = P[1:2, :3]
    n1 = max(1e-8, float(np.linalg.norm(R1)))
    n2 = max(1e-8, float(np.linalg.norm(R2)))
    r1 = R1 / n1
    r2 = R2 / n2
    r3 = np.cross(r1, r2)
    R = np.concatenate((r1, r2, r3), axis=0)

    if R[2, 0] > 0.998:
        x_rad = math.pi / 2.0
        y_rad = math.atan2(-R[0, 1], -R[0, 2])
        z_rad = 0.0
    elif R[2, 0] < -0.998:
        x_rad = -math.pi / 2.0
        y_rad = math.atan2(R[0, 1], R[0, 2])
        z_rad = 0.0
    else:
        x_rad = math.asin(float(np.clip(R[2, 0], -1.0, 1.0)))
        cx_r = max(1e-6, math.cos(x_rad))
        y_rad = math.atan2(R[2, 1] / cx_r, R[2, 2] / cx_r)
        z_rad = math.atan2(R[1, 0] / cx_r, R[0, 0] / cx_r)

    yaw_deg = math.degrees(x_rad)
    pitch_deg = math.degrees(y_rad)
    roll_deg = math.degrees(z_rad)
    raw_shp = raw[12:52]
    raw_exp = raw[52:62] if raw.size >= 62 else np.zeros(10, dtype=np.float32)
    return {
        "yaw_deg": round(yaw_deg, 2),
        "pitch_deg": round(pitch_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "is_tilted": bool(abs(yaw_deg) > 10.0 or abs(pitch_deg) > 10.0 or abs(roll_deg) > 10.0),
        "pose_scale": round(0.5 * (n1 + n2), 5),
        "shape_l2": round(float(np.linalg.norm(raw_shp[:10])), 4),
        "alpha_shp": [round(float(v), 5) for v in raw_shp.tolist()],
        "alpha_exp": [round(float(v), 5) for v in raw_exp.tolist()],
    }
