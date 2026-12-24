"""Local CPU photo analysis. No network, no temp files, no cloud APIs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

try:
    from app.face_parser import parse_face_crop, predict_3ddfa_pose_and_shape
except Exception:
    try:
        from face_parser import parse_face_crop, predict_3ddfa_pose_and_shape
    except Exception:
        def parse_face_crop(*_a, **_kw):  # type: ignore[misc]
            return None

        def predict_3ddfa_pose_and_shape(*_a, **_kw):  # type: ignore[misc]
            return None

try:
    from app.anthropometry import compute_coupled_proportions, normalize_body_shape
except Exception:
    from anthropometry import compute_coupled_proportions, normalize_body_shape

_ROOT = Path(__file__).resolve().parent.parent
_SEG_PATH = _ROOT / "models" / "segformer_b2_clothes.onnx"
_POSE_PATH = _ROOT / "models" / "body_keypoints.onnx"
_FACE_PATH = _ROOT / "models" / "face_landmarks.onnx"

HAIR_IDS = (
    "buzz",
    "short_crop",
    "short_wavy",
    "short_fade_wavy_2b",
    "side_part_1b",
    "textured_fringe_1a",
    "short_messy",
    "short_curly",
    "short_curly_3b",
    "afro",
    "afro_4c_hightop",
    "bob",
    "bob_bangs",
    "blunt_bob_bangs_1a",
    "curled_bob",
    "shoulder_straight",
    "shoulder_wavy",
    "layered_shoulder_waves_2c",
    "shoulder_bangs",
    "long_straight",
    "long_bangs",
    "long_wavy",
    "long_curly",
    "long_braids_4b",
    "shaggy",
    "ponytail",
    "bun",
    "high_bun",
    "high_bun_1b",
    "braid",
    "double_braid",
    "french_braid_bun",
    "hijab",
)
TOP_IDS = (
    "tank_top",
    "tshirt_fitted",
    "tshirt_relaxed",
    "longsleeve_tee",
    "button_shirt",
    "hoodie_sweater",
)
BOTTOM_IDS = ("skinny", "slim", "straight", "bootcut", "relaxed", "wide")
_BOTTOM_ALIASES = {"wide_leg": "wide", "baggy": "wide"}

FACE_KEYS = (
    "face_width",
    "jaw_width",
    "chin_length",
    "nose_width",
    "nose_length",
    "eye_spacing",
    "lip_fullness",
    "cheek_fullness",
)
BODY_KEYS = (
    "weight",
    "muscle",
    "proportions",
    "waist_ratio",
    "hip_ratio",
    "chest_ratio",
    "shoulder_ratio",
    "belly",
    "thigh_ratio",
)
MEAS_KEYS = ("height_cm", "waist_cm", "hip_cm", "chest_cm", "thigh_cm", "inseam_cm")
_CM_BOUNDS = {
    "waist_cm": (45.0, 180.0),
    "hip_cm": (55.0, 190.0),
    "chest_cm": (55.0, 180.0),
    "thigh_cm": (30.0, 110.0),
    "inseam_cm": (50.0, 110.0),
}
_NORMS = {
    "female": {"waist_cm": 74.0, "hip_cm": 98.0, "chest_cm": 90.0, "thigh_cm": 57.0},
    "male": {"waist_cm": 82.0, "hip_cm": 96.0, "chest_cm": 98.0, "thigh_cm": 56.0},
}
_WIDTH_REF = {"shoulder": 0.25, "chest": 0.22, "waist": 0.18, "hip": 0.23, "thigh": 0.11}
_LEVELS = {
    "shoulder": 0.18,
    "chest": 0.28,
    "waist": 0.45,
    "hip": 0.53,
    "thigh": 0.66,
    "ankle": 0.94,
}
# mattmdjaga/segformer_b2_clothes ATR 18-class labels.
_ATR = {
    "hat": (1,),
    "hair": (2,),
    "sunglasses": (3,),
    "upper_clothes": (4,),
    "skirt": (5,),
    "pants": (6,),
    "dress": (7,),
    "belt": (8,),
    "lower_clothes": (5, 6),
    "face": (11,),
    "legs": (12, 13),
    "arms": (14, 15),
    "shoes": (9, 10),
    "bag": (16,),
    "scarf": (17,),
}
_PART_NAMES = ("hair", "face", "upper_clothes", "lower_clothes", "arms", "legs", "shoes")
_EXTRA_MASK_NAMES = ("hat", "sunglasses", "skirt", "pants", "dress", "belt", "bag", "scarf")
_DEFAULT_COLORS = {
    "skin": "#d4ab98",
    "hair": "#2b1d0e",
    "eye": "#3d2314",
    "top": "#e3e4eb",
    "bottom": "#315b81",
    "footwear": "#adb0b1",
}
_SCAN_COLOR_KEYS = ("hair", "skin", "top", "bottom", "footwear")
_SESSIONS: Dict[str, Any] = {}
_FACE_CASCADE = None

_MIN_SIDE = 24


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(max(lo, min(hi, value)))


def _bgr_hex(bgr: np.ndarray) -> str:
    b, g, r = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return f"#{r:02x}{g:02x}{b:02x}"


def _zero_face() -> Dict[str, float]:
    return {key: 0.0 for key in FACE_KEYS}


def _gender_key(gender: str) -> str:
    try:
        return "male" if str(gender).lower() == "male" else "female"
    except Exception:
        return "female"


def _decode(data: Optional[bytes]) -> Optional[np.ndarray]:
    if not data or not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size < 16:
        return None
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if img is None or img.size == 0 or img.ndim != 3:
        return None
    return img


def _usable(img: Optional[np.ndarray]) -> bool:
    return img is not None and min(img.shape[:2]) >= _MIN_SIDE


def _downscale(img: np.ndarray, max_side: int = 768) -> tuple[np.ndarray, float]:
    height, width = img.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(
        img,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _empty_masks(shape: tuple[int, int]) -> Dict[str, np.ndarray]:
    masks = {name: np.zeros(shape, np.uint8) for name in _PART_NAMES}
    for name in _EXTRA_MASK_NAMES:
        masks[name] = np.zeros(shape, np.uint8)
    masks["person"] = np.zeros(shape, np.uint8)
    masks["skirt_or_dress"] = np.zeros(shape, np.uint8)
    masks["pants_only"] = np.zeros(shape, np.uint8)
    return masks


def _neutral_assets(gender: str) -> Dict[str, str]:
    return {
        # Only used when hairstyle detection is inconclusive; keep it aligned
        # with the higher-fidelity fallback used by avatar generation.
        "hair_id": "short_crop" if gender == "male" else "layered_shoulder_waves_2c",
        "top_id": "tshirt_fitted",
        "bottom_cut": "straight",
        "footwear_id": "sneakers",
    }


def _reference_cm(gender: str, height: float) -> Dict[str, float]:
    scale = height / 170.0
    norms = _NORMS[gender]
    return {
        "height_cm": height,
        "waist_cm": norms["waist_cm"] * scale,
        "hip_cm": norms["hip_cm"] * scale,
        "chest_cm": norms["chest_cm"] * scale,
        "thigh_cm": norms["thigh_cm"] * scale,
        "inseam_cm": height * 0.45,
    }


def _coerce_measurements(measurements: Optional[Dict[str, float]], gender: str) -> Dict[str, float]:
    src = measurements if isinstance(measurements, dict) else {}
    try:
        height = float(src.get("height_cm", 170.0))
    except (TypeError, ValueError):
        height = 170.0
    if not math.isfinite(height) or not (50.0 < height < 300.0):
        height = 170.0
    weight_val = src.get("weight_kg", None)
    base = (
        _bmi_measurements(height, float(weight_val), gender)
        if weight_val not in (None, "") and math.isfinite(float(weight_val)) and float(weight_val) > 0
        else _reference_cm(gender, height)
    )
    out = {"height_cm": height}
    for key in MEAS_KEYS[1:]:
        try:
            raw = src.get(key, None)
            value = base[key] if raw in (None, "") else float(raw)
        except (TypeError, ValueError):
            value = base[key]
        if not math.isfinite(value) or value <= 0:
            value = base[key]
        lo, hi = _CM_BOUNDS[key]
        out[key] = _clamp(value, lo, hi)
    return out


def _round_measurements(meas: Dict[str, float]) -> Dict[str, float]:
    return {key: round(float(meas[key]), 1) for key in MEAS_KEYS}


def _bmi_measurements(height_cm: float, weight_kg: Optional[float], gender: str) -> Dict[str, float]:
    factor = 1.0
    try:
        if weight_kg is not None and float(weight_kg) > 0 and height_cm > 0:
            bmi = float(weight_kg) / ((height_cm / 100.0) ** 2)
            factor = max(0.82, min(1.30, bmi / 22.5))
    except (TypeError, ValueError):
        factor = 1.0
    male = gender == "male"
    return {
        "height_cm": round(float(height_cm), 1),
        "waist_cm": round((82.0 if male else 74.0) * factor, 1),
        "hip_cm": round((96.0 if male else 98.0) * factor, 1),
        "chest_cm": round((98.0 if male else 90.0) * factor, 1),
        "thigh_cm": round((56.0 if male else 57.0) * factor, 1),
        "inseam_cm": round(float(height_cm) * 0.45, 1),
    }


def _neutral_analysis(
    gender: str,
    meas: Dict[str, float],
    from_caller: bool,
    *,
    weight_kg: Optional[float] = None,
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
) -> Dict[str, Any]:
    coupled = compute_coupled_proportions(
        gender=gender,
        height_cm=meas.get("height_cm", 170.0),
        weight_kg=weight_kg,
        age=age,
        body_shape=body_shape,
        observations=meas if from_caller else None,
        supplied_keys=MEAS_KEYS if from_caller else None,
    )
    fused = dict(coupled.measurement_dict())
    for k in MEAS_KEYS:
        if k in meas and from_caller:
            fused[k] = round(float(fused.get(k, meas[k])), 1)
    morphs = _body_morphs(fused, gender, None, None, coupled=coupled) if from_caller else {key: 0.0 for key in BODY_KEYS}
    skin_hex = _DEFAULT_COLORS["skin"]
    return {
        "body_morphs": morphs,
        "face_morphs": _zero_face(),
        "face_asymmetry": {
            "eye_tilt_delta": 0.0,
            "eye_height_delta": 0.0,
            "brow_arch_delta": 0.0,
            "mouth_corner_delta": 0.0,
            "nose_micro_offset": 0.0,
            "jaw_asym": 0.0,
        },
        "selected_assets": _neutral_assets(gender),
        "colors": dict(_DEFAULT_COLORS),
        "measurements": fused,
        "body_shape": coupled.body_shape,
        "fitzpatrick_type": _fitzpatrick_type(skin_hex),
        "detected_outfit": _default_detected_outfit(),
        "pose_quality": {"front_yaw_deg": 0.0, "arm_pose": "relaxed", "occlusion_flags": []},
        "anthropometry_report": coupled.to_dict(),
        "face_crop_png": None,
        "face_parse_mask_png": None,
        "face_parsing": None,
        "face_landmarks": None,
        "top_crop_png": None,
        "bottom_crop_png": None,
        "side_top_crop_png": None,
        "side_bottom_crop_png": None,
    }


def _caller_supplied(measurements: Optional[Dict[str, float]]) -> bool:
    if not isinstance(measurements, dict):
        return False
    return any(measurements.get(key) not in (None, "") for key in MEAS_KEYS)


def _session(path: Path) -> Any:
    if not path.is_file():
        return None
    key = str(path)
    cached = _SESSIONS.get(key)
    if cached is not None:
        return cached
    try:
        import onnxruntime as ort

        if "CPUExecutionProvider" not in ort.get_available_providers():
            return None
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception:
        return None
    _SESSIONS[key] = sess
    return sess


def _input_spec(sess: Any) -> tuple[str, str, Optional[int], Optional[int], str]:
    inp = sess.get_inputs()[0]
    shape = list(inp.shape)
    dims = [dim if isinstance(dim, int) and dim > 0 else None for dim in shape]
    layout = "NCHW"
    in_h, in_w = 512, 512
    if len(dims) == 4 and dims[1] in (1, 3):
        layout = "NCHW"
        in_h = dims[2] or 512
        in_w = dims[3] or 512
    elif len(dims) == 4 and dims[-1] in (1, 3):
        layout = "NHWC"
        in_h = dims[1] or 512
        in_w = dims[2] or 512
    dtype = "float32"
    type_name = str(getattr(inp, "type", "")).lower()
    if "uint8" in type_name:
        dtype = "uint8"
    return inp.name, layout, in_h, in_w, dtype


def _blob(img_bgr: np.ndarray, layout: str, in_h: int, in_w: int, dtype: str, norm: str) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    if dtype == "uint8":
        blob = resized.astype(np.uint8)
    else:
        x = resized.astype(np.float32)
        if norm == "imagenet":
            x = x / 255.0
            mean = np.array([0.485, 0.456, 0.406], np.float32)
            std = np.array([0.229, 0.224, 0.225], np.float32)
            x = (x - mean) / std
        elif norm == "minus_one_one":
            x = x / 127.5 - 1.0
        else:
            x = x / 255.0
        blob = x.astype(np.float32)
    if layout == "NCHW":
        blob = np.transpose(blob, (2, 0, 1))
    return blob[None, ...]


def _labels_from_output(out: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(out)
    if arr.ndim == 4:
        if arr.shape[1] <= 64 and (arr.shape[2] > arr.shape[1]):
            labels = np.argmax(arr[0], axis=0)
        elif arr.shape[-1] <= 64:
            labels = np.argmax(arr[0], axis=-1)
        else:
            return None
    elif arr.ndim == 3:
        if arr.shape[0] <= 64 and arr.shape[0] < arr.shape[-1]:
            labels = np.argmax(arr, axis=0)
        else:
            labels = arr[0]
    elif arr.ndim == 2:
        labels = arr
    else:
        return None
    if int(np.max(labels)) > 32:
        return None
    return labels.astype(np.uint8)


def _masks_from_labels(labels: np.ndarray) -> Dict[str, np.ndarray]:
    masks = {name: np.zeros(labels.shape, np.uint8) for name in _PART_NAMES}
    for name, ids in _ATR.items():
        masks[name] = np.isin(labels, ids).astype(np.uint8) * 255
    dress = labels == 7
    skirt = labels == 5
    pants = labels == 6
    if np.any(dress):
        ys = np.flatnonzero(dress.any(axis=1))
        if ys.size:
            mid = int(ys.min() + 0.42 * max(1, ys.max() - ys.min()))
            upper = dress.copy()
            upper[mid:, :] = False
            lower = dress.copy()
            lower[:mid, :] = False
            masks["upper_clothes"] = np.where(upper, 255, masks["upper_clothes"]).astype(np.uint8)
            masks["lower_clothes"] = np.where(lower, 255, masks["lower_clothes"]).astype(np.uint8)
    # Exclude accessories like shoulder bags/totes (ATR 16) from body/garment silhouettes
    person = ((labels > 0) & (labels != 16)).astype(np.uint8) * 255
    masks["person"] = person
    masks["skirt_or_dress"] = (skirt | dress).astype(np.uint8) * 255
    masks["pants_only"] = pants.astype(np.uint8) * 255
    return masks


def _refine_real_world_mask(
    masks: Dict[str, np.ndarray],
    kpts_raw: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Keep strictly the largest keypoint-anchored human connected component.

    Eliminates background people, mirror reflections, furniture, and street poles
    from body widths and skin/garment color samples.
    """
    person = masks.get("person")
    if person is None or int((person > 0).sum()) < 80:
        return masks
    h, w = person.shape[:2]
    fg_u8 = (person > 0).astype(np.uint8) * 255
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if count <= 2:
        return masks

    valid_kpts: list[tuple[float, float]] = []
    head_kpts: list[tuple[float, float]] = []
    if kpts_raw is not None and len(kpts_raw) >= 17:
        conf = kpts_raw[:, 2] if kpts_raw.shape[1] >= 3 else np.ones(len(kpts_raw), np.float32)
        for i in range(len(kpts_raw)):
            if float(conf[i]) >= 0.2:
                kx, ky = float(kpts_raw[i, 0]), float(kpts_raw[i, 1])
                if 0.0 <= kx < w and 0.0 <= ky < h:
                    valid_kpts.append((kx, ky))
                    if i <= 4:
                        head_kpts.append((kx, ky))

    best_idx = 1
    best_score = (-1, -1.0)
    for idx in range(1, count):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < 20.0:
            continue
        cx = float(centroids[idx][0])
        center_dist = abs(cx - w * 0.5) / max(1.0, float(w))
        kpt_hits = 0
        if valid_kpts:
            for kx, ky in valid_kpts:
                ix = int(round(_clamp(kx, 0.0, w - 1.0)))
                iy = int(round(_clamp(ky, 0.0, h - 1.0)))
                y0_r, y1_r = max(0, iy - 3), min(h, iy + 4)
                x0_r, x1_r = max(0, ix - 3), min(w, ix + 4)
                if np.any(labels[y0_r:y1_r, x0_r:x1_r] == idx):
                    kpt_hits += 1
        weighted_area = area * (1.0 - 0.30 * center_dist)
        score = (kpt_hits, weighted_area)
        if score > best_score:
            best_score = score
            best_idx = idx

    keep_mask = labels == best_idx
    bx, by, bw, bh, best_area = [int(v) for v in stats[best_idx]]
    # Preserve vertically aligned detached head/shoes (e.g. collar/sock gap) strictly inside the torso corridor
    face_m = masks.get("face")
    hair_m = masks.get("hair")
    shoes_m = masks.get("shoes")
    for idx in range(1, count):
        if idx == best_idx:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        x_c, y_c, w_c, h_c, area_c = [int(v) for v in stats[idx]]
        if area_c < max(24, int(best_area * 0.015)):
            continue
        if not (bx + 0.05 * bw <= cx <= bx + 0.95 * bw) or w_c > max(16, int(bw * 0.85)):
            continue
        comp_m = labels == idx
        is_head = (y_c + h_c <= by + 8) and (
            (face_m is not None and int((comp_m & (face_m > 0)).sum()) >= max(12, area_c // 3))
            or (hair_m is not None and int((comp_m & (hair_m > 0)).sum()) >= max(12, area_c // 3))
        )
        if is_head and head_kpts:
            if not any(
                np.any(comp_m[max(0, int(ky) - 4) : min(h, int(ky) + 5), max(0, int(kx) - 4) : min(w, int(kx) + 5)])
                for kx, ky in head_kpts
            ):
                is_head = False
        is_shoe = (y_c >= by + bh - 8) and (
            shoes_m is not None and int((comp_m & (shoes_m > 0)).sum()) >= max(12, area_c // 3)
        )
        if is_head or is_shoe:
            keep_mask = keep_mask | comp_m

    keep_u8 = keep_mask.astype(np.uint8) * 255
    out = dict(masks)
    for key, arr in masks.items():
        if key == "bag":
            continue
        if isinstance(arr, np.ndarray) and arr.shape[:2] == (h, w):
            out[key] = cv2.bitwise_and(arr, keep_u8)
    return out


def _segformer_masks(img: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    sess = _session(_SEG_PATH)
    if sess is None:
        return None
    try:
        name, layout, in_h, in_w, dtype = _input_spec(sess)
        blob = _blob(img, layout, int(in_h), int(in_w), dtype, "imagenet")
        out = sess.run(None, {name: blob})[0]
        labels = _labels_from_output(out)
        if labels is None:
            return None
        height, width = img.shape[:2]
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        masks = _masks_from_labels(labels)
        covered = int((masks["person"] > 0).sum())
        if covered < 80:
            return None
        return masks
    except Exception:
        return None


def _reshape_points(arr: np.ndarray) -> Optional[np.ndarray]:
    a = np.squeeze(np.asarray(arr, dtype=np.float32))
    if a.ndim == 2 and a.shape[0] in (17, 33, 68, 98, 468, 478) and a.shape[1] >= 2:
        return a[:, :3] if a.shape[1] >= 3 else a[:, :2]
    if a.ndim == 3 and a.shape[-2] in (17, 33, 68, 98, 468, 478) and a.shape[-1] >= 2:
        flat = a.reshape(-1, a.shape[-1])
        return flat[: a.shape[-2], : min(3, flat.shape[1])]
    if a.ndim == 1:
        if a.size == 195:
            # BlazePose raw landmarks: x, y, z, visibility, presence.
            pts = a.reshape(39, 5)
            return np.stack([pts[:, 0], pts[:, 1], pts[:, 3]], axis=1)
        for count, dim in ((478, 3), (468, 3), (98, 2), (68, 3), (68, 2), (33, 5), (33, 3), (17, 3), (17, 2)):
            if a.size == count * dim:
                pts = a.reshape(count, dim)
                return pts[:, : min(3, dim)]
    return None


def _first_points(outputs: Any) -> Optional[np.ndarray]:
    seq = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    for item in seq:
        pts = _reshape_points(np.asarray(item))
        if pts is not None:
            return pts
    return None


def _map_norm_points(pts: np.ndarray, width: int, height: int, in_w: int, in_h: int) -> np.ndarray:
    xy = pts[:, :2].astype(np.float32)
    peak = float(np.nanmax(np.abs(xy))) if xy.size else 0.0
    if peak <= 2.5:
        # MoveNet-17 stores (y, x). MediaPipe face and pose store (x, y).
        use_yx = False
        if len(xy) == 17:
            yx_ys = xy[:, 0] * height
            xy_ys = xy[:, 1] * height
            use_yx = bool(yx_ys[0] + 1.0 < yx_ys[-1] and not (xy_ys[0] + 1.0 < xy_ys[-1]))
        if use_yx:
            xs = xy[:, 1] * width
            ys = xy[:, 0] * height
        else:
            xs = xy[:, 0] * width
            ys = xy[:, 1] * height
    else:
        xs = xy[:, 0] * (width / float(max(1, in_w)))
        ys = xy[:, 1] * (height / float(max(1, in_h)))
    mapped = np.stack([xs, ys], axis=1)
    if pts.shape[1] >= 3:
        return np.concatenate([mapped, pts[:, 2:3]], axis=1)
    return mapped


def _run_points(path: Path, img: np.ndarray, norms: tuple[str, ...]) -> Optional[np.ndarray]:
    sess = _session(path)
    if sess is None:
        return None
    try:
        name, layout, in_h, in_w, dtype = _input_spec(sess)
        height, width = img.shape[:2]
        for norm in norms:
            blob = _blob(img, layout, int(in_h), int(in_w), dtype, norm)
            outputs = sess.run(None, {name: blob})
            pts = _first_points(outputs)
            if pts is None:
                continue
            mapped = _map_norm_points(pts, width, height, int(in_w), int(in_h))
            span = np.ptp(mapped[:, :2], axis=0)
            if float(span.min()) >= 4.0:
                return mapped
    except Exception:
        return None
    return None


def _foreground(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    height, width = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    raw = (dist > 14.0).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    if count <= 1:
        return np.zeros((height, width), np.uint8), 0, height - 1
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max()) if areas.size else 0
    keep = np.zeros(count, dtype=bool)
    floor = max(40, int(largest * 0.05))
    for idx, area in enumerate(areas, start=1):
        if int(area) >= floor:
            keep[idx] = True
    raw = np.where(keep[labels], np.uint8(255), np.uint8(0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 15))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel, iterations=1)
    ys = np.flatnonzero(closed.any(axis=1))
    if ys.size < 20:
        return raw, 0, height - 1
    return raw, int(ys.min()), int(ys.max())


def _is_skin_bgr(bgr: np.ndarray) -> bool:
    pix = np.array([[np.clip(bgr, 0, 255).astype(np.uint8)]], np.uint8)
    ycrcb = cv2.cvtColor(pix, cv2.COLOR_BGR2YCrCb)[0, 0]
    y, cr, cb = (int(ycrcb[0]), int(ycrcb[1]), int(ycrcb[2]))
    return y >= 40 and 133 <= cr <= 173 and 77 <= cb <= 127


def _color_segments(img: np.ndarray, fg: np.ndarray, y0: int, y1: int) -> Optional[list[tuple[int, int]]]:
    ph = max(1, y1 - y0)
    ys: list[int] = []
    meds: list[np.ndarray] = []
    for y in range(y0, y1 + 1):
        cols = np.flatnonzero(fg[y] > 0)
        if cols.size < 6:
            continue
        c0, c1 = int(cols[0]), int(cols[-1])
        span = max(1, c1 - c0)
        lo = c0 + int(span * 0.25)
        hi = c0 + int(span * 0.75)
        mid = cols[(cols >= lo) & (cols <= hi)]
        use = mid if mid.size >= 4 else cols
        meds.append(np.median(img[y, use], axis=0))
        ys.append(y)
    if len(ys) < 12:
        return None
    y_arr = np.asarray(ys)
    med = np.asarray(meds, np.float32)
    # Raw row-to-row jumps. Smoothing a step of ~70 down to a 5px ramp drops it under a fixed gate.
    delta = np.linalg.norm(np.diff(med, axis=0), axis=1)
    min_gap = max(4, int(ph * 0.035))
    bounds: list[int] = []
    last = -min_gap
    for i, value in enumerate(delta):
        if value < 20.0:
            continue
        if i - last < min_gap:
            if bounds and value > delta[bounds[-1]]:
                bounds[-1] = i
                last = i
            continue
        bounds.append(i)
        last = i
    if not bounds:
        return None
    edges = [int(y_arr[0])]
    for i in bounds:
        edges.append(int(y_arr[min(i + 1, len(y_arr) - 1)]))
    edges.append(int(y_arr[-1]) + 1)
    edges = sorted(set(edges))
    segs = [(edges[i], edges[i + 1] - 1) for i in range(len(edges) - 1) if edges[i + 1] - edges[i] > 2]
    return segs or None


def _paint(mask: np.ndarray, fg: np.ndarray, y0: int, y1: int) -> None:
    y0 = max(0, y0)
    y1 = min(mask.shape[0] - 1, y1)
    if y1 >= y0:
        mask[y0 : y1 + 1] = np.maximum(mask[y0 : y1 + 1], fg[y0 : y1 + 1])


def _split_arms(img: np.ndarray, fg: np.ndarray, masks: Dict[str, np.ndarray], y0: int, y1: int) -> None:
    ph = max(1, y1 - y0)
    r0 = min(img.shape[0], max(0, y0 + int(ph * 0.16)))
    r1 = min(img.shape[0], max(r0, y0 + int(ph * 0.50)))
    if r1 <= r0:
        return
    ycrcb = cv2.cvtColor(img[r0:r1], cv2.COLOR_BGR2YCrCb)
    arms = masks["arms"]
    clothes = masks["upper_clothes"]
    for i, y in enumerate(range(r0, r1)):
        cols = np.flatnonzero(fg[y] > 0)
        if cols.size < 10:
            continue
        c0, c1 = int(cols[0]), int(cols[-1])
        span = max(1, c1 - c0)
        edge = max(2, int(span * 0.18))
        side = cols[(cols <= c0 + edge) | (cols >= c1 - edge)]
        if side.size == 0:
            continue
        cr = ycrcb[i, side, 1]
        cb = ycrcb[i, side, 2]
        yy = ycrcb[i, side, 0]
        skin = (yy >= 40) & (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        skin_cols = side[skin]
        if skin_cols.size:
            arms[y, skin_cols] = 255
            clothes[y, skin_cols] = 0


def _geometric_parts(img: np.ndarray, fg: np.ndarray, y0: int, y1: int, masks: Dict[str, np.ndarray]) -> None:
    ph = max(1, y1 - y0)
    bands = {
        "hair": (0.00, 0.09),
        "face": (0.07, 0.16),
        "upper_clothes": (0.18, 0.46),
        "lower_clothes": (0.48, 0.80),
        "legs": (0.74, 0.92),
        "shoes": (0.90, 0.995),
    }
    for key, (a, b) in bands.items():
        _paint(masks[key], fg, y0 + int(ph * a), y0 + int(ph * b))
    head0 = y0
    head1 = min(fg.shape[0], y0 + int(ph * 0.22))
    if head1 > head0:
        roi = img[head0:head1]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        head = fg[head0:head1] > 0
        skin = (
            head
            & (ycrcb[:, :, 0] >= 40)
            & (ycrcb[:, :, 1] >= 133)
            & (ycrcb[:, :, 1] <= 173)
            & (ycrcb[:, :, 2] >= 77)
            & (ycrcb[:, :, 2] <= 127)
        )
        masks["face"][head0:head1] = np.where(skin, 255, 0).astype(np.uint8)
        masks["hair"][head0:head1] = np.where(head & ~skin, 255, 0).astype(np.uint8)
    _split_arms(img, fg, masks, y0, y1)


def _segment_median(img: np.ndarray, fg: np.ndarray, a: int, b: int) -> Optional[np.ndarray]:
    sl = fg[a : b + 1] > 0
    if int(sl.sum()) < 12:
        return None
    return np.median(img[a : b + 1][sl], axis=0)


def _opencv_parts(img: np.ndarray) -> Dict[str, np.ndarray]:
    fg, y0, y1 = _foreground(img)
    masks = _empty_masks(fg.shape)
    masks["person"] = fg
    if int((fg > 0).sum()) < 40 or y1 <= y0:
        return masks
    segs = _color_segments(img, fg, y0, y1)
    ph = max(1, y1 - y0)
    if not segs:
        _geometric_parts(img, fg, y0, y1, masks)
        return masks
    described = []
    for a, b in segs:
        med = _segment_median(img, fg, a, b)
        if med is None:
            continue
        pos = (((a + b) / 2.0) - y0) / ph
        described.append((a, b, pos, _is_skin_bgr(med), (b - a) / ph))
    if len(described) < 2:
        _geometric_parts(img, fg, y0, y1, masks)
        return masks
    if described[-1][2] > 0.82 and described[-1][4] < 0.22 and not described[-1][3]:
        _paint(masks["shoes"], fg, described[-1][0], described[-1][1])
        described = described[:-1]
    if described and (not described[0][3]) and described[0][2] < 0.25:
        _paint(masks["hair"], fg, described[0][0], described[0][1])
        described = described[1:]
    face = [seg for seg in described if seg[3] and seg[2] < 0.42]
    rest = [seg for seg in described if not (seg[3] and seg[2] < 0.42)]
    legs = [seg for seg in rest if seg[3]]
    cloth = [seg for seg in rest if not seg[3]]
    for seg in face:
        _paint(masks["face"], fg, seg[0], seg[1])
    if cloth:
        _paint(masks["upper_clothes"], fg, cloth[0][0], cloth[0][1])
        for seg in cloth[1:]:
            _paint(masks["lower_clothes"], fg, seg[0], seg[1])
    for seg in legs:
        _paint(masks["legs"], fg, seg[0], seg[1])
    if int((masks["upper_clothes"] > 0).sum()) < 30 and int((masks["lower_clothes"] > 0).sum()) < 30:
        _geometric_parts(img, fg, y0, y1, masks)
        return masks
    _split_arms(img, fg, masks, y0, y1)
    return masks


def _mask_spread(img: np.ndarray, mask: np.ndarray) -> float:
    pix = img[mask > 0]
    if pix.shape[0] < 30:
        return 1e9
    return float(np.mean(np.std(pix.astype(np.float32), axis=0)))


def _segment(img: np.ndarray, kpts_raw: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    fallback = _opencv_parts(img)
    parsed = _segformer_masks(img)
    if parsed is None or int((parsed["person"] > 0).sum()) < 80:
        return _refine_real_world_mask(fallback, kpts_raw=kpts_raw)
    seg_person = int((parsed["person"] > 0).sum())
    for name in _PART_NAMES:
        onnx_n = int((parsed[name] > 0).sum())
        cv_n = int((fallback[name] > 0).sum())
        if cv_n < 40:
            continue
        # A busy background makes the OpenCV part huge. Keep the body-part network result.
        if onnx_n > 0 and cv_n > onnx_n * 2.5:
            continue
        # A speck, or a mask that mixes several flat colors (without being a larger patterned garment), loses to the OpenCV part.
        if onnx_n < max(40, int(cv_n * 0.2)) or (
            onnx_n <= int(cv_n * 1.35) and _mask_spread(img, fallback[name]) + 12.0 < _mask_spread(img, parsed[name])
        ):
            parsed[name] = fallback[name]
    cv_person = int((fallback["person"] > 0).sum())
    if cv_person <= int(seg_person * 1.4):
        parsed["person"] = np.maximum(parsed["person"], fallback["person"])
    return _refine_real_world_mask(parsed, kpts_raw=kpts_raw)


def _person_span(masks: Dict[str, np.ndarray]) -> tuple[int, int]:
    rows = np.flatnonzero((masks["person"] > 0).any(axis=1))
    if rows.size == 0:
        return 0, masks["person"].shape[0] - 1
    return int(rows.min()), int(rows.max())


def _row_width(mask: np.ndarray, y: int, band: int) -> float:
    height = mask.shape[0]
    widths = []
    for row in range(max(0, y - band), min(height, y + band + 1)):
        cols = np.flatnonzero(mask[row] > 0)
        if cols.size >= 2:
            widths.append(float(cols[-1] - cols[0]))
    if not widths:
        return 0.0
    return float(np.median(widths))


def _torso_center_x(person: np.ndarray, y0: int, y1: int) -> float:
    ph = max(1, y1 - y0)
    a = max(0, y0 + int(ph * 0.22))
    b = min(person.shape[0], y0 + int(ph * 0.48))
    if b <= a:
        return person.shape[1] / 2.0
    occ = (person[a:b] > 0).sum(axis=0)
    peak = int(occ.max()) if occ.size else 0
    if peak < 3:
        return person.shape[1] / 2.0
    xs = np.flatnonzero(occ >= peak * 0.5)
    if xs.size < 2:
        return person.shape[1] / 2.0
    return float(np.median(xs))


def _torso_width(mask: np.ndarray, y: int, band: int, center_x: float) -> float:
    """Width of the body run. Hands beside the hip are a separate run and are left out."""
    height = mask.shape[0]
    widths = []
    for row in range(max(0, y - band), min(height, y + band + 1)):
        cols = np.flatnonzero(mask[row] > 0)
        if cols.size < 2:
            continue
        cuts = np.where(np.diff(cols) > 2)[0]
        if cuts.size == 0:
            widths.append(float(cols[-1] - cols[0]))
            continue
        starts = np.concatenate([[0], cuts + 1])
        ends = np.concatenate([cuts, [cols.size - 1]])
        best_w = None
        best_d = 1e9
        for start, end in zip(starts, ends):
            x0, x1 = float(cols[start]), float(cols[end])
            dist = 0.0 if x0 <= center_x <= x1 else min(abs(center_x - x0), abs(center_x - x1))
            width = x1 - x0
            if best_w is None or dist < best_d or (dist == best_d and width > best_w):
                best_w = width
                best_d = dist
        if best_w is not None and best_w > 0:
            widths.append(best_w)
    if not widths:
        return 0.0
    return float(np.median(widths))


def _run_lengths(row: np.ndarray) -> list[int]:
    cols = np.flatnonzero(row > 0)
    if cols.size == 0:
        return []
    cuts = np.where(np.diff(cols) > 2)[0]
    starts = np.concatenate([[0], cuts + 1])
    ends = np.concatenate([cuts, [cols.size - 1]])
    return [int(cols[e] - cols[s] + 1) for s, e in zip(starts, ends)]


def _thigh_width(mask: np.ndarray, y: int, band: int, search: int = 0) -> float:
    height = mask.shape[0]
    separated = []
    merged = []
    y1 = min(height, y + max(band, search) + 1)
    for row in range(max(0, y - band), y1):
        runs = [run for run in _run_lengths(mask[row]) if run >= 4]
        if len(runs) >= 2:
            largest = sorted(runs, reverse=True)[:2]
            if largest[1] >= largest[0] * 0.45:
                separated.append(float(np.mean(largest)))
        elif len(runs) == 1:
            # ponytail: one blob is both thighs; 0.46 is one limb until legs separate
            merged.append(float(runs[0]) * 0.46)
    if len(separated) >= 2:
        # The upper thigh is the wide part. Rows farther down are the knee.
        order = np.sort(np.asarray(separated))
        return float(order[int(len(order) * 0.7)])
    if merged:
        return float(np.median(merged))
    return 0.0


def _raw_keypoints(img: np.ndarray) -> Optional[np.ndarray]:
    pts = _run_points(_POSE_PATH, img, ("minus_one_one", "unit"))
    if pts is None or len(pts) < 17:
        return None
    if pts.shape[1] < 3:
        ones = np.ones((len(pts), 1), dtype=np.float32)
        return np.concatenate([pts[:, :2].astype(np.float32), ones], axis=1)
    return pts.astype(np.float32)


def _keypoints_from_raw(pts: Optional[np.ndarray], img_h: int) -> Optional[Dict[str, float]]:
    if pts is None or len(pts) < 17:
        return None
    conf = pts[:, 2] if pts.shape[1] >= 3 else np.ones(len(pts), np.float32)
    ys = pts[:, 1]

    def mean_y(a: int, b: int) -> Optional[float]:
        got = [float(ys[i]) for i in (a, b) if i < len(ys) and float(conf[i]) >= 0.2]
        if not got:
            return None
        return float(np.mean(got))

    if len(pts) >= 33:
        pairs = {"shoulder": (11, 12), "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28)}
    else:
        pairs = {"shoulder": (5, 6), "hip": (11, 12), "knee": (13, 14), "ankle": (15, 16)}
    named = {name: mean_y(*idxs) for name, idxs in pairs.items()}
    shoulder, hip = named.get("shoulder"), named.get("hip")
    if shoulder is None or hip is None or hip <= shoulder + max(8.0, img_h * 0.12):
        return None
    knee = named.get("knee")
    ankle = named.get("ankle")
    return {
        "shoulder": shoulder,
        "chest": shoulder + 0.35 * (hip - shoulder),
        "waist": shoulder + 0.72 * (hip - shoulder),
        "hip": hip,
        "thigh": hip + 0.35 * ((knee if knee is not None else hip + (hip - shoulder)) - hip),
        "ankle": ankle if ankle is not None else hip + (hip - shoulder),
    }


def _keypoints(img: np.ndarray) -> Optional[Dict[str, float]]:
    return _keypoints_from_raw(_raw_keypoints(img), img.shape[0])


def _normalize_pose_measurements(
    person_mask: np.ndarray,
    masks: Dict[str, np.ndarray],
    widths: Dict[str, float],
    kpts_raw: Optional[np.ndarray],
    levels: Dict[str, float],
    y0: int,
    y1: int,
    tddfa_info: Optional[Dict[str, Any]] = None,
    gender: str = "female",
) -> tuple[Dict[str, float], Dict[str, Any]]:
    """Exclude hands-on-hips / hands-in-pockets arm loops & compensate 3/4 stance yaw."""
    norm_widths = dict(widths)
    ph = max(1, y1 - y0)
    h, w = person_mask.shape[:2]
    torso_mask = person_mask.copy()
    center_x = _torso_center_x(torso_mask, y0, y1)
    band = max(1, int(ph * 0.015))

    arm_pose = "relaxed"
    occlusion_flags: list[str] = []
    yaw_deg = 0.0

    waist_y = int(round(levels.get("waist", y0 + ph * 0.45)))
    hip_y = int(round(levels.get("hip", y0 + ph * 0.53)))
    chest_y = int(round(levels.get("chest", y0 + ph * 0.28)))

    # Exclude explicit bare-arm pixels near the waist/hip flank so hands beside/on hips don't widen scans
    arms_m = masks.get("arms")
    if arms_m is not None and arms_m.shape[:2] == (h, w):
        band_y0 = max(0, waist_y - int(ph * 0.14))
        band_y1 = min(h, hip_y + int(ph * 0.10))
        if band_y1 > band_y0:
            core_half = max(6.0, 0.42 * _torso_width(torso_mask, waist_y, band, center_x))
            c_lo = max(0, int(round(center_x - core_half)))
            c_hi = min(w, int(round(center_x + core_half)))
            arm_band = (arms_m[band_y0:band_y1] > 0).copy()
            arm_band[:, c_lo:c_hi] = False
            torso_mask[band_y0:band_y1][arm_band] = 0

    if kpts_raw is not None and len(kpts_raw) >= 17:
        conf = kpts_raw[:, 2] if kpts_raw.shape[1] >= 3 else np.ones(len(kpts_raw), np.float32)
        if len(kpts_raw) >= 33:
            idx_map = {
                "sh_l": 11, "sh_r": 12, "el_l": 13, "el_r": 14,
                "wr_l": 15, "wr_r": 16, "hip_l": 23, "hip_r": 24,
            }
        else:
            idx_map = {
                "sh_l": 5, "sh_r": 6, "el_l": 7, "el_r": 8,
                "wr_l": 9, "wr_r": 10, "hip_l": 11, "hip_r": 12,
            }

        def kpt(name: str) -> Optional[np.ndarray]:
            idx = idx_map[name]
            if idx < len(kpts_raw) and float(conf[idx]) >= 0.20:
                return kpts_raw[idx, :2].astype(np.float32)
            return None

        sh_l, sh_r = kpt("sh_l"), kpt("sh_r")
        el_l, el_r = kpt("el_l"), kpt("el_r")
        wr_l, wr_r = kpt("wr_l"), kpt("wr_r")
        hip_l, hip_r = kpt("hip_l"), kpt("hip_r")

        if sh_l is not None and sh_r is not None:
            center_x = 0.5 * float(sh_l[0] + sh_r[0])
            sh_span_n = abs(float(sh_r[0] - sh_l[0])) / float(ph)
            # Keypoint shoulder joints sit medial to deltoid edges (~0.185 H male, ~0.162 H female)
            expected_sh = 0.185 if gender == "male" else 0.162
            head_yaw = abs(float((tddfa_info or {}).get("yaw_deg") or 0.0))
            if sh_span_n < expected_sh * 0.84 and 0.05 <= sh_span_n:
                cos_est = _clamp(sh_span_n / expected_sh, 0.72, 1.0)
                yaw_deg = math.degrees(math.acos(cos_est))
                if tddfa_info and head_yaw <= 8.0:
                    yaw_deg = min(yaw_deg, 12.0) if sh_span_n >= expected_sh * 0.74 else yaw_deg
            elif tddfa_info and head_yaw > 10.0:
                yaw_deg = 0.65 * min(45.0, head_yaw)

        if tddfa_info and yaw_deg > 5.0 and abs(float(tddfa_info.get("yaw_deg") or 0.0)) > 6.0:
            head_yaw = abs(float(tddfa_info["yaw_deg"]))
            yaw_deg = 0.65 * yaw_deg + 0.35 * min(45.0, head_yaw)

        erase_r = max(4, int(round(ph * 0.026)))
        hands_on_hips = False
        hands_in_pockets = False
        arms_raised = False

        for side_sh, side_el, side_wr, side_hip in (
            (sh_l, el_l, wr_l, hip_l),
            (sh_r, el_r, wr_r, hip_r),
        ):
            if side_wr is not None and side_sh is not None and side_wr[1] < side_sh[1] - 0.02 * ph:
                arms_raised = True
            if side_el is None or side_wr is None:
                continue
            ref_hip = side_hip if side_hip is not None else np.array([center_x, float(hip_y)], np.float32)
            el_out = abs(float(side_el[0]) - center_x)
            sh_out = abs(float(side_sh[0]) - center_x) if side_sh is not None else el_out
            wr_to_hip = abs(float(side_wr[0]) - float(ref_hip[0]))
            el_to_hip = abs(float(side_el[0]) - float(ref_hip[0]))
            wr_y_near_hip = (hip_y - 0.12 * ph) <= float(side_wr[1]) <= (hip_y + 0.14 * ph)

            is_hip_loop = (el_out > max(sh_out * 1.10, 0.09 * ph)) and (wr_to_hip < el_to_hip * 0.85) and wr_y_near_hip
            is_pocket = (not is_hip_loop) and wr_y_near_hip and (wr_to_hip <= 0.11 * ph) and (
                abs(float(side_el[1]) - waist_y) <= 0.14 * ph
            )
            if is_hip_loop:
                hands_on_hips = True
            elif is_pocket:
                hands_in_pockets = True

            if is_hip_loop or is_pocket or abs(float(side_el[1]) - waist_y) <= 0.22 * ph:
                # Carve out outer elbow loop / forearm / hanging sleeve pixels while keeping the inner torso flank intact
                if side_hip is not None:
                    flank_half = max(8.0, abs(float(side_hip[0]) - center_x) + 0.028 * ph)
                else:
                    flank_half = max(8.0, 0.44 * _torso_width(torso_mask, int(round(levels["hip"])), band, center_x))
                arm_erase = np.zeros((h, w), dtype=np.uint8)
                p_el = (int(round(side_el[0])), int(round(side_el[1])))
                p_wr = (int(round(side_wr[0])), int(round(side_wr[1])))
                cv2.line(arm_erase, p_el, p_wr, 255, thickness=erase_r * 2)
                if side_sh is not None:
                    p_sh_mid = (
                        int(round(0.35 * side_sh[0] + 0.65 * side_el[0])),
                        int(round(0.35 * side_sh[1] + 0.65 * side_el[1])),
                    )
                    cv2.line(arm_erase, p_sh_mid, p_el, 255, thickness=erase_r * 2)
                c_lo = max(0, int(round(center_x - flank_half)))
                c_hi = min(w, int(round(center_x + flank_half)))
                arm_erase[:, c_lo:c_hi] = 0
                torso_mask[arm_erase > 0] = 0

        if hands_on_hips:
            arm_pose = "hands_on_hips"
            occlusion_flags.append("hands_on_hips")
        elif hands_in_pockets:
            arm_pose = "hands_in_pockets"
            occlusion_flags.append("hands_in_pockets")
        elif arms_raised:
            arm_pose = "arms_raised"
            occlusion_flags.append("arms_raised")
    elif tddfa_info and abs(float(tddfa_info.get("yaw_deg") or 0.0)) > 12.0:
        yaw_deg = 0.35 * min(45.0, abs(float(tddfa_info["yaw_deg"])))

    # Recompute torso widths from the arm-loop-cleaned torso mask
    for name in ("chest", "waist", "hip"):
        y_lvl = int(round(levels[name]))
        cleaned_w = _torso_width(torso_mask, y_lvl, band, center_x) / float(ph)
        if cleaned_w > 0.03:
            norm_widths[name] = cleaned_w

    # Apply clamped 1 / cos(yaw) foreshortening compensation for 3/4 stances
    if yaw_deg > 6.0:
        occlusion_flags.append("angled_stance")
        yaw_rad = math.radians(min(45.0, yaw_deg))
        comp = _clamp(1.0 / max(0.75, math.cos(yaw_rad)), 0.88, 1.18)
        for name in ("shoulder", "chest", "waist", "hip"):
            if norm_widths.get(name, 0.0) > 0.0:
                norm_widths[name] = norm_widths[name] * comp

    # Guard against arm/open-outerwear silhouette artifacts inflating waist above hip width
    if norm_widths.get("hip", 0.0) > 0.05:
        waist_cap_mul = 1.06 if gender == "male" else 0.96
        if norm_widths.get("waist", 0.0) > norm_widths["hip"] * waist_cap_mul:
            norm_widths["waist"] = norm_widths["hip"] * (0.94 if gender == "male" else 0.84)

    pose_quality = {
        "front_yaw_deg": round(float(yaw_deg), 1),
        "arm_pose": arm_pose,
        "occlusion_flags": occlusion_flags,
    }
    return norm_widths, pose_quality


def _widths(person: np.ndarray, y0: int, y1: int, levels: Dict[str, float]) -> Dict[str, float]:
    ph = max(1, y1 - y0)
    band = max(1, int(ph * 0.015))
    center_x = _torso_center_x(person, y0, y1)
    out: Dict[str, float] = {}
    for name in ("shoulder", "chest", "waist", "hip"):
        y = int(round(levels[name]))
        out[name] = _torso_width(person, y, band, center_x) / float(ph)
    out["thigh"] = _thigh_width(person, int(round(levels["thigh"])), band, search=max(band, int(ph * 0.14))) / float(ph)
    out["inseam_frac"] = _clamp((levels["ankle"] - levels["hip"]) / float(ph) * 1.02, 0.36, 0.52)
    return out


def _levels_from(y0: int, y1: int, kpts: Optional[Dict[str, float]]) -> Dict[str, float]:
    ph = max(1, y1 - y0)
    levels = {name: y0 + frac * ph for name, frac in _LEVELS.items()}
    if not kpts:
        return levels
    for name in levels:
        if name in kpts and y0 - 8 <= kpts[name] <= y1 + 8:
            levels[name] = kpts[name]
    return levels


def _refine_levels(
    person: np.ndarray,
    face: Optional[np.ndarray],
    y0: int,
    y1: int,
    levels: Dict[str, float],
    have_kpts: bool,
) -> Dict[str, float]:
    if have_kpts:
        return levels
    ph = max(1, y1 - y0)
    start = y0 + int(ph * 0.12)
    if face is not None and int((face > 0).sum()) > 0:
        rows = np.flatnonzero((face > 0).any(axis=1))
        if rows.size:
            start = min(y1 - 2, int(rows.max()) + 1)
    end = max(start + 1, min(person.shape[0], y0 + int(ph * 0.42)))
    best_y, best_w = start, -1.0
    for y in range(start, end):
        cols = np.flatnonzero(person[y] > 0)
        width = float(cols[-1] - cols[0]) if cols.size >= 2 else 0.0
        if width > best_w:
            best_w, best_y = width, y
    refined = dict(levels)
    refined["shoulder"] = float(best_y)
    hip = refined["hip"]
    if hip <= best_y + 4:
        hip = float(y0 + ph * _LEVELS["hip"])
        refined["hip"] = hip
    span = max(4.0, hip - best_y)
    refined["chest"] = best_y + 0.32 * span
    refined["waist"] = best_y + 0.68 * span
    ankle = refined["ankle"]
    refined["thigh"] = min(float(y1 - 1), hip + 0.28 * max(4.0, ankle - hip))
    return refined


def _depth_ratio(front: Dict[str, float], side: Optional[Dict[str, float]]) -> Optional[float]:
    if not side:
        return None
    fw = front.get("chest") or 0.0
    sw = side.get("chest") or 0.0
    if fw < 0.04 or sw < 0.04:
        return None
    ratio = sw / fw
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    # A second front photo is about as wide as the first. A real profile is narrower.
    if ratio > 0.88:
        return None
    return float(_clamp(ratio, 0.40, 0.85))


def _photo_cm(widths: Dict[str, float], depth: Optional[float], height: float) -> Dict[str, float]:
    chest_d = depth if depth is not None else 0.70
    waist_d = depth if depth is not None else 0.75
    hip_d = depth if depth is not None else 0.70

    def circ(width_ratio: float, depth_ratio: float) -> float:
        width_cm = width_ratio * height
        return math.pi * (width_cm + width_cm * depth_ratio) * 0.5 * 0.92

    out = {
        "chest_cm": circ(widths.get("chest", 0.0), chest_d),
        "waist_cm": circ(widths.get("waist", 0.0), waist_d),
        "hip_cm": circ(widths.get("hip", 0.0), hip_d),
        "thigh_cm": math.pi * widths.get("thigh", 0.0) * height * 0.90,
        "inseam_cm": widths.get("inseam_frac", 0.45) * height,
        "inseam_frac": widths.get("inseam_frac", 0.45),
    }
    sh_w = float(widths.get("shoulder", 0.0) or 0.0)
    if sh_w > 0.06:
        out["shoulder_cm"] = sh_w * height * 0.90
    if depth is not None:
        out["depth_ratio"] = float(depth)
    return out


def _blend(prior: float, estimate: float, alpha: float, max_delta: float = 0.5) -> float:
    if alpha <= 0 or not math.isfinite(estimate) or estimate <= 0:
        return prior
    estimate = min(prior * (1.0 + max_delta), max(prior * (1.0 - max_delta), estimate))
    return (1.0 - alpha) * prior + alpha * estimate


def _fuse(
    base: Dict[str, float],
    photo: Dict[str, float],
    alpha: float,
    supplied_keys: Optional[set[str]] = None,
) -> Dict[str, float]:
    out = {"height_cm": round(float(base["height_cm"]), 1)}
    for key in MEAS_KEYS[1:]:
        is_supplied = supplied_keys is not None and key in supplied_keys
        max_delta = 0.04 if is_supplied else 0.5
        val = _blend(float(base[key]), float(photo.get(key, 0.0)), alpha, max_delta=max_delta)
        lo, hi = _CM_BOUNDS[key]
        out[key] = round(_clamp(val, lo, hi), 1)
    return out


def _dev(value: float, ref: float, gain: float) -> float:
    if ref <= 1e-6 or not math.isfinite(value) or value <= 0:
        return 0.0
    return _clamp((value / ref - 1.0) * gain, -1.0, 1.0)


def _mix(left: float, right: Optional[float]) -> float:
    if right is None:
        return _clamp(left, -1.0, 1.0)
    return _clamp(0.5 * left + 0.5 * right, -1.0, 1.0)


def _body_morphs(
    meas: Dict[str, float],
    gender: str,
    widths: Optional[Dict[str, float]],
    depth: Optional[float],
    coupled: Optional[Any] = None,
) -> Dict[str, float]:
    height = max(1.0, float(meas["height_cm"]))
    norms = _NORMS[gender]
    scale = height / 170.0
    cm = {
        "waist": _dev(meas["waist_cm"], norms["waist_cm"] * scale, 2.2),
        "hip": _dev(meas["hip_cm"], norms["hip_cm"] * scale, 2.2),
        "chest": _dev(meas["chest_cm"], norms["chest_cm"] * scale, 2.2),
        "thigh": _dev(meas["thigh_cm"], norms["thigh_cm"] * scale, 2.2),
    }
    wd: Dict[str, Optional[float]] = {name: None for name in _WIDTH_REF}
    if widths:
        for name, ref in _WIDTH_REF.items():
            measured = float(widths.get(name, 0.0) or 0.0)
            wd[name] = None if measured < 0.03 else _dev(measured, ref, 2.6)
    # Coupled anthropometry governs waist/hip/thigh/shoulder when silhouette was declothed
    if coupled is not None:
        waist_ratio = _clamp(0.75 * cm["waist"] + 0.25 * (wd["waist"] if wd["waist"] is not None else cm["waist"]), -1.0, 1.0)
        hip_ratio = _clamp(0.75 * cm["hip"] + 0.25 * (wd["hip"] if wd["hip"] is not None else cm["hip"]), -1.0, 1.0)
        chest_ratio = _clamp(0.75 * cm["chest"] + 0.25 * (wd["chest"] if wd["chest"] is not None else cm["chest"]), -1.0, 1.0)
        thigh_ratio = _clamp(0.80 * cm["thigh"] + 0.20 * (wd["thigh"] if wd["thigh"] is not None else cm["thigh"]), -1.0, 1.0)
        shr_ref = 1.24 if gender == "male" else 1.00
        shoulder_ratio = _clamp((float(coupled.shr) / shr_ref - 1.0) * 2.4, -1.0, 1.0)
        belly = _clamp(waist_ratio - 0.35 * hip_ratio + (float(coupled.fat_score) - 0.30) * 0.45, -1.0, 1.0)
        weight = _clamp(0.42 * waist_ratio + 0.33 * hip_ratio + 0.25 * chest_ratio, -1.0, 1.0)
        muscle = _clamp((float(coupled.muscle_score) - 0.40) * 1.4 + 0.35 * shoulder_ratio, -1.0, 1.0)
    else:
        waist_ratio = _mix(cm["waist"], wd["waist"])
        hip_ratio = _mix(cm["hip"], wd["hip"])
        chest_ratio = _mix(cm["chest"], wd["chest"])
        thigh_ratio = _mix(cm["thigh"], wd["thigh"])
        shoulder_ratio = _clamp(wd["shoulder"] or 0.0, -1.0, 1.0)
        belly = _clamp(waist_ratio - 0.35 * hip_ratio, -1.0, 1.0)
        weight = _clamp(0.42 * waist_ratio + 0.33 * hip_ratio + 0.25 * chest_ratio, -1.0, 1.0)
        muscle = _clamp(0.65 * shoulder_ratio + 0.35 * thigh_ratio - 0.35 * belly, -1.0, 1.0)
    if depth is not None:
        belly = _clamp(belly + (depth - 0.72) * 1.4, -1.0, 1.0)
    proportions = _clamp((float(meas["inseam_cm"]) / height - 0.45) / 0.05, -1.0, 1.0)
    morphs = {
        "weight": weight,
        "muscle": muscle,
        "proportions": proportions,
        "waist_ratio": waist_ratio,
        "hip_ratio": hip_ratio,
        "chest_ratio": chest_ratio,
        "shoulder_ratio": shoulder_ratio,
        "belly": belly,
        "thigh_ratio": thigh_ratio,
    }
    return {key: round(_clamp(morphs[key], -1.0, 1.0), 4) for key in BODY_KEYS}


_HAIR_PALETTE = (
    "#1b1817",  # black
    "#2b1d0e",  # dark brown
    "#4f3727",  # brown
    "#7b583d",  # light brown
    "#c8a774",  # blonde
    "#783320",  # auburn
    "#8c8b89",  # grey
    "#dedbd5",  # white
)


def _hex_to_cie_lab(hex_color: str) -> np.ndarray:
    text = str(hex_color or "").strip().lstrip("#")
    r = int(text[0:2], 16) / 255.0
    g = int(text[2:4], 16) / 255.0
    b = int(text[4:6], 16) / 255.0
    bgr = np.array([[[b, g, r]]], dtype=np.float32)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0]


_HAIR_PALETTE_LAB = tuple((hex_val, _hex_to_cie_lab(hex_val)) for hex_val in _HAIR_PALETTE)


def _snap_hair_hex(hex_color: str) -> str:
    """Keep continuous natural hair color in signed float32 CIE LAB while rejecting green/cyan/blue sky bleed."""
    try:
        lab = _hex_to_cie_lab(hex_color)
    except Exception:
        return _DEFAULT_COLORS["hair"]
    # _hex_to_cie_lab uses float32 BGR -> true signed CIE LAB: L* in [0,100], a* in [-127,127], b* in [-127,127]
    l_val, a_val, b_val = float(lab[0]), float(lab[1]), float(lab[2])
    # Only reject clearly non-hair cool green/cyan/blue outliers (never ginger/red/blonde/brown!)
    if a_val < -10.0 or b_val < -14.0:
        best_hex = _DEFAULT_COLORS["hair"]
        best_de = 1e9
        for cand_hex, cand_lab in _HAIR_PALETTE_LAB:
            de = float(np.linalg.norm(lab - cand_lab))
            if de < best_de:
                best_de = de
                best_hex = cand_hex
        return best_hex if best_de <= 32.0 else _DEFAULT_COLORS["hair"]
    # Keep full natural human hair gamut: jet black -> platinum/grey, including vivid copper/ginger red & golden blonde
    l_clamped = _clamp(l_val, 4.0, 90.0)
    a_clamped = _clamp(a_val, -4.0, 48.0)
    b_clamped = _clamp(b_val, -6.0, 62.0)
    lab_f32 = np.array([[[l_clamped, a_clamped, b_clamped]]], dtype=np.float32)
    bgr_f32 = np.clip(cv2.cvtColor(lab_f32, cv2.COLOR_LAB2BGR)[0, 0], 0.0, 1.0)
    bgr_u8 = np.round(bgr_f32 * 255.0).astype(np.uint8)
    return _bgr_hex(bgr_u8)


def _mask_hex(
    lab: np.ndarray,
    mask: Optional[np.ndarray],
    fallback: str,
    l_min: int = 45,
    l_max: int = 215,
    pick: str = "median",
) -> str:
    if mask is None or lab.shape[:2] != mask.shape[:2]:
        return fallback
    sel = mask > 0
    if int(sel.sum()) < 12:
        return fallback
    pix = lab[sel]
    ell = pix[:, 0].astype(np.int16)
    keep = (ell >= l_min) & (ell <= l_max)
    if int(keep.sum()) < 8:
        keep = (ell >= min(18, l_min)) & (ell <= max(245, l_max))
    if int(keep.sum()) < 5:
        return fallback
    chosen = pix[keep]
    if pick == "dark":
        order = np.argsort(chosen[:, 0])
        chosen = chosen[order[: max(5, len(order) // 3)]]
    med = np.median(chosen, axis=0).astype(np.uint8)
    bgr = cv2.cvtColor(med.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
    return _bgr_hex(bgr)


def _colors(img: np.ndarray, masks: Dict[str, np.ndarray], eye_pts: Optional[list[np.ndarray]]) -> Dict[str, str]:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hair_mask = masks.get("hair")
    if hair_mask is not None:
        erode_iters = 1 if int((hair_mask > 0).sum()) < 400 else 2
        hair_mask = cv2.erode(hair_mask, np.ones((3, 3), np.uint8), iterations=erode_iters)
    hair_pick = "dark"
    if hair_mask is not None and int((hair_mask > 0).sum()) >= 12:
        hp = lab[hair_mask > 0].astype(np.float32)
        a_med = float(np.median(hp[:, 1])) - 128.0
        b_med = float(np.median(hp[:, 2])) - 128.0
        chroma_ab = math.hypot(a_med, b_med)
        if chroma_ab >= 8.0 and a_med >= 2.0 and b_med >= 6.0:
            hair_pick = "median"
    raw_hair = _mask_hex(lab, hair_mask, _DEFAULT_COLORS["hair"], l_min=10, l_max=225, pick=hair_pick)
    colors = {
        "hair": _snap_hair_hex(raw_hair),
        "skin": _mask_hex(lab, masks.get("face"), _DEFAULT_COLORS["skin"]),
        "top": _mask_hex(lab, masks.get("upper_clothes"), _DEFAULT_COLORS["top"]),
        "bottom": _mask_hex(lab, masks.get("lower_clothes"), _DEFAULT_COLORS["bottom"]),
        "footwear": _mask_hex(lab, masks.get("shoes"), _DEFAULT_COLORS["footwear"]),
        "eye": _DEFAULT_COLORS["eye"],
    }
    if not eye_pts:
        return _correct_short_hair(colors, hair_mask, masks.get("face"))
    height, width = lab.shape[:2]
    samples = []
    for pt in eye_pts:
        x, y = int(pt[0]), int(pt[1])
        x0, x1 = max(0, x - 2), min(width, x + 3)
        y0, y1 = max(0, y - 2), min(height, y + 3)
        patch = lab[y0:y1, x0:x1].reshape(-1, 3)
        if patch.size:
            samples.append(patch)
    if not samples:
        return _correct_short_hair(colors, hair_mask, masks.get("face"))
    pix = np.concatenate(samples, axis=0)
    ell = pix[:, 0].astype(np.int16)
    keep = (ell >= 25) & (ell <= 170)
    if int(keep.sum()) < 3:
        return _correct_short_hair(colors, hair_mask, masks.get("face"))
    med = np.median(pix[keep], axis=0).astype(np.uint8)
    eye = _bgr_hex(cv2.cvtColor(med.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0])
    if _hex_distance(eye, colors["skin"]) < 22.0:
        return _correct_short_hair(colors, hair_mask, masks.get("face"))
    colors["eye"] = eye
    return _correct_short_hair(colors, hair_mask, masks.get("face"))


def _hex_luma(hex_color: str) -> float:
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return 0.0
    r, g, b = int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _darken_hex(hex_color: str, factor: float) -> str:
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return _DEFAULT_COLORS["hair"]
    vals = [max(0, min(255, int(int(text[i : i + 2], 16) * factor))) for i in (0, 2, 4)]
    return f"#{vals[0]:02x}{vals[1]:02x}{vals[2]:02x}"


def _correct_short_hair(colors: Dict[str, str], hair_mask: Optional[np.ndarray], face_mask: Optional[np.ndarray]) -> Dict[str, str]:
    # A buzz/short crop mask often picks up gray sky/stone. Clamp neutral washed-out short hair to natural dark hair.
    if hair_mask is None or face_mask is None:
        return colors
    hair_n = int((hair_mask > 0).sum())
    face_n = int((face_mask > 0).sum())
    if face_n < 40 or hair_n <= 0:
        return colors
    h_hex = str(colors.get("hair") or _DEFAULT_COLORS["hair"]).lstrip("#")
    if len(h_hex) == 6 and hair_n <= face_n * 0.85:
        r, g, b = int(h_hex[0:2], 16), int(h_hex[2:4], 16), int(h_hex[4:6], 16)
        if abs(r - g) < 12 and abs(g - b) < 12 and _hex_luma(colors["hair"]) > 56.0:
            dark_h = _snap_hair_hex(_darken_hex(colors["skin"], 0.28))
            while _hex_luma(dark_h) > 42.0:
                dark_h = _darken_hex(dark_h, 0.78)
            colors["hair"] = dark_h
            return colors
    if hair_n > face_n * 0.45:
        return colors
    if _hex_luma(colors["hair"]) < _hex_luma(colors["skin"]) - 8.0:
        return colors
    colors["hair"] = _snap_hair_hex(_darken_hex(colors["skin"], 0.42))
    return colors


def _hex_distance(a: str, b: str) -> float:
    def rgb(h: str) -> np.ndarray:
        return np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], np.float32)

    try:
        return float(np.linalg.norm(rgb(a) - rgb(b)))
    except Exception:
        return 0.0


def _hair_style(img: np.ndarray, mask: np.ndarray) -> str:
    ys, xs = np.where(mask > 0)
    if ys.size < 30:
        return "straight"
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    m = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if crop.size == 0:
        return "straight"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small_w = 96
    small_h = max(8, int(gray.shape[0] * (small_w / max(1, gray.shape[1]))))
    gray_s = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(m, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    lap = np.abs(cv2.Laplacian(gray_s, cv2.CV_32F))
    vals = lap[m_s > 0]
    if vals.size < 10:
        return "straight"
    score = float(np.median(vals))
    if score >= 15.5:
        return "curly"
    if score >= 5.5:
        return "wavy"
    return "straight"


def _classify_hair(
    img: np.ndarray,
    masks: Dict[str, np.ndarray],
    y0: int,
    y1: int,
    gender: str,
    shoulder_y: Optional[float] = None,
) -> str:
    default = "short_crop" if gender == "male" else "shoulder_straight"
    hair = masks.get("hair")
    if hair is None or int((hair > 0).sum()) < 40:
        return default
    ys, xs = np.where(hair > 0)
    ph = max(1, y1 - y0)
    hair_top = float(ys.min())
    hair_bot = float(ys.max())
    hair_w = float(xs.max() - xs.min() + 1)
    hair_h = float(hair_bot - hair_top + 1)
    bot_n = (hair_bot - y0) / ph
    top_n = (hair_top - y0) / ph
    height_n = bot_n - top_n
    width_n = hair_w / ph

    # Head-relative metrics (far more invariant to full-body framing than raw bot_n)
    face_m = masks.get("face")
    has_face = face_m is not None and int((face_m > 0).sum()) >= 20
    face_h = face_w = crown_rise = bot_below_chin = 0.0
    hair_over_forehead = 0.0
    if has_face:
        fys, fxs = np.where(face_m > 0)
        face_top = float(fys.min())
        face_bot = float(fys.max())
        face_l = float(fxs.min())
        face_r = float(fxs.max())
        face_h = max(8.0, face_bot - face_top + 1.0)
        face_w = max(8.0, face_r - face_l + 1.0)
        crown_rise = max(0.0, face_top - hair_top)
        bot_below_chin = hair_bot - face_bot
        # Check whether hair hangs into upper forehead (bangs / textured fringe)
        fh0 = max(0, int(face_top))
        fh1 = min(hair.shape[0], int(face_top + 0.28 * face_h))
        fx0 = max(0, int(face_l + 0.18 * face_w))
        fx1 = min(hair.shape[1], int(face_r - 0.18 * face_w))
        if fh1 > fh0 and fx1 > fx0:
            roi_h = hair[fh0:fh1, fx0:fx1] > 0
            hair_over_forehead = float(roi_h.mean())

    style = _hair_style(img, hair)
    shoulder_n: Optional[float] = None
    reaches_shoulder = False
    if shoulder_y is not None:
        shoulder_n = (float(shoulder_y) - y0) / ph
        reaches_shoulder = shoulder_n > 0.05 and bot_n + 0.015 >= shoulder_n

    # 1. Afro / Big Coily Volume (high crown rise + wide halo beyond temples, ending around chin/neck)
    if (
        has_face
        and hair_w >= 1.52 * face_w
        and crown_rise >= 0.30 * face_h
        and bot_below_chin <= 0.55 * face_h
        and not reaches_shoulder
    ):
        return "afro_4c_hightop" if gender == "male" else "afro"

    # 2. Male Hair Classification (buzz -> long -> curly mop -> fringe -> medium crop -> side-part -> wavy fade)
    if gender == "male":
        if has_face and hair_h <= 0.36 * face_h and hair_w <= 1.08 * face_w and bot_below_chin <= -0.55 * face_h:
            return "buzz"
        if bot_n < 0.055 and height_n < 0.048 and width_n < 0.13:
            return "buzz"
        if (
            style != "curly"
            and has_face
            and crown_rise <= 0.12 * face_h
            and hair_h <= 0.50 * face_h
            and bot_below_chin <= -0.52 * face_h
            and hair_w <= 1.12 * face_w
        ):
            return "buzz"
        if style != "curly" and bot_n < 0.068 and height_n < 0.052 and width_n < 0.135:
            return "buzz"
        # Long male hair actually reaching neck/shoulders (not short/medium curly mops)
        is_long_male = (
            reaches_shoulder
            or (has_face and bot_below_chin >= 0.35 * face_h)
            or bot_n >= 0.195
        )
        if is_long_male:
            if style == "curly":
                return "long_curly"
            if style == "wavy":
                return "shaggy"
            return "shoulder_straight"
        # Voluminous curly/mop male hair (3B/3C) before bangs/fringe check
        if has_face and (
            (hair_w >= 1.48 * face_w and hair_h >= 0.72 * face_h)
            or (style == "curly" and hair_w >= 1.30 * face_w and crown_rise >= 0.20 * face_h)
        ):
            return "short_curly_3b"
        # Short male hair with bangs/fringe over upper forehead (e.g. straight textured fringe)
        if has_face and hair_over_forehead >= 0.12:
            return "textured_fringe_1a"
        # Medium-full swept-back wavy hair
        if has_face and hair_w >= 1.18 * face_w and hair_h >= 0.56 * face_h:
            return "short_crop"
        # Neat classic side-part
        if has_face and crown_rise >= 0.22 * face_h and hair_w <= 1.18 * face_w:
            return "side_part_1b"
        if style in ("wavy", "curly"):
            return "short_fade_wavy_2b"
        return "short_crop"

    # 3. Female Updos (high bun / bun / ponytail)
    tight_crown_updo = (
        has_face
        and hair_w <= 1.18 * face_w
        and bot_below_chin <= -0.35 * face_h
        and bot_n < 0.105
        and height_n < 0.105
    )
    if (bot_n < 0.095 and height_n < 0.075 and width_n < 0.17) or tight_crown_updo:
        if has_face and crown_rise >= 0.22 * face_h:
            return "high_bun_1b"
        return "bun"
    mid = int((ys.min() + ys.max()) / 2)
    upper = xs[ys <= mid]
    lower = xs[ys > mid]
    if upper.size > 20 and lower.size > 20 and bot_n > 0.22:
        if (lower.max() - lower.min()) < 0.45 * max(1, upper.max() - upper.min()):
            return "ponytail"

    has_bangs = has_face and hair_over_forehead >= 0.15

    # 4. Female Long Hair (chest / below-shoulder length: ~0.23+ of full body height or >= 1.15x face_h below chin)
    long_thresh = max(0.24, (shoulder_n + 0.055) if (shoulder_n and shoulder_n > 0.08) else 0.24)
    if bot_n >= long_thresh or (has_face and bot_below_chin >= 1.15 * face_h):
        if has_bangs and style == "straight":
            return "long_bangs"
        return {"curly": "long_wavy", "wavy": "long_wavy"}.get(style, "long_straight")

    # 5. Female Shoulder-Length Hair (collarbone/shoulder zone)
    if reaches_shoulder or (has_face and bot_below_chin >= 0.32 * face_h) or bot_n >= 0.185:
        if style in ("wavy", "curly"):
            return "layered_shoulder_waves_2c"
        return "shoulder_bangs" if has_bangs else "shoulder_straight"

    # 6. Female Short / Chin-Length Bob
    if bot_n < 0.060 and height_n < 0.050:
        return "buzz"
    if has_bangs:
        return "blunt_bob_bangs_1a"
    return "curled_bob" if style in ("wavy", "curly") else "bob"


def _width_at(mask: np.ndarray, y: int) -> float:
    return _row_width(mask, y, 2)


def _classify_top(img: np.ndarray, masks: Dict[str, np.ndarray], y0: int, y1: int) -> str:
    clothes = masks.get("upper_clothes")
    if clothes is None or int((clothes > 0).sum()) < 40:
        return "tshirt_fitted"
    person = masks["person"]
    ph = max(1, y1 - y0)
    ys = np.flatnonzero(clothes.any(axis=1))
    if ys.size == 0:
        return "tshirt_fitted"
    face = masks.get("face")
    face_bottom = y0
    if face is not None and int((face > 0).sum()):
        face_rows = np.flatnonzero((face > 0).any(axis=1))
        if face_rows.size:
            face_bottom = int(face_rows.max())
    torso_0 = min(person.shape[0] - 1, face_bottom + 1)
    torso_1 = min(person.shape[0], max(torso_0 + 1, y0 + int(ph * 0.46)))
    shoulder_w = 1.0
    for y in range(torso_0, torso_1):
        shoulder_w = max(shoulder_w, _width_at(person, y))
    elbow_y = int(min(y1 - 1, torso_0 + ph * 0.16))
    clothes_w = max(1.0, _width_at(clothes, int(np.median(ys))))
    shirt_h = max(1, int(ys.max() - ys.min()))
    upper_y0 = int(ys.min() + max(2, shirt_h * 0.14))
    upper_y1 = int(ys.min() + max(4, shirt_h * 0.30))
    top_w = max([1.0] + [_width_at(clothes, y) for y in range(upper_y0, upper_y1 + 1, 2)])
    loose = clothes_w / shoulder_w
    arms = masks.get("arms")
    clothes_px = max(1, int((clothes > 0).sum()))
    arm_px = int((arms[torso_0:] > 0).sum()) if arms is not None else 0
    upper_arm_px = int((arms[upper_y0 : min(person.shape[0], upper_y1 + max(4, int(shirt_h * 0.12)))] > 0).sum()) if arms is not None else 0
    side_clothes = _width_at(clothes, elbow_y) / shoulder_w
    long_sleeve = arm_px < 0.08 * clothes_px and side_clothes > 0.82
    has_placket = _has_placket(img, clothes)
    tank = top_w < shoulder_w * 0.60 and not long_sleeve and upper_arm_px > 0.03 * clothes_px
    bot_n = (float(ys.max()) - y0) / ph
    if long_sleeve and loose > 1.06 and bot_n > 0.40:
        return "hoodie_sweater"
    if has_placket and (long_sleeve or arm_px < 0.45 * clothes_px) and not tank:
        return "button_shirt"
    if long_sleeve:
        return "longsleeve_tee"
    if tank:
        return "tank_top"
    if loose > 1.08:
        return "tshirt_relaxed"
    return "tshirt_fitted"


def _has_placket(img: np.ndarray, mask: np.ndarray, ratio: float = 1.35) -> bool:
    ys, xs = np.where(mask > 0)
    if ys.size < 40:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    x0, x1 = int(xs.min()), int(xs.max())
    span = max(1, x1 - x0)
    mid0, mid1 = x0 + int(span * 0.46), x0 + int(span * 0.54)
    sel = mask > 0
    center = sel.copy()
    center[:, :mid0] = False
    center[:, mid1:] = False
    sides = sel & ~center
    if int(center.sum()) < 10 or int(sides.sum()) < 10:
        return False
    return float(np.median(edges[center])) > float(np.median(edges[sides])) * ratio


def _has_structured_collar(img: np.ndarray, mask: np.ndarray, face_bottom: int) -> bool:
    ys, xs = np.where(mask > 0)
    if ys.size < 80:
        return False
    y_top = int(ys.min())
    shirt_h = max(8, int(ys.max() - ys.min()))
    y0 = max(0, min(y_top, int(face_bottom)))
    y1 = min(img.shape[0], y_top + max(6, int(shirt_h * 0.16)))
    x0, x1 = int(xs.min()), int(xs.max())
    if y1 <= y0 + 3 or x1 <= x0 + 10:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sob_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mband = mask[y0:y1, x0:x1] > 0
    chest_y0 = y1
    chest_y1 = min(img.shape[0], y1 + max(8, int(shirt_h * 0.25)))
    chest = mask[chest_y0:chest_y1, x0:x1] > 0
    if int(mband.sum()) < 20 or int(chest.sum()) < 20:
        return False
    return float(np.median(sob_y[y0:y1, x0:x1][mband])) > float(np.median(sob_y[chest_y0:chest_y1, x0:x1][chest])) * 1.22


def _bare_midriff_visible(img: np.ndarray, masks: Dict[str, np.ndarray]) -> bool:
    upper = masks.get("upper_clothes")
    lower = masks.get("lower_clothes")
    if lower is None:
        lower = masks.get("pants") if masks.get("pants") is not None else masks.get("skirt")
    if upper is None or lower is None or img.ndim != 3:
        return False
    u_rows = np.flatnonzero((upper > 0).any(axis=1))
    l_rows = np.flatnonzero((lower > 0).any(axis=1))
    if u_rows.size == 0 or l_rows.size == 0:
        return False
    gap0, gap1 = int(u_rows.max()) + 1, int(l_rows.min())
    if gap1 - gap0 < 6:
        return False
    face = masks.get("face")
    if face is None or int((face > 0).sum()) < 30:
        return False
    skin = np.median(img[face > 0], axis=0).astype(np.float32)
    band = img[gap0:gap1].astype(np.float32)
    dist = np.linalg.norm(band - skin[None, None, :], axis=2)
    clothes = (upper[gap0:gap1] > 0) | (lower[gap0:gap1] > 0)
    skin_px = (dist < 38.0) & ~clothes
    return int(skin_px.sum()) > 40 and float(skin_px.mean()) > 0.08


def _shoe_shows_bare_skin(img: np.ndarray, shoes_m: np.ndarray | None, face_m: np.ndarray | None) -> bool:
    if shoes_m is None or face_m is None or int((shoes_m > 0).sum()) < 16 or int((face_m > 0).sum()) < 20:
        return False
    ys, xs = np.where(shoes_m > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    span = max(4, y1 - y0)
    # Toe/instep opening sits in the lower half of the shoe. The top band is the ankle, where leg skin always shows.
    y_toe0 = min(img.shape[0] - 1, y0 + int(span * 0.40))
    y_toe1 = min(img.shape[0], y0 + int(span * 0.85))
    region = img[y_toe0:y_toe1, x0:x1].astype(np.float32)
    shoe_r = shoes_m[y_toe0:y_toe1, x0:x1] > 0
    skin = np.median(img[face_m > 0], axis=0).astype(np.float32)
    dist = np.linalg.norm(region - skin[None, None, :], axis=2)
    bare = (dist < 36.0) & ~shoe_r
    return int(bare.sum()) > 12 and float(bare.mean()) > 0.04


def _classify_bottom(masks: Dict[str, np.ndarray], y0: int, y1: int) -> str:
    clothes = masks.get("lower_clothes")
    person = masks["person"]
    mask = clothes if clothes is not None and int((clothes > 0).sum()) >= 40 else person
    ph = max(1, y1 - y0)
    thigh_w = _width_at(mask, int(y0 + ph * 0.66))
    ankle_w = _width_at(mask, int(y0 + ph * 0.90))
    if thigh_w < 2.0:
        return "straight"
    ratio = ankle_w / thigh_w
    hip_w = max(1.0, _width_at(person, int(y0 + ph * 0.53)))
    if thigh_w > hip_w * 1.15 and ratio >= 0.95:
        return "wide"
    if ratio < 0.72:
        return "skinny"
    if ratio < 0.84:
        return "slim"
    if ratio < 1.06:
        return "straight"
    if ratio < 1.22:
        return "bootcut"
    if ratio < 1.45:
        return "relaxed"
    return "wide"


def _pick(value: str, options: tuple[str, ...], default: str) -> str:
    value = _BOTTOM_ALIASES.get(value, value)
    return value if value in options else default


def _cascade() -> Any:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _FACE_CASCADE = cv2.CascadeClassifier(path)
    return _FACE_CASCADE


def _haar_box(img: np.ndarray, y0: int, y1: int) -> Optional[tuple[int, int, int, int]]:
    try:
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        cas = _cascade()
        if cas is None or cas.empty():
            return None
        rects = cas.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    except Exception:
        return None
    if rects is None or len(rects) == 0:
        return None
    ph = max(1, y1 - y0)
    limit = y0 + ph * 0.28
    max_side = max(48, int(ph * 0.24))
    candidates = [r for r in rects if int(r[1]) < limit and int(r[2]) <= max_side and int(r[3]) <= max_side]
    if not candidates:
        return None
    x, y, w, h = max(candidates, key=lambda r: int(r[2]) * int(r[3]))
    return int(x), int(y), int(w), int(h)


def _mask_box(mask: Optional[np.ndarray]) -> Optional[tuple[int, int, int, int]]:
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if xs.size < 80:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(8, x1 - x0)
    bh = min(max(8, y1 - y0), int(bw * 1.25))
    return x0, y0, bw, bh


def _face_box(img: np.ndarray, masks: Dict[str, np.ndarray], y0: int, y1: int) -> Optional[tuple[int, int, int, int]]:
    seg = _mask_box(masks.get("face"))
    haar = _haar_box(img, y0, y1)
    if haar is None:
        return seg
    if seg is None:
        return haar
    hx, hy, hw, hh = haar
    sx, sy, sw, sh = seg
    # Reject Haar detections (belts, necklaces, shirt prints) that do not overlap the segmented face
    cx, cy = hx + 0.5 * hw, hy + 0.5 * hh
    in_seg = (sx - 0.35 * sw <= cx <= sx + 1.35 * sw) and (sy - 0.35 * sh <= cy <= sy + 1.35 * sh)
    if in_seg and (hw * hh) <= 3.5 * max(1, sw * sh):
        return haar
    return seg


def _box_points(box: tuple[int, int, int, int]) -> Dict[str, np.ndarray]:
    x, y, w, h = box

    def p(fx: float, fy: float) -> np.ndarray:
        return np.array([x + w * fx, y + h * fy], np.float32)

    # Fractions match the morph reference ratios when the box is about 1.30 tall.
    return {
        "temple_l": p(0.08, 0.30),
        "temple_r": p(0.92, 0.30),
        "jaw_l": p(0.185, 0.72),
        "jaw_r": p(0.815, 0.72),
        "chin": p(0.50, 0.968),
        "cheek_l": p(0.122, 0.55),
        "cheek_r": p(0.878, 0.55),
        "brow": p(0.50, 0.14),
        "nose_top": p(0.50, 0.40),
        "nose_tip": p(0.50, 0.607),
        "nose_l": p(0.408, 0.58),
        "nose_r": p(0.592, 0.58),
        "eye_l": p(0.307, 0.40),
        "eye_r": p(0.693, 0.40),
        "lip_u": p(0.50, 0.728),
        "lip_l": p(0.50, 0.802),
    }


def _named_from_points(pts: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    n = len(pts)

    def xy(i: int) -> np.ndarray:
        return pts[i, :2].astype(np.float32)

    if n >= 468:
        return {
            "temple_l": xy(234),
            "temple_r": xy(454),
            "jaw_l": xy(172),
            "jaw_r": xy(397),
            "chin": xy(152),
            "cheek_l": xy(50),
            "cheek_r": xy(280),
            "brow": (xy(105) + xy(334)) * 0.5,
            "nose_top": xy(6),
            "nose_tip": xy(1),
            "nose_l": xy(98),
            "nose_r": xy(327),
            "eye_l": (xy(33) + xy(133)) * 0.5,
            "eye_r": (xy(263) + xy(362)) * 0.5,
            "lip_u": xy(13),
            "lip_l": xy(14),
        }
    if n >= 68:
        return {
            "temple_l": xy(0),
            "temple_r": xy(16),
            "jaw_l": xy(4),
            "jaw_r": xy(12),
            "chin": xy(8),
            "cheek_l": xy(2),
            "cheek_r": xy(14),
            "brow": (xy(19) + xy(24)) * 0.5,
            "nose_top": xy(27),
            "nose_tip": xy(33),
            "nose_l": xy(31),
            "nose_r": xy(35),
            "eye_l": (xy(36) + xy(39)) * 0.5,
            "eye_r": (xy(42) + xy(45)) * 0.5,
            "lip_u": xy(51),
            "lip_l": xy(57),
        }
    return None


_FACIAL_LANDMARK_INDICES = {
    "eye_l_out": 33,
    "eye_l_in": 133,
    "eye_l_top": 159,
    "eye_l_bot": 145,
    "eye_r_in": 362,
    "eye_r_out": 263,
    "eye_r_top": 386,
    "eye_r_bot": 374,
    "brow_l_out": 70,
    "brow_l_mid": 105,
    "brow_l_in": 107,
    "brow_r_in": 336,
    "brow_r_mid": 334,
    "brow_r_out": 300,
    "nose_bridge": 6,
    "nose_tip": 1,
    "nostril_l": 98,
    "nostril_r": 327,
    "subnasale": 2,
    "lip_l": 61,
    "lip_r": 291,
    "lip_top": 0,
    "lip_bot": 17,
    "chin": 152,
    "jaw_l": 172,
    "jaw_r": 397,
    "cheek_l": 50,
    "cheek_r": 280,
    "temple_l": 234,
    "temple_r": 454,
    "fore_m": 10,
}


def _delight_bgr(
    img_bgr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    strength: float = 0.55,
    sigma_frac: float = 0.14,
) -> np.ndarray:
    """Normalize low-frequency directional shadows/highlights while keeping fine skin/cloth detail."""
    if img_bgr is None or img_bgr.size == 0 or min(img_bgr.shape[:2]) < 16:
        return img_bgr
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    if mask is not None and mask.shape[:2] == (h, w) and int((mask > 0).sum()) >= 64:
        weight = (mask > 0).astype(np.float32)
    else:
        weight = np.ones((h, w), dtype=np.float32)
    sigma = max(10.0, float(max(h, w)) * float(sigma_frac))
    num = cv2.GaussianBlur(l_ch * weight, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigmaX=sigma, sigmaY=sigma)
    smooth_l = np.where(den > 1e-4, num / np.maximum(den, 1e-4), l_ch)
    fg_vals = l_ch[weight > 0.5]
    target_l = float(_clamp(float(np.median(fg_vals)) if fg_vals.size else 140.0, 65.0, 212.0))
    ratio = np.clip(target_l / np.maximum(smooth_l, 28.0), 0.65, 1.45)
    l_corr = np.clip(l_ch * (ratio ** strength), 0.0, 255.0)
    lab[:, :, 0] = l_corr
    return cv2.cvtColor(np.clip(lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _onnx_face_all(
    img: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray]]:
    if not _FACE_PATH.is_file():
        return None, None
    x, y, w, h = box
    pad_x, pad_y = int(w * 0.15), int(h * 0.15)
    height, width = img.shape[:2]
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return None, None
    pts = _run_points(_FACE_PATH, crop, ("minus_one_one", "unit"))
    if pts is None:
        return None, None
    shifted = pts.copy()
    shifted[:, 0] += x0
    shifted[:, 1] += y0
    return _named_from_points(shifted), shifted


def _onnx_face_points(img: np.ndarray, box: tuple[int, int, int, int]) -> Optional[Dict[str, np.ndarray]]:
    named, _ = _onnx_face_all(img, box)
    return named


def _sample_iris_hex(img: np.ndarray, pts: Optional[np.ndarray], skin_hex: str, fallback: str) -> str:
    if pts is None or len(pts) < 478:
        return fallback
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, w = img.shape[:2]
    samples = []
    for c_idx, rim_idxs in ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477))):
        cx, cy = float(pts[c_idx, 0]), float(pts[c_idx, 1])
        radii = [float(np.linalg.norm(pts[ri, :2] - pts[c_idx, :2])) for ri in rim_idxs]
        r_iris = float(np.mean(radii)) if radii else 0.0
        if r_iris < 1.5 or not (0 <= cx < w and 0 <= cy < h):
            continue
        x0, x1 = max(0, int(math.floor(cx - r_iris))), min(w, int(math.ceil(cx + r_iris + 1)))
        y0, y1 = max(0, int(math.floor(cy - r_iris))), min(h, int(math.ceil(cy + r_iris + 1)))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(xx - cx, yy - cy)
        ring = (dist >= 0.35 * r_iris) & (dist <= 0.85 * r_iris)
        if int(ring.sum()) >= 3:
            samples.append(lab[y0:y1, x0:x1][ring])
    if not samples:
        return fallback
    pix = np.concatenate(samples, axis=0)
    ell = pix[:, 0].astype(np.int16)
    keep = (ell >= 22) & (ell <= 172)
    if int(keep.sum()) < 3:
        return fallback
    med = np.median(pix[keep], axis=0).astype(np.uint8)
    eye_hex = _bgr_hex(cv2.cvtColor(med.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0])
    if _hex_distance(eye_hex, skin_hex) < 16.0:
        return fallback
    return eye_hex


def _brow_metrics(img: np.ndarray, pts: Optional[np.ndarray], gender: str) -> Dict[str, Any]:
    default_id = "eyebrow008" if gender == "male" else "eyebrow001"
    if pts is None or len(pts) < 468:
        return {"eyebrow_id": default_id, "thickness": 0.5, "arch": 0.5}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    face_h = max(12.0, float(np.linalg.norm(pts[152, :2] - pts[10, :2])))
    # Sample forehead baseline luminance just above eyebrows
    fh_y = int(_clamp(float((pts[105, 1] + pts[334, 1]) * 0.5 - 0.08 * face_h), 0, h - 1))
    fh_x = int(_clamp(float(pts[10, 0]), 0, w - 1))
    fh_l = float(np.median(gray[max(0, fh_y - 3) : min(h, fh_y + 4), max(0, fh_x - 6) : min(w, fh_x + 7)]))

    thick_scores = []
    for i0, i1, i2 in ((70, 105, 107), (336, 334, 300)):
        bx0 = int(_clamp(float(min(pts[i0, 0], pts[i2, 0])), 0, w - 1))
        bx1 = int(_clamp(float(max(pts[i0, 0], pts[i2, 0])) + 1, 0, w))
        by_mid = float(pts[i1, 1])
        pad_v = max(2, int(round(face_h * 0.045)))
        by0 = int(_clamp(by_mid - pad_v, 0, h - 1))
        by1 = int(_clamp(by_mid + pad_v + 1, 0, h))
        patch = gray[by0:by1, bx0:bx1]
        if patch.size >= 8:
            dark = patch < (fh_l - 18.0)
            thick_scores.append(float(dark.mean()))
    thickness = float(np.mean(thick_scores)) if thick_scores else 0.25
    # Measure true arch curvature above the inner-to-outer brow chord
    arch_l = float(0.5 * (pts[107, 1] + pts[70, 1]) - pts[105, 1]) / face_h
    arch_r = float(0.5 * (pts[336, 1] + pts[300, 1]) - pts[334, 1]) / face_h
    arch = _clamp(0.5 * (arch_l + arch_r) / 0.045, 0.0, 1.0)

    if gender == "male":
        if thickness > 0.56:
            brow_id = "eyebrow009"
        elif thickness > 0.42:
            brow_id = "eyebrow012"
        elif thickness < 0.14:
            brow_id = "eyebrow007"
        else:
            brow_id = "eyebrow008"
    else:
        if thickness < 0.12:
            brow_id = "eyebrow007"
        elif arch > 0.92 and thickness > 0.65:
            brow_id = "eyebrow005"
        elif thickness > 0.65:
            brow_id = "eyebrow002"
        else:
            brow_id = "eyebrow001"
    return {"eyebrow_id": brow_id, "thickness": round(_clamp(thickness * 2.0, 0.0, 1.0), 3), "arch": round(arch, 3)}


def _facial_hair_metrics(
    img: np.ndarray, pts: Optional[np.ndarray], gender: str, hair_hex: str
) -> Dict[str, Any]:
    """Classify 6 facial hair states: none, light_stubble, heavy_stubble, goatee, short_boxed_beard, full_beard."""
    if gender != "male" or pts is None or len(pts) < 468:
        return {
            "type": "none",
            "density": 0.0,
            "hex": hair_hex,
            "chin_score": 0.0,
            "cheek_score": 0.0,
            "mustache_score": 0.0,
        }
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    def patch_stats(cx: float, cy: float, rx: int, ry: int) -> tuple[float, float]:
        x0, x1 = max(0, int(cx) - rx), min(w, int(cx) + rx + 1)
        y0, y1 = max(0, int(cy) - ry), min(h, int(cy) + ry + 1)
        if x1 <= x0 or y1 <= y0:
            return 140.0, 0.0
        return float(np.median(lab[y0:y1, x0:x1, 0])), float(np.mean(lap[y0:y1, x0:x1]))

    face_w = max(8.0, float(np.linalg.norm(pts[234, :2] - pts[454, :2])))
    rx = max(3, int(face_w * 0.08))
    ry = max(2, int(face_w * 0.05))
    ref_l_1, ref_t_1 = patch_stats(float(pts[50, 0]), float(pts[50, 1]), rx, ry)
    ref_l_2, ref_t_2 = patch_stats(float(pts[280, 0]), float(pts[280, 1]), rx, ry)
    ref_l = 0.5 * (ref_l_1 + ref_l_2)
    ref_t = 0.5 * (ref_t_1 + ref_t_2)

    def zone_score(cx: float, cy: float, z_rx: int, z_ry: int) -> tuple[float, float, float]:
        zl, zt = patch_stats(cx, cy, z_rx, z_ry)
        dl = ref_l - zl
        dt = zt - ref_t
        sc = _clamp(0.65 * (dl / 46.0) + 0.35 * (max(0.0, dt) / 6.0), 0.0, 1.0)
        return sc, dl, dt

    chin_cx = float(pts[152, 0])
    chin_cy = float(0.55 * pts[152, 1] + 0.45 * pts[17, 1])
    chin_score, chin_dl, chin_dt = zone_score(chin_cx, chin_cy, rx, ry)
    chin_l = ref_l - chin_dl

    must_cx = float(0.5 * (pts[2, 0] + pts[0, 0]))
    must_cy = float(0.5 * (pts[2, 1] + pts[0, 1]))
    must_score, must_dl, _ = zone_score(must_cx, must_cy, max(2, int(rx * 0.8)), max(2, int(ry * 0.55)))

    jaw_l_pt = 0.6 * pts[172, :2] + 0.4 * pts[136, :2]
    jaw_r_pt = 0.6 * pts[397, :2] + 0.4 * pts[365, :2]
    jl_sc, jl_dl, _ = zone_score(float(jaw_l_pt[0]), float(jaw_l_pt[1]), max(2, int(rx * 0.7)), max(2, int(ry * 0.7)))
    jr_sc, jr_dl, _ = zone_score(float(jaw_r_pt[0]), float(jaw_r_pt[1]), max(2, int(rx * 0.7)), max(2, int(ry * 0.7)))
    jaw_score = 0.5 * (jl_sc + jr_sc)
    jaw_dl = 0.5 * (jl_dl + jr_dl)

    cheek_l_pt = 0.55 * pts[213, :2] + 0.45 * pts[136, :2]
    cheek_r_pt = 0.55 * pts[433, :2] + 0.45 * pts[365, :2]
    cl_sc, _, _ = zone_score(float(cheek_l_pt[0]), float(cheek_l_pt[1]), max(2, int(rx * 0.7)), max(2, int(ry * 0.7)))
    cr_sc, _, _ = zone_score(float(cheek_r_pt[0]), float(cheek_r_pt[1]), max(2, int(rx * 0.7)), max(2, int(ry * 0.7)))
    cheek_score = 0.5 * (cl_sc + cr_sc)

    overall = max(chin_score, 0.5 * (chin_score + jaw_score))
    none_res = {
        "type": "none",
        "density": 0.0,
        "hex": hair_hex,
        "chin_score": round(chin_score, 3),
        "cheek_score": round(cheek_score, 3),
        "mustache_score": round(must_score, 3),
    }
    if face_w < 85.0:
        # Full-body photos have tiny faces where jaw/lip shadows mimic beards; require overwhelming dark hair contrast.
        if chin_dl >= 36.0 and jaw_dl >= 28.0 and chin_l < 85.0:
            fh_type = "short_boxed_beard"
            density = _clamp(0.50 + overall * 0.35, 0.55, 0.82)
        elif chin_dl >= 28.0 and must_dl >= 20.0 and chin_l < 95.0:
            fh_type = "light_stubble"
            density = _clamp(overall * 0.85, 0.22, 0.38)
        else:
            return none_res
    elif chin_dl < 22.0 or overall < 0.34:
        return none_res
    elif chin_score >= 0.40 and must_score >= 0.32 and jaw_score < 0.24 and cheek_score < 0.22:
        fh_type = "goatee"
        density = _clamp(0.45 * chin_score + 0.35 * must_score + 0.2, 0.35, 0.85)
    elif overall < 0.44 and (chin_dl <= 26.0):
        fh_type = "light_stubble"
        density = _clamp(overall * 1.1, 0.22, 0.40)
    elif overall < 0.62 and (chin_dl <= 38.0):
        fh_type = "heavy_stubble"
        density = _clamp(0.35 + overall * 0.45, 0.38, 0.62)
    elif cheek_score >= 0.62 or (overall >= 0.78 and jaw_score >= 0.64):
        fh_type = "full_beard"
        density = _clamp(0.65 + overall * 0.30, 0.72, 0.96)
    else:
        fh_type = "short_boxed_beard"
        density = _clamp(0.50 + overall * 0.35, 0.55, 0.82)

    x0, x1 = max(0, int(chin_cx) - rx), min(w, int(chin_cx) + rx + 1)
    y0, y1 = max(0, int(chin_cy) - ry), min(h, int(chin_cy) + ry + 1)
    fh_hex = hair_hex
    if x1 > x0 and y1 > y0:
        patch_bgr = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        patch_l = lab[y0:y1, x0:x1, 0].reshape(-1)
        dark = patch_bgr[patch_l <= np.percentile(patch_l, 32)]
        dark_med = np.median(dark, axis=0) if dark.size else np.median(patch_bgr, axis=0)
        hair_bgr = np.array(_hex_to_bgr(hair_hex), dtype=np.float32)
        blended = np.clip(0.58 * dark_med + 0.42 * hair_bgr, 0, 255).astype(np.uint8)
        fh_hex = _snap_hair_hex(_bgr_hex(blended))
    return {
        "type": fh_type,
        "density": round(float(density), 3),
        "hex": fh_hex,
        "chin_score": round(chin_score, 3),
        "cheek_score": round(cheek_score, 3),
        "mustache_score": round(must_score, 3),
    }


def _eye_override(img: np.ndarray, box: tuple[int, int, int, int], named: Dict[str, np.ndarray]) -> None:
    try:
        path = cv2.data.haarcascades + "haarcascade_eye.xml"
        cas = cv2.CascadeClassifier(path)
        if cas.empty():
            return
        x, y, w, h = box
        roi = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        eyes = cas.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=3, minSize=(8, 8))
    except Exception:
        return
    if eyes is None or len(eyes) < 2:
        return
    centers = sorted(
        ((x + ex + ew / 2.0, y + ey + eh / 2.0) for ex, ey, ew, eh in eyes),
        key=lambda p: p[0],
    )
    named["eye_l"] = np.array(centers[0], np.float32)
    named["eye_r"] = np.array(centers[-1], np.float32)


def _face_named(img: np.ndarray, box: Optional[tuple[int, int, int, int]]) -> Optional[Dict[str, np.ndarray]]:
    if box is None:
        return None
    named = _onnx_face_points(img, box)
    if named is None:
        named = _box_points(box)
        _eye_override(img, box, named)
    return named


def _face_asymmetry_metrics(
    raw_pts: Optional[np.ndarray],
    head_pose: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Compute roll-compensated left-vs-right micro-asymmetry clamped to [-0.10, 0.10]."""
    zero = {
        "eye_tilt_delta": 0.0,
        "eye_height_delta": 0.0,
        "brow_arch_delta": 0.0,
        "mouth_corner_delta": 0.0,
        "nose_micro_offset": 0.0,
        "jaw_asym": 0.0,
    }
    if raw_pts is None or len(raw_pts) < 468:
        return zero
    pts = raw_pts[:, :2].astype(np.float32).copy()
    eye_l_c = 0.5 * (pts[33] + pts[133])
    eye_r_c = 0.5 * (pts[263] + pts[362])
    eye_vec = eye_r_c - eye_l_c
    eye_dist = max(4.0, float(np.linalg.norm(eye_vec)))
    # De-rotate by in-plane eye-line angle (plus 3DDFA roll) so head tilt never reads as asymmetry
    roll_rad = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
    if head_pose and head_pose.get("roll_deg") is not None:
        tddfa_roll = math.radians(float(head_pose["roll_deg"]))
        if abs(tddfa_roll) < 0.8:
            roll_rad = 0.7 * roll_rad + 0.3 * tddfa_roll
    c_r, s_r = math.cos(-roll_rad), math.sin(-roll_rad)
    rot = np.array([[c_r, -s_r], [s_r, c_r]], dtype=np.float32)
    origin = 0.5 * (eye_l_c + eye_r_c)
    p = (pts - origin) @ rot.T

    face_h = max(8.0, float(np.linalg.norm(p[152] - p[10])))
    eye_w = max(4.0, 0.5 * (float(np.linalg.norm(p[133] - p[33])) + float(np.linalg.norm(p[263] - p[362]))))

    tilt_l = float(p[33, 1] - p[133, 1]) / eye_w
    tilt_r = float(p[263, 1] - p[362, 1]) / eye_w
    eye_tilt_delta = _clamp((tilt_l - tilt_r) * 0.45, -0.10, 0.10)

    el_c = 0.5 * (p[33] + p[133])
    er_c = 0.5 * (p[263] + p[362])
    eye_height_delta = _clamp(((float(el_c[1] - er_c[1])) / face_h) * 0.8, -0.10, 0.10)

    arch_l = float(0.5 * (p[107, 1] + p[70, 1]) - p[105, 1]) / face_h
    arch_r = float(0.5 * (p[336, 1] + p[300, 1]) - p[334, 1]) / face_h
    brow_arch_delta = _clamp((arch_l - arch_r) * 1.4, -0.10, 0.10)

    mouth_corner_delta = _clamp(((float(p[61, 1] - p[291, 1])) / face_h) * 0.9, -0.10, 0.10)
    mid_x = 0.5 * (float(p[10, 0]) + float(p[152, 0]))
    nose_micro_offset = _clamp(((float(p[1, 0]) - mid_x) / eye_dist) * 0.8, -0.10, 0.10)
    jaw_l_span = abs(float(p[172, 0]) - mid_x)
    jaw_r_span = abs(float(p[397, 0]) - mid_x)
    jaw_asym = _clamp(((jaw_l_span - jaw_r_span) / max(4.0, jaw_l_span + jaw_r_span)) * 0.6, -0.10, 0.10)

    return {
        "eye_tilt_delta": round(eye_tilt_delta, 4),
        "eye_height_delta": round(eye_height_delta, 4),
        "brow_arch_delta": round(brow_arch_delta, 4),
        "mouth_corner_delta": round(mouth_corner_delta, 4),
        "nose_micro_offset": round(nose_micro_offset, 4),
        "jaw_asym": round(jaw_asym, 4),
    }


def _face_morphs(
    named: Optional[Dict[str, np.ndarray]],
    raw_pts: Optional[np.ndarray] = None,
    head_pose: Optional[Dict[str, Any]] = None,
    parsed_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    if not named:
        return _zero_face()

    yaw_deg = abs(float((head_pose or {}).get("yaw_deg") or 0.0))
    pitch_deg = abs(float((head_pose or {}).get("pitch_deg") or 0.0))
    # Un-foreshorten 2D horizontal/vertical facial spans on tilted/off-center selfies
    scale_x = 1.0 / max(0.76, math.cos(math.radians(min(42.0, yaw_deg)))) if yaw_deg > 5.0 else 1.0
    scale_y = 1.0 / max(0.80, math.cos(math.radians(min(38.0, pitch_deg)))) if pitch_deg > 5.0 else 1.0

    def pdist_xy(p0: np.ndarray, p1: np.ndarray) -> float:
        return float(math.hypot(abs(float(p0[0] - p1[0])) * scale_x, abs(float(p0[1] - p1[1])) * scale_y))

    def dist(a: str, b: str) -> float:
        return pdist_xy(named[a], named[b])

    face_w = dist("temple_l", "temple_r")
    face_h = dist("brow", "chin")
    if face_w < 4.0 or face_h < 4.0:
        return _zero_face()

    def rel(val: float, ref: float, gain: float) -> float:
        return round(_clamp((val / ref - 1.0) * gain, -0.6, 0.6), 4)

    has_468 = raw_pts is not None and len(raw_pts) >= 468
    if has_468:
        full_h_raw = max(4.0, pdist_xy(raw_pts[10, :2], raw_pts[152, :2]))
        chin_span = pdist_xy(raw_pts[17, :2], raw_pts[152, :2]) / full_h_raw
        lip_span = pdist_xy(raw_pts[0, :2], raw_pts[17, :2]) / full_h_raw
        face_wh = face_w / full_h_raw
        chin_ref, lip_ref, fw_ref = 0.21, 0.095, 0.84
    else:
        full_h_raw = face_h
        lip_mid_pt = 0.5 * (named["lip_u"] + named["lip_l"])
        chin_span = pdist_xy(lip_mid_pt, named["chin"]) / face_h
        lip_span = dist("lip_u", "lip_l") / face_h
        face_wh = face_w / face_h
        chin_ref, lip_ref, fw_ref = 0.24, 0.06, 0.82

    morphs: Dict[str, float] = {
        "face_width": rel(face_wh, fw_ref, 1.8),
        "jaw_width": rel(dist("jaw_l", "jaw_r") / face_w, 0.76, 2.2),
        "chin_length": rel(chin_span, chin_ref, 2.0),
        "nose_width": rel(dist("nose_l", "nose_r") / face_w, 0.22, 2.2),
        "nose_length": rel(dist("nose_top", "nose_tip") / full_h_raw, 0.215 if has_468 else 0.25, 2.2),
        "eye_spacing": rel(dist("eye_l", "eye_r") / face_w, 0.45, 2.2),
        "lip_fullness": rel(lip_span, lip_ref, 2.2),
        "cheek_fullness": rel(dist("cheek_l", "cheek_r") / face_w, 0.88, 2.0),
    }
    if has_468:
        assert raw_pts is not None
        def pdist(i: int, j: int) -> float:
            return pdist_xy(raw_pts[i, :2], raw_pts[j, :2])

        full_h = max(4.0, pdist(10, 152))
        eye_w = 0.5 * (pdist(33, 133) + pdist(362, 263))
        eye_h = 0.5 * (pdist(159, 145) + pdist(386, 374))
        tilt_l = float(raw_pts[33, 1] - raw_pts[133, 1]) / max(4.0, eye_w)
        tilt_r = float(raw_pts[263, 1] - raw_pts[362, 1]) / max(4.0, eye_w)
        nose_tilt = float(raw_pts[2, 1] - raw_pts[1, 1]) / max(4.0, pdist(6, 2))
        fh_frac = pdist(10, 6) / full_h
        if parsed_meta and parsed_meta.get("hairline_to_brow_frac") is not None:
            hl_frac = _clamp(float(parsed_meta["hairline_to_brow_frac"]), 0.28, 0.36)
            fh_frac = 0.5 * fh_frac + 0.5 * hl_frac
        morphs.update(
            {
                "face_height": rel(full_h / face_w, 1.32, 1.8),
                "eye_scale": rel(eye_w / face_w, 0.195, 2.4),
                "eye_openness": rel(eye_h / max(4.0, eye_w), 0.34, 1.8),
                "eye_tilt": round(_clamp(0.5 * (tilt_l + tilt_r) * 2.2, -0.5, 0.5), 4),
                "nose_tip_tilt": round(_clamp((nose_tilt - 0.16) * 2.5, -0.5, 0.5), 4),
                "mouth_width": rel(pdist(61, 291) / face_w, 0.36, 2.2),
                "upper_lip_fullness": rel(pdist(0, 13) / full_h, 0.036, 2.4),
                "lower_lip_fullness": rel(pdist(14, 17) / full_h, 0.044, 2.4),
                "cheekbone_prominence": rel(pdist(116, 345) / face_w, 0.88, 2.0),
                "forehead_height": round(_clamp((fh_frac / 0.31 - 1.0) * 1.6, -0.25, 0.25), 4),
            }
        )

    # Calibrated 3DMM alpha_shp identity blend (40-dim 3DDFA shape coefficients)
    alpha_shp = (head_pose or {}).get("alpha_shp")
    if isinstance(alpha_shp, (list, tuple)) and len(alpha_shp) >= 10:
        s = [float(alpha_shp[i]) for i in range(min(12, len(alpha_shp)))]
        morphs["face_width"] = round(_clamp(0.72 * morphs["face_width"] + 0.28 * _clamp(-s[0] * 0.14, -0.45, 0.45), -0.6, 0.6), 4)
        morphs["jaw_width"] = round(_clamp(0.72 * morphs["jaw_width"] + 0.28 * _clamp(-s[2] * 0.16, -0.45, 0.45), -0.6, 0.6), 4)
        morphs["chin_length"] = round(_clamp(0.75 * morphs["chin_length"] + 0.25 * _clamp(s[3] * 0.14, -0.45, 0.45), -0.6, 0.6), 4)
        morphs["cheek_fullness"] = round(_clamp(0.75 * morphs["cheek_fullness"] + 0.25 * _clamp(s[4] * 0.14, -0.45, 0.45), -0.6, 0.6), 4)
        morphs["nose_length"] = round(_clamp(0.78 * morphs["nose_length"] + 0.22 * _clamp(s[5] * 0.14, -0.45, 0.45), -0.6, 0.6), 4)
        morphs["nose_width"] = round(_clamp(0.78 * morphs["nose_width"] + 0.22 * _clamp(s[6] * 0.14, -0.45, 0.45), -0.6, 0.6), 4)
    return morphs


def _side_profile_metrics(
    side_masks: Optional[Dict[str, np.ndarray]],
    side_widths: Optional[Dict[str, float]],
    front_widths: Optional[Dict[str, float]],
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Extract side-view head/nose/chin profile and torso/hip depth deviations."""
    face_prof: Dict[str, float] = {}
    side_prof: Dict[str, float] = {}
    if side_widths and front_widths:
        for key, ref in (("chest", 0.70), ("waist", 0.72), ("hip", 0.70)):
            fw = float(front_widths.get(key, 0.0) or 0.0)
            sw = float(side_widths.get(key, 0.0) or 0.0)
            if fw >= 0.04 and sw >= 0.04:
                ratio = sw / fw
                if 0.35 <= ratio <= 0.88:
                    side_prof[f"{key}_depth_dev"] = round(_clamp((ratio - ref) * 2.6, -0.6, 0.6), 4)
    if side_masks is not None:
        face_m = side_masks.get("face")
        head_m = face_m if face_m is not None and int((face_m > 0).sum()) >= 120 else None
        if head_m is not None:
            ys, xs = np.where(head_m > 0)
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            fh = max(8, y1 - y0)
            fw = max(8, x1 - x0)
            # Determine profile facing direction (left vs right) by comparing top/bottom edge slope
            left_x = []
            right_x = []
            for r in range(y0, y1 + 1):
                cols = np.flatnonzero(head_m[r] > 0)
                if cols.size >= 2:
                    left_x.append(float(cols[0]))
                    right_x.append(float(cols[-1]))
            if len(left_x) >= 12:
                lx = np.asarray(left_x)
                rx = np.asarray(right_x)
                mid_i = len(lx) // 2
                # Nose protrusion creates a sharp peak in the middle 35..65% of the face
                l_prom = float(np.median(lx) - np.min(lx[int(len(lx)*0.3):int(len(lx)*0.7)]))
                r_prom = float(np.max(rx[int(len(rx)*0.3):int(len(rx)*0.7)]) - np.median(rx))
                profile = (np.max(lx) - lx) if l_prom >= r_prom else (rx - np.min(rx))
                base_w = max(8.0, float(np.median(profile)))
                nose_peak = float(np.max(profile[int(len(profile)*0.38):int(len(profile)*0.65)]))
                chin_peak = float(np.max(profile[int(len(profile)*0.75):]))
                bridge_mid = float(np.mean(profile[int(len(profile)*0.28):int(len(profile)*0.45)]))
                nose_proj = _clamp(((nose_peak - base_w) / base_w - 0.22) * 2.5, -0.5, 0.5)
                chin_proj = _clamp(((chin_peak - base_w) / base_w - 0.12) * 2.5, -0.5, 0.5)
                bridge_curve = _clamp(((bridge_mid - base_w) / base_w - 0.10) * 2.5, -0.4, 0.4)
                head_depth = _clamp((fw / float(fh) - 0.78) * 1.8, -0.5, 0.5)
                face_prof = {
                    "nose_projection": round(nose_proj, 4),
                    "chin_projection": round(chin_proj, 4),
                    "nose_bridge_curve": round(bridge_curve, 4),
                    "head_depth": round(head_depth, 4),
                }
    return face_prof, side_prof


def _face_crop_bounds(
    shape: tuple[int, ...], box: Optional[tuple[int, int, int, int]], scale: float
) -> Optional[tuple[int, int, int, int]]:
    if box is None or scale <= 0:
        return None
    inv = 1.0 / scale
    x, y, w, h = box
    pad_x, pad_y = int(w * 0.18), int(h * 0.18)
    height, width = shape[:2]
    x0 = max(0, int((x - pad_x) * inv))
    y0 = max(0, int((y - pad_y) * inv))
    x1 = min(width, int((x + w + pad_x) * inv))
    y1 = min(height, int((y + h + pad_y) * inv))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def _face_crop_and_mask(
    original: np.ndarray, box: Optional[tuple[int, int, int, int]], scale: float
) -> tuple[Optional[bytes], Optional[bytes], Optional[Dict[str, Any]]]:
    bounds = _face_crop_bounds(original.shape, box, scale)
    if bounds is None:
        return None, None, None, None
    x0, y0, x1, y1 = bounds
    crop = cv2.resize(original[y0:y1, x0:x1], (1024, 1024), interpolation=cv2.INTER_CUBIC)
    parsed = parse_face_crop(crop)
    skin_mask = None
    mask_bytes: Optional[bytes] = None
    hair_bytes: Optional[bytes] = None
    meta: Optional[Dict[str, Any]] = None
    if parsed is not None:
        crop = parsed["clean_bgr"]
        skin_mask = parsed.get("skin_mask")
        proj_mask = parsed.get("proj_mask")
        if isinstance(proj_mask, np.ndarray) and proj_mask.size > 0:
            ok_m, buf_m = cv2.imencode(".png", proj_mask)
            if ok_m:
                mask_bytes = buf_m.tobytes()
        hair_mask = parsed.get("hair_mask")
        if isinstance(hair_mask, np.ndarray) and hair_mask.size > 0:
            ok_h, buf_h = cv2.imencode(".png", hair_mask)
            if ok_h:
                hair_bytes = buf_h.tobytes()
        meta = {
            "has_glasses": parsed.get("has_glasses", False),
            "is_sunglasses": parsed.get("is_sunglasses", False),
            "glasses_frac": parsed.get("glasses_frac", 0.0),
            "hair_occlusion_frac": parsed.get("hair_occlusion_frac", 0.0),
            "parsed_skin_hex": parsed.get("parsed_skin_hex"),
            "lip_hex": parsed.get("lip_hex"),
            "brow_area_ratio": parsed.get("brow_area_ratio"),
            "hairline_to_brow_frac": parsed.get("hairline_to_brow_frac"),
            "forehead_hair_frac": parsed.get("forehead_hair_frac"),
            "brows_occluded": parsed.get("brows_occluded", False),
            "brow_occlusion_reason": parsed.get("brow_occlusion_reason", "none"),
            "mouth_open_frac": parsed.get("mouth_open_frac", 0.0),
            "hat_frac": parsed.get("hat_frac", 0.0),
        }
    crop = _delight_bgr(crop, mask=skin_mask, strength=0.72, sigma_frac=0.10)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return None, None, meta, hair_bytes
    return buf.tobytes(), mask_bytes, meta, hair_bytes


def _face_crop_png(original: np.ndarray, box: Optional[tuple[int, int, int, int]], scale: float) -> Optional[bytes]:
    crop_bytes, _, _, _ = _face_crop_and_mask(original, box, scale)
    return crop_bytes


def _face_crop_landmarks(
    shape: tuple[int, ...],
    box: Optional[tuple[int, int, int, int]],
    scale: float,
    named: Optional[Dict[str, np.ndarray]],
    raw_pts: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    if named is None:
        return None
    bounds = _face_crop_bounds(shape, box, scale)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    cw = float(max(1, x1 - x0))
    ch = float(max(1, y1 - y0))
    inv = 1.0 / scale

    def norm_uv(pt: np.ndarray) -> list[float]:
        u = (float(pt[0]) * inv - x0) / cw
        v = 1.0 - (float(pt[1]) * inv - y0) / ch
        return [round(float(_clamp(u, 0.0, 1.0)), 4), round(float(_clamp(v, 0.0, 1.0)), 4)]

    out: Dict[str, Any] = {
        "left_eye": norm_uv(named["eye_l"]),
        "right_eye": norm_uv(named["eye_r"]),
        "chin": norm_uv(named["chin"]),
    }
    if raw_pts is not None and len(raw_pts) >= 468:
        rich: Dict[str, list[float]] = {
            key: norm_uv(raw_pts[idx, :2]) for key, idx in _FACIAL_LANDMARK_INDICES.items()
        }
        rich["eye_l"] = norm_uv(named["eye_l"])
        rich["eye_r"] = norm_uv(named["eye_r"])
        rich["lip_mid"] = norm_uv((raw_pts[13, :2] + raw_pts[14, :2]) * 0.5)
        out["pts"] = rich
    return out


def _face_reference_quality(landmarks, head_pose, *, has_crop, occluded):
    points = (landmarks or {}).get("pts") or {}
    count = len(points)
    reason = "missing_face_landmarks"
    if has_crop and count >= 12:
        reason = "occluded_face" if occluded else "unsuitable_face_pose"
        left = landmarks["left_eye"]
        right = landmarks["right_eye"]
        chin = landmarks["chin"]
        eye_span = abs(left[0] - right[0])
        eye_x = (left[0] + right[0]) * 0.5
        eye_y = (left[1] + right[1]) * 0.5
        has_good_alignment = (
            all(math.isfinite(v) and 0.02 < v < 0.98 for point in (left, right, chin) for v in point)
            and eye_span >= 0.12
            and abs(left[1] - right[1]) <= 0.32 * eye_span
            and eye_y - chin[1] >= 0.15
            and abs(chin[0] - eye_x) <= 0.45 * eye_span
            and all(abs(float((head_pose or {}).get(key) or 0.0)) <= 22.0
                    for key in ("yaw_deg", "pitch_deg", "roll_deg"))
        )
        if has_good_alignment and not occluded:
            reason = "ok"
    usable = reason == "ok"
    return {"score": 0.80 if usable else 0.0, "landmark_count": count, "usable": usable, "reason": reason}


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    text = str(hex_color or "").strip().lstrip("#")
    if len(text) != 6:
        return (128, 128, 128)
    try:
        r = int(text[0:2], 16)
        g = int(text[2:4], 16)
        b = int(text[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (128, 128, 128)


def _garment_crop_png(
    original: np.ndarray,
    small_mask: Optional[np.ndarray],
    fallback_hex: str,
    out_size: tuple[int, int] = (1024, 1024),
    is_pants: bool = False,
) -> Optional[bytes]:
    if not _usable(original) or small_mask is None or small_mask.size == 0:
        return None
    orig_h, orig_w = original.shape[:2]
    mask_prob = cv2.resize(small_mask.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask_full = (cv2.GaussianBlur(mask_prob, (0, 0), sigmaX=max(2.0, min(orig_h, orig_w) * 0.004)) >= 127.5).astype(
        np.uint8
    ) * 255
    k = max(5, int(min(orig_h, orig_w) * 0.012))
    if k % 2 == 0:
        k += 1
    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(mask_full, k_el, iterations=1)
    core_k = k + 4 if (k + 4) % 2 == 1 else k + 5
    core_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (core_k, core_k))
    core = cv2.erode(eroded, core_el, iterations=1) > 0
    lab_full = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab_full[0], lab_full[-1], lab_full[:, 0], lab_full[:, -1]], axis=0)
    bg_lab = np.median(border, axis=0)
    non_bg = np.linalg.norm(lab_full - bg_lab, axis=2) > 14.0
    # Strip both backdrop halo and foreign perimeter skin/hair/sidewalk slivers outside core
    core_pixels = lab_full[core]
    if core_pixels.size >= 150:
        cloth_med = np.median(core_pixels, axis=0)
        cloth_like = np.linalg.norm(lab_full - cloth_med, axis=2) <= (32.0 if is_pants else 28.0)
    else:
        cloth_like = np.ones((orig_h, orig_w), dtype=bool)
    fg = core | ((eroded > 0) & non_bg & cloth_like)
    if int(fg.sum()) < 400:
        fg = core | ((eroded > 0) & non_bg)
    if int(fg.sum()) < 400:
        fg = (mask_full > 0) & non_bg
    if int(fg.sum()) < 400:
        return None

    ys, xs = np.where(fg)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    crop_bgr = original[y0:y1, x0:x1]
    crop_mask = fg[y0:y1, x0:x1].astype(np.uint8) * 255
    fg_pixels = crop_bgr[crop_mask > 0]
    med_bgr = np.median(fg_pixels, axis=0).astype(np.uint8) if fg_pixels.size else np.array(_hex_to_bgr(fallback_hex), np.uint8)
    clean_crop = crop_bgr.copy()
    clean_crop[crop_mask == 0] = med_bgr

    ow, oh = int(out_size[0]), int(out_size[1])
    resized_bgr = cv2.resize(clean_crop, (ow, oh), interpolation=cv2.INTER_CUBIC)
    resized_mask = cv2.resize(crop_mask, (ow, oh), interpolation=cv2.INTER_NEAREST) > 0

    if is_pants and not np.all(resized_mask):
        half_w = ow // 2
        min_gap = max(4, ow // 64)
        crotch_row = int(oh * 0.40)
        for r in range(int(oh * 0.16), int(oh * 0.78)):
            xs_r = np.flatnonzero(resized_mask[r])
            if xs_r.size < 8:
                continue
            diffs = np.diff(xs_r)
            big = np.where(diffs >= min_gap)[0]
            if big.size > 0:
                best_gi = None
                for gi in big:
                    g_mid = 0.5 * (xs_r[gi] + xs_r[gi + 1])
                    if 0.22 * ow <= g_mid <= 0.78 * ow and gi + 1 >= 4 and (xs_r.size - gi - 1) >= 4:
                        best_gi = gi
                        break
                if best_gi is not None:
                    crotch_row = r
                    break

        composed = np.empty((oh, ow, 3), dtype=np.uint8)
        valid_row = np.zeros(oh, dtype=bool)
        row_lo = max(0, int(oh * 0.02))
        row_hi = min(oh, int(oh * 0.97))
        for r in range(row_lo, row_hi):
            xs_r = np.flatnonzero(resized_mask[r])
            if xs_r.size < 4:
                continue
            if r < crotch_row:
                if xs_r.size > 20:
                    xs_r = xs_r[4:-4]
                diffs_in = np.diff(xs_r)
                if diffs_in.size and int(diffs_in.max()) >= min_gap:
                    gi = int(np.argmax(diffs_in))
                    xs_l = xs_r[: gi + 1]
                    xs_r_leg = xs_r[gi + 1 :]
                    if xs_l.size >= 4 and xs_r_leg.size >= 4:
                        composed[r, :half_w] = cv2.resize(resized_bgr[r, xs_l][None, :, :], (half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                        composed[r, half_w:] = cv2.resize(resized_bgr[r, xs_r_leg][None, :, :], (ow - half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                        valid_row[r] = True
                        continue
                row_fg = resized_bgr[r, xs_r][None, :, :]
                composed[r] = cv2.resize(row_fg, (ow, 1), interpolation=cv2.INTER_LINEAR)[0]
                valid_row[r] = True
                continue
            split_x = half_w
            diffs = np.diff(xs_r)
            big = np.where(diffs >= min_gap)[0]
            if big.size > 0:
                cand = [gi for gi in big if 0.20 * ow <= 0.5 * (xs_r[gi] + xs_r[gi + 1]) <= 0.80 * ow]
                if cand:
                    gi = max(cand, key=lambda idx: int(diffs[idx]))
                    split_x = int(0.5 * (xs_r[gi] + xs_r[gi + 1]))
            xs_l = xs_r[xs_r < split_x]
            xs_r_leg = xs_r[xs_r >= split_x]
            if xs_l.size > 14:
                trim_l = max(2, xs_l.size // 9)
                xs_l = xs_l[trim_l : xs_l.size - trim_l]
            if xs_r_leg.size > 14:
                trim_r = max(2, xs_r_leg.size // 9)
                xs_r_leg = xs_r_leg[trim_r : xs_r_leg.size - trim_r]
            if xs_l.size >= 4 and xs_r_leg.size >= 4:
                composed[r, :half_w] = cv2.resize(resized_bgr[r, xs_l][None, :, :], (half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                composed[r, half_w:] = cv2.resize(resized_bgr[r, xs_r_leg][None, :, :], (ow - half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                valid_row[r] = True
            elif xs_l.size >= 4:
                l_pack = cv2.resize(resized_bgr[r, xs_l][None, :, :], (half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                composed[r, :half_w] = l_pack
                composed[r, half_w:] = cv2.resize(l_pack[None, ::-1, :], (ow - half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                valid_row[r] = True
            elif xs_r_leg.size >= 4:
                r_pack = cv2.resize(resized_bgr[r, xs_r_leg][None, :, :], (ow - half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                composed[r, half_w:] = r_pack
                composed[r, :half_w] = cv2.resize(r_pack[None, ::-1, :], (half_w, 1), interpolation=cv2.INTER_LINEAR)[0]
                valid_row[r] = True

        valid_idx = np.flatnonzero(valid_row)
        if valid_idx.size >= 2:
            # Smooth linear row interpolation across crotch/hem gaps (eliminates horizontal shadow bands)
            comp_f = composed.astype(np.float32)
            for r in np.flatnonzero(~valid_row):
                pos = int(np.searchsorted(valid_idx, r))
                if pos == 0:
                    comp_f[r] = comp_f[valid_idx[0]]
                elif pos >= valid_idx.size:
                    comp_f[r] = comp_f[valid_idx[-1]]
                else:
                    r0, r1 = int(valid_idx[pos - 1]), int(valid_idx[pos])
                    t_r = float(r - r0) / float(max(1, r1 - r0))
                    comp_f[r] = comp_f[r0] * (1.0 - t_r) + comp_f[r1] * t_r
            composed = np.clip(comp_f, 0.0, 255.0).astype(np.uint8)
        elif valid_idx.size == 1:
            composed[:] = composed[valid_idx[0]]
        else:
            composed[:] = med_bgr
    elif not np.all(resized_mask):
        # Smoothly inpaint collar/armpit non-cloth regions from surrounding shirt texture (no flat horizontal stripes)
        small_bgr = cv2.resize(resized_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        small_hole = (cv2.resize(resized_mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8) * 255
        inp_small = cv2.inpaint(small_bgr, small_hole, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        inp_full = cv2.resize(inp_small, (ow, oh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        soft_m = cv2.GaussianBlur(resized_mask.astype(np.float32), (0, 0), sigmaX=max(4.0, float(ow) * 0.01))[:, :, None]
        composed = np.clip(resized_bgr.astype(np.float32) * soft_m + inp_full * (1.0 - soft_m), 0.0, 255.0).astype(np.uint8)
    else:
        composed = resized_bgr

    # Gentle illumination de-lighting + pattern-preserving macro-blotch leveling for pants
    if is_pants:
        norm_bgr = _delight_bgr(composed, strength=0.88, sigma_frac=0.04)
        lab_p = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        slow = cv2.GaussianBlur(lab_p, (0, 0), sigmaX=max(8.0, float(ow) * 0.012))
        detail = lab_p - slow
        half_p = ow // 2
        med_l = np.median(slow[:, :half_p, :], axis=1, keepdims=True)
        med_r = np.median(slow[:, half_p:, :], axis=1, keepdims=True)
        leg_med = np.concatenate(
            [np.repeat(med_l, half_p, axis=1), np.repeat(med_r, ow - half_p, axis=1)],
            axis=1,
        )
        diff_med = np.linalg.norm(slow - leg_med, axis=2, keepdims=True)
        calm_w = np.clip(0.82 * (1.0 - np.clip((diff_med - 10.0) / 14.0, 0.0, 1.0)), 0.15, 0.82)
        clean_lab = np.clip(leg_med * calm_w + slow * (1.0 - calm_w) + detail * 0.72, 0.0, 255.0).astype(np.uint8)
        norm_bgr = cv2.cvtColor(clean_lab, cv2.COLOR_LAB2BGR)
    else:
        norm_bgr = _delight_bgr(composed, strength=0.52)

    ok, buf = cv2.imencode(".png", norm_bgr)
    if not ok:
        return None
    return buf.tobytes()


def extract_flat_lay_outfit(garment_bytes: bytes) -> Optional[dict]:
    """Extract a top and pants from a single unworn product photo."""
    img = _decode(garment_bytes)
    if not _usable(img):
        return None
    small, _ = _downscale(img)
    seg = _segformer_masks(small)
    if seg is None:
        return None
    top_mask, pants_mask = seg["upper_clothes"], seg["pants"]
    top_area, pants_area = np.count_nonzero(top_mask), np.count_nonzero(pants_mask)
    min_area = max(500, top_mask.size // 25)
    if min(top_area, pants_area) < min_area:
        return None
    if any(np.count_nonzero(seg[part]) > min_area * 0.04 for part in ("face", "hair", "arms", "legs", "shoes")):
        return None
    top_rows, top_cols = np.nonzero(top_mask)
    pants_rows = np.nonzero(pants_mask)[0]
    if np.median(top_rows) >= np.percentile(pants_rows, 15):
        return None

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    top_hex = _mask_hex(lab, top_mask, _DEFAULT_COLORS["top"])
    bottom_hex = _mask_hex(lab, pants_mask, _DEFAULT_COLORS["bottom"])
    top_png = _garment_crop_png(img, top_mask, top_hex)
    bottom_png = _garment_crop_png(img, pants_mask, bottom_hex, is_pants=True)
    if top_png is None or bottom_png is None:
        return None

    left, right = np.percentile(top_cols, (2, 98))
    side_width = (right - left) * 0.18
    near_hem = np.percentile(top_rows, 85)
    long_sleeves = all(
        np.count_nonzero(side & (top_rows >= near_hem)) > top_area * 0.015
        for side in (top_cols <= left + side_width, top_cols >= right - side_width)
    )
    return {
        "top_png": top_png, "bottom_png": bottom_png,
        "top_hex": top_hex, "bottom_hex": bottom_hex,
        "top_archetype": "sweater_knit" if long_sleeves else "tshirt_crew",
        "sleeve_length": "long" if long_sleeves else "short",
    }


def extract_garment_photo_png(garment_bytes: bytes) -> tuple[Optional[bytes], Optional[str]]:
    img = _decode(garment_bytes)
    if not _usable(img):
        return None, None
    assert img is not None
    small, _ = _downscale(img)
    seg = _segformer_masks(small)
    mask: Optional[np.ndarray] = None
    is_pants = True
    seg_pants = seg.get("pants") if seg is not None else None
    seg_pants_px = int((seg_pants > 0).sum()) if seg_pants is not None else 0
    seg_low_px = int((seg["lower_clothes"] > 0).sum()) if seg is not None else 0
    fg, _, _ = _foreground(small)
    fg_px = int((fg > 0).sum())
    # Model-shot catalog images have jeans occupying ~12-40% of person pixels; isolate pants strictly so skin/shirt never leaks
    min_seg_px = max(500, int((small.shape[0] * small.shape[1]) // 40), int(fg_px * 0.10))
    if seg_pants is not None and seg_pants_px >= min_seg_px:
        mask = seg_pants
    elif seg is not None and seg_low_px >= min_seg_px:
        mask = seg["lower_clothes"]
    else:
        # If SegFormer saw a full-body person (face/upper_clothes) without pants, strip non-pants regions before fallback
        if seg is not None and int((seg["person"] > 0).sum()) >= 500:
            non_pants = np.zeros_like(fg)
            for k in ("face", "hair", "arms", "upper_clothes", "shoes", "bag"):
                km = seg.get(k)
                if km is not None:
                    non_pants = np.maximum(non_pants, km)
            fg_clean = np.where((fg > 0) & (non_pants == 0), 255, 0).astype(np.uint8)
            if int((fg_clean > 0).sum()) >= 400:
                fg = fg_clean
                fg_px = int((fg > 0).sum())
        if fg_px >= 400:
            mask = fg
            try:
                gc_mask = np.where(fg > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
                h_s, w_s = small.shape[:2]
                gc_mask[0, :] = cv2.GC_BGD
                gc_mask[-1, :] = cv2.GC_BGD
                gc_mask[:, 0] = cv2.GC_BGD
                gc_mask[:, -1] = cv2.GC_BGD
                bg_model = np.zeros((1, 65), np.float64)
                fg_model = np.zeros((1, 65), np.float64)
                cv2.grabCut(small, gc_mask, (0, 0, w_s, h_s), bg_model, fg_model, 2, cv2.GC_INIT_WITH_MASK)
                refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                if int((refined > 0).sum()) >= 400:
                    mask = refined
            except Exception:
                mask = fg
        elif seg is not None and int((seg["upper_clothes"] > 0).sum()) >= 400:
            mask = seg["upper_clothes"]
            is_pants = False

    if mask is None or int((mask > 0).sum()) < 400:
        return None, None

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    dominant_hex = _mask_hex(lab, mask, _DEFAULT_COLORS["bottom"])
    crop_png = _garment_crop_png(img, mask, dominant_hex, is_pants=is_pants)
    if crop_png is None:
        return None, None
    return crop_png, dominant_hex


def _trusted(masks: Dict[str, np.ndarray], y0: int, y1: int) -> bool:
    person = masks["person"]
    if int((person > 0).sum()) < 80 or y1 - y0 < 40:
        return False
    cols = np.flatnonzero(person.any(axis=0))
    if cols.size < 8:
        return False
    aspect = (y1 - y0) / float(max(1, cols[-1] - cols[0]))
    return aspect >= 1.15


def _is_minimally_clothed_reference(img: np.ndarray, masks: Dict[str, np.ndarray], y0: int, y1: int) -> bool:
    """Identify body-scan reference photos without mistaking exposed skin for a loose shirt.

    Segmentation networks trained on street clothing frequently label a bare torso
    or sportswear as a tunic/hoodie. That creates a very visible puffy garment and
    also subtracts centimetres from the measured silhouette. Restrict the test to
    the central chest-to-waist region so exposed arms do not trigger it.
    """
    person = masks.get("person")
    if person is None or y1 - y0 < 40:
        return False
    h, w = person.shape[:2]
    r0 = max(0, int(y0 + 0.18 * (y1 - y0)))
    r1 = min(h, int(y0 + 0.53 * (y1 - y0)))
    if r1 <= r0 + 8:
        return False
    center = np.zeros_like(person, dtype=bool)
    for row in range(r0, r1):
        xs = np.flatnonzero(person[row] > 0)
        if xs.size < 12:
            continue
        lo = int(xs[0] + 0.22 * (xs[-1] - xs[0]))
        hi = int(xs[0] + 0.78 * (xs[-1] - xs[0]))
        center[row, max(0, lo) : min(w, hi + 1)] = True
    denom = center & (person > 0)
    if int(denom.sum()) < 160:
        return False
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin = (
        (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 178)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 135)
    )
    return float((skin & denom).sum()) / float(denom.sum()) >= 0.52


def _fitzpatrick_type(skin_hex: str) -> int:
    """Map delit skin CIE LAB L* (0..100) to Fitzpatrick phototype I..VI (1..6)."""
    try:
        lab = _hex_to_cie_lab(skin_hex)
        # _hex_to_cie_lab converts float32 BGR (0..1) -> true CIE L* in [0, 100]
        l_star = float(lab[0])
    except Exception:
        return 3
    if l_star >= 78.0:
        return 1
    if l_star >= 68.0:
        return 2
    if l_star >= 56.0:
        return 3
    if l_star >= 44.0:
        return 4
    if l_star >= 32.0:
        return 5
    return 6


def _default_detected_outfit() -> Dict[str, Any]:
    return {
        "top_archetype": "tshirt_crew",
        "outerwear_archetype": "none",
        "bottom_archetype": "jeans_straight",
        "fullbody_archetype": "none",
        "footwear_archetype": "",
        "hijab_detected": False,
        "headwear_eyewear": "none",
        "sleeve_length": "short",
        "neckline_type": "crew",
        "hem_length": "hip",
        "garment_looseness": "regular",
        "declothing_offset_applied_cm": {"chest": 0.0, "waist": 0.0, "hip": 0.0, "thigh": 0.0},
        "colors": {
            "top_hex": _DEFAULT_COLORS["top"],
            "outerwear_hex": None,
            "bottom_hex": _DEFAULT_COLORS["bottom"],
            "fullbody_hex": None,
            "footwear_hex": _DEFAULT_COLORS["footwear"],
            "headwear_hex": None,
        },
        "patterns": {"top": "solid", "outerwear": "none", "bottom": "solid", "fullbody": "none"},
        "has_belt": False,
        "has_bag": False,
        "has_scarf": False,
    }


def _garment_pattern(img_bgr: np.ndarray, mask: Optional[np.ndarray], is_bottom: bool = False) -> str:
    if mask is None or mask.shape[:2] != img_bgr.shape[:2] or int((mask > 0).sum()) < 64:
        return "solid"
    ys, xs = np.where(mask > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if y1 - y0 < 8 or x1 - x0 < 8:
        return "solid"
    crop = img_bgr[y0:y1, x0:x1]
    m_crop = (mask[y0:y1, x0:x1] > 0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))[m_crop]
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))[m_crop]
    lab_px = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[m_crop].astype(np.float32)
    color_std = float(np.mean(np.std(lab_px, axis=0))) if lab_px.size else 0.0
    mx = float(np.mean(gx)) if gx.size else 0.0
    my = float(np.mean(gy)) if gy.size else 0.0
    if color_std > 22.0 and mx > 12.0 and my > 12.0:
        return "floral_print" if abs(mx - my) < 0.35 * max(mx, my) else "plaid"
    if color_std > 16.0 and max(mx, my) > 14.0:
        if mx > my * 1.45 or my > mx * 1.45:
            return "striped"
        return "patterned"
    if is_bottom and color_std > 7.5:
        b, g, r = np.median(crop[m_crop], axis=0)
        if float(b) > float(r) + 6.0 or float(b) > float(g) + 4.0:
            return "denim_twill"
    return "solid"


def _detect_outfit(
    img: np.ndarray,
    masks: Dict[str, np.ndarray],
    y0: int,
    y1: int,
    gender: str,
    kpts_raw: Optional[np.ndarray] = None,
    parsed_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify full real-world outfit across all 18 SegFormer ATR classes."""
    delit = _delight_bgr(img, mask=masks.get("person"), strength=0.45, sigma_frac=0.14)
    lab = cv2.cvtColor(delit, cv2.COLOR_BGR2LAB)
    ph = max(1, y1 - y0)
    h, w = img.shape[:2]

    def m_px(key: str) -> int:
        m = masks.get(key)
        return int((m > 0).sum()) if m is not None else 0

    hat_m = masks.get("hat")
    hair_m = masks.get("hair")
    sung_m = masks.get("sunglasses")
    upper_m = masks.get("upper_clothes")
    skirt_m = masks.get("skirt")
    pants_m = masks.get("pants")
    dress_m = masks.get("dress")
    belt_m = masks.get("belt")
    shoes_m = masks.get("shoes")
    face_m = masks.get("face")
    legs_m = masks.get("legs")
    arms_m = masks.get("arms")
    bag_m = masks.get("bag")
    scarf_m = masks.get("scarf")

    has_belt = m_px("belt") >= 20
    has_bag = m_px("bag") >= 60
    has_scarf = m_px("scarf") >= 35

    # 1. Hijab & Headwear/Eyewear (ATR 1=hat, 2=hair, 3=sunglasses, 11=face, 17=scarf + BiSeNet)
    hijab_detected = False
    face_px = m_px("face")
    hat_px = m_px("hat")
    scarf_px = m_px("scarf")
    hair_px = m_px("hair")
    if face_px >= 40 and face_m is not None:
        f_ys, f_xs = np.where(face_m > 0)
        fy0, fy1 = int(f_ys.min()), int(f_ys.max())
        fx0, fx1 = int(f_xs.min()), int(f_xs.max())
        fh_b = max(4, fy1 - fy0)
        fw_b = max(4, fx1 - fx0)
        wrap_m = np.zeros((h, w), dtype=np.uint8)
        for src_m in (hat_m, scarf_m):
            if src_m is not None:
                wrap_m = np.maximum(wrap_m, src_m)
        # In SegFormer ATR, hijab often splits across hat (top), scarf (neck), or hair (drape)
        chin_y0 = min(h - 1, fy1)
        chin_y1 = min(h, fy1 + max(4, int(fh_b * 0.55)))
        chin_x0 = max(0, fx0 - int(fw_b * 0.35))
        chin_x1 = min(w, fx1 + int(fw_b * 0.35))
        chin_wrap_px = int((wrap_m[chin_y0:chin_y1, chin_x0:chin_x1] > 0).sum())
        side_wrap_px = int((wrap_m[max(0, fy0 - 4) : chin_y1, max(0, fx0 - int(fw_b * 0.45)) : min(w, fx1 + int(fw_b * 0.45))] > 0).sum())
        bisenet_hat = float((parsed_meta or {}).get("hat_frac") or 0.0)
        if gender != "male" and (
            (chin_wrap_px >= max(24, int(face_px * 0.14)) and side_wrap_px >= int(face_px * 0.35))
            or (bisenet_hat >= 0.12 and (hat_px + scarf_px) >= int(face_px * 0.45))
        ):
            hijab_detected = True

    is_sung = bool((parsed_meta or {}).get("is_sunglasses")) or m_px("sunglasses") >= 16
    has_clear_glasses = bool((parsed_meta or {}).get("has_glasses")) and not is_sung
    if hijab_detected:
        headwear_eyewear = "hijab"
    elif is_sung:
        headwear_eyewear = "sunglasses"
    elif has_clear_glasses:
        headwear_eyewear = "eyeglasses_clear"
    elif hat_px >= max(36, int(max(40, face_px) * 0.25)):
        headwear_eyewear = "cap_hat"
    else:
        headwear_eyewear = "none"

    headwear_hex: Optional[str] = None
    if headwear_eyewear == "hijab":
        hw_mask = np.maximum(hat_m if hat_m is not None else np.zeros((h, w), np.uint8), scarf_m if scarf_m is not None else np.zeros((h, w), np.uint8))
        if int((hw_mask > 0).sum()) < 20 and hair_m is not None:
            hw_mask = hair_m
        headwear_hex = _mask_hex(lab, hw_mask, _DEFAULT_COLORS["top"], l_min=10, l_max=240)
    elif headwear_eyewear == "cap_hat":
        headwear_hex = _mask_hex(lab, hat_m, "#222428", l_min=10, l_max=240)

    # 2. Fullbody dress detection (ATR 7)
    dress_px = m_px("dress")
    upper_px = m_px("upper_clothes")
    skirt_px = m_px("skirt")
    pants_px = m_px("pants")
    # Note: _masks_from_labels splits dress into upper_clothes/lower_clothes for legacy helpers
    non_dress_cloth_px = 0
    if upper_m is not None and dress_m is not None:
        non_dress_cloth_px += int(((upper_m > 0) & (dress_m == 0)).sum())
    else:
        non_dress_cloth_px += upper_px
    non_dress_cloth_px += skirt_px + pants_px
    dress_frac = float(dress_px) / float(max(1, dress_px + non_dress_cloth_px))

    fullbody_archetype = "none"
    fullbody_hex: Optional[str] = None
    if dress_px >= 120 and dress_frac >= 0.35 and dress_m is not None:
        d_ys = np.flatnonzero((dress_m > 0).any(axis=1))
        dress_bot_n = (float(d_ys.max()) - y0) / float(ph)
        dw_waist = max(1.0, _width_at(dress_m, int(y0 + ph * 0.45)))
        dw_hip = max(1.0, _width_at(dress_m, int(y0 + ph * 0.54)))
        dw_hem = _width_at(dress_m, max(0, int(d_ys.max()) - 2))
        if dress_bot_n < 0.68:
            fullbody_archetype = "dress_mini"
        elif dress_bot_n >= 0.84:
            fullbody_archetype = "dress_maxi"
        elif (dw_waist / dw_hip) < 0.82 and (dw_hem / dw_hip) <= 1.08:
            fullbody_archetype = "dress_bodycon"
        else:
            fullbody_archetype = "dress_midi_aline"
        fullbody_hex = _mask_hex(lab, dress_m, _DEFAULT_COLORS["top"], l_min=10, l_max=240)

    # 3. Top & Outerwear archetypes (ATR 4 + ATR 14/15 arms)
    top_hex = _mask_hex(lab, upper_m, _DEFAULT_COLORS["top"], l_min=10, l_max=240)
    outerwear_archetype = "none"
    outerwear_hex: Optional[str] = None
    sleeve_length = "short"
    neckline_type = "crew"
    hem_length = "hip"
    garment_looseness = "regular"
    top_archetype = "tshirt_crew"
    has_zipper = False
    top_pattern_override: Optional[str] = None

    person = masks["person"]
    if upper_m is not None and upper_px >= 40:
        u_ys, u_xs = np.where(upper_m > 0)
        u_y0, u_y1 = int(u_ys.min()), int(u_ys.max())
        u_x0, u_x1 = int(u_xs.min()), int(u_xs.max())
        shirt_h = max(1, u_y1 - u_y0)
        shirt_w = max(1, u_x1 - u_x0)
        top_bot_n = (float(u_y1) - y0) / float(ph)

        face_bottom = y0
        if face_m is not None and face_px > 0:
            f_rows = np.flatnonzero((face_m > 0).any(axis=1))
            if f_rows.size:
                face_bottom = int(f_rows.max())
        torso_0 = min(h - 1, face_bottom + 1)
        torso_1 = min(h, max(torso_0 + 1, y0 + int(ph * 0.46)))
        shoulder_w = max([1.0] + [_width_at(person, yy) for yy in range(torso_0, torso_1)])
        clothes_w = max(1.0, _width_at(upper_m, int(np.median(u_ys))))
        loose_ratio = clothes_w / shoulder_w

        upper_y0 = int(u_y0 + max(2, shirt_h * 0.14))
        upper_y1 = int(u_y0 + max(4, shirt_h * 0.30))
        top_w = max([1.0] + [_width_at(upper_m, yy) for yy in range(upper_y0, upper_y1 + 1, 2)])
        elbow_y = int(min(y1 - 1, torso_0 + ph * 0.16))
        if kpts_raw is not None and len(kpts_raw) >= 17:
            el_idxs = (13, 14) if len(kpts_raw) >= 33 else (7, 8)
            el_ys = [float(kpts_raw[idx, 1]) for idx in el_idxs if kpts_raw[idx, 2] >= 0.2]
            if el_ys:
                elbow_y = int(_clamp(float(np.mean(el_ys)), torso_0, y1 - 1))

        arm_px_below = int((arms_m[torso_0:] > 0).sum()) if arms_m is not None else 0
        upper_arm_px = (
            int((arms_m[upper_y0 : min(h, upper_y1 + max(4, int(shirt_h * 0.12)))] > 0).sum())
            if arms_m is not None
            else 0
        )
        side_clothes = _width_at(upper_m, elbow_y) / shoulder_w
        if arm_px_below < 0.08 * upper_px and side_clothes > 0.78:
            sleeve_length = "long"
        elif arm_px_below < 0.18 * upper_px and side_clothes > 0.65:
            sleeve_length = "three_quarter"
        elif top_w < shoulder_w * 0.60 and upper_arm_px > 0.03 * upper_px:
            sleeve_length = "sleeveless"
        else:
            sleeve_length = "short"

        # Hem length. Female natural waist is ~0.374 of stature below the crown,
        # so a 0.39 cutoff labeled ordinary waist tees as cropped (then tank_top).
        if top_bot_n < 0.36:
            hem_length = "cropped"
        elif top_bot_n < 0.46:
            hem_length = "waist"
        elif top_bot_n < 0.54:
            hem_length = "hip"
        elif top_bot_n < 0.65:
            hem_length = "mid_thigh"
        else:
            hem_length = "knee"

        # Dynamic torso-only open-outerwear, placket, and front-zipper analysis
        face_cx = (
            float(np.median(np.where(face_m > 0)[1]))
            if (face_m is not None and face_px > 0)
            else float(np.median(u_xs))
        )
        cy0 = u_y0 + int(shirt_h * 0.18)
        cy1 = max(cy0 + 4, u_y0 + int(shirt_h * 0.68))
        row_ws = []
        for r in range(cy0, cy1, 2):
            rxs = np.where(upper_m[r] > 0)[0]
            if rxs.size >= 10:
                row_ws.append((int(rxs.min()), int(rxs.max())))
        tx0 = int(np.median([a for a, _ in row_ws])) if row_ws else u_x0
        tx1 = int(np.median([b for _, b in row_ws])) if row_ws else u_x1
        tw = max(12, tx1 - tx0)
        cx_mid = int(round(0.5 * face_cx + 0.5 * (0.5 * (tx0 + tx1))))

        c_band0 = max(0, cx_mid - max(2, int(tw * 0.09)))
        c_band1 = min(w, cx_mid + max(2, int(tw * 0.09)))
        l_b0, l_b1 = max(0, cx_mid - int(tw * 0.36)), max(0, cx_mid - int(tw * 0.16))
        r_b0, r_b1 = min(w, cx_mid + int(tw * 0.16)), min(w, cx_mid + int(tw * 0.36))
        center_mask = (upper_m[cy0:cy1, c_band0:c_band1] > 0)
        left_mask = (upper_m[cy0:cy1, l_b0:l_b1] > 0) if l_b1 > l_b0 else np.zeros((cy1 - cy0, 0), dtype=bool)
        right_mask = (upper_m[cy0:cy1, r_b0:r_b1] > 0) if r_b1 > r_b0 else np.zeros((cy1 - cy0, 0), dtype=bool)

        gray_u = cv2.cvtColor(small_u := img, cv2.COLOR_BGR2GRAY).astype(np.float32) if False else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx_u = np.abs(cv2.Sobel(gray_u, cv2.CV_32F, 1, 0, ksize=3))
        m0, m1 = max(0, cx_mid - max(3, int(tw * 0.12))), min(w, cx_mid + max(3, int(tw * 0.12)))
        t0, t1 = max(0, cx_mid - int(tw * 0.35)), min(w, cx_mid + int(tw * 0.35))
        col_g = np.array(
            [
                float(gx_u[cy0:cy1, x][upper_m[cy0:cy1, x] > 0].mean())
                if int((upper_m[cy0:cy1, x] > 0).sum()) >= 8
                else 0.0
                for x in range(t0, t1)
            ],
            dtype=np.float32,
        )
        mid_slice = col_g[max(0, m0 - t0) : max(1, m1 - t0)]
        bg_g = float(np.median(col_g[col_g > 0])) if np.any(col_g > 0) else 1.0
        peak_x = t0 + max(0, m0 - t0) + (int(np.argmax(mid_slice)) if mid_slice.size else 0)
        peak_ratio = float(mid_slice.max() / max(1.0, bg_g)) if mid_slice.size else 0.0

        zip_dl = 0.0
        pcol_m = upper_m[cy0:cy1, max(0, peak_x - 1) : min(w, peak_x + 2)] > 0
        fcol_l = upper_m[cy0:cy1, max(0, peak_x - 10) : max(0, peak_x - 3)] > 0
        fcol_r = upper_m[cy0:cy1, min(w, peak_x + 4) : min(w, peak_x + 11)] > 0
        if int(pcol_m.sum()) >= 10 and int(fcol_l.sum()) >= 10 and int(fcol_r.sum()) >= 10:
            lab_f32 = lab.astype(np.float32)
            pl = float(np.median(lab_f32[cy0:cy1, max(0, peak_x - 1) : min(w, peak_x + 2), 0][pcol_m]))
            fl = 0.5 * (
                float(np.median(lab_f32[cy0:cy1, max(0, peak_x - 10) : max(0, peak_x - 3), 0][fcol_l]))
                + float(np.median(lab_f32[cy0:cy1, min(w, peak_x + 4) : min(w, peak_x + 11), 0][fcol_r]))
            )
            zip_dl = fl - pl

        if int(center_mask.sum()) >= 15 and int(left_mask.sum()) >= 15 and int(right_mask.sum()) >= 15:
            lab_f32 = lab.astype(np.float32)
            c_px = lab_f32[cy0:cy1, c_band0:c_band1][center_mask]
            l_px = lab_f32[cy0:cy1, l_b0:l_b1][left_mask]
            r_px = lab_f32[cy0:cy1, r_b0:r_b1][right_mask]
            c_lab = np.median(c_px, axis=0)
            l_lab = np.median(l_px, axis=0)
            r_lab = np.median(r_px, axis=0)
            s_lab = 0.5 * (l_lab + r_lab)
            de_narrow = float(np.linalg.norm(c_lab - s_lab))
            de_ab = float(np.linalg.norm(c_lab[1:] - s_lab[1:]))
            l_r_sim = float(np.linalg.norm(l_lab - r_lab))
            c_std = float(c_px[:, 0].std())
            s_std = 0.5 * (float(l_px[:, 0].std()) + float(r_px[:, 0].std()))
            cc0, cc1 = max(0, cx_mid - max(2, int(tw * 0.045))), min(w, cx_mid + max(2, int(tw * 0.045)))
            cc_m = upper_m[cy0:cy1, cc0:cc1] > 0
            core_std = float(lab_f32[cy0:cy1, cc0:cc1, 0][cc_m].std()) if int(cc_m.sum()) >= 12 else c_std
            is_striped_center = (core_std >= 22.0) and (c_std >= 1.8 * max(1.0, s_std)) and (c_std >= 45.0)
            if (
                sleeve_length in ("long", "three_quarter")
                and fullbody_archetype == "none"
                and l_r_sim <= 28.0
                and peak_ratio >= 4.2
                and (de_narrow >= 16.0 or de_ab >= 3.8 or is_striped_center)
            ):
                outer_luma = float(s_lab[0]) * (100.0 / 255.0)
                if is_striped_center:
                    top_pattern_override = "striped"
                    hi_lab = np.percentile(c_px, 75, axis=0)
                    top_hex = _bgr_hex(cv2.cvtColor(np.clip(hi_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0])
                else:
                    top_pattern_override = "solid"
                    ic0, ic1 = max(0, cx_mid - max(3, int(tw * 0.22))), min(w, cx_mid + max(3, int(tw * 0.22)))
                    ic_m = upper_m[cy0:cy1, ic0:ic1] > 0
                    if int(ic_m.sum()) >= 20:
                        ic_px = lab_f32[cy0:cy1, ic0:ic1][ic_m]
                        d_ab = np.linalg.norm(ic_px[:, 1:] - s_lab[None, 1:], axis=1)
                        d_l = np.abs(ic_px[:, 0] - s_lab[0])
                        dists = d_ab if de_ab >= 3.8 else (0.5 * d_ab + d_l)
                        k_top = max(10, int(len(ic_px) * 0.25))
                        inner_px = ic_px[np.argsort(dists)[-k_top:]]
                        inner_lab = np.median(inner_px, axis=0)
                    else:
                        inner_lab = c_lab
                    top_hex = _bgr_hex(cv2.cvtColor(np.clip(inner_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0])
                outerwear_hex = _bgr_hex(cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0])
                if top_bot_n > 0.58:
                    outerwear_archetype = "coat_long"
                elif loose_ratio >= 1.12 and outer_luma > 48.0:
                    outerwear_archetype = "cardigan_open"
                else:
                    outerwear_archetype = "blazer_jacket"

        has_collar = _has_structured_collar(img, upper_m, face_bottom)
        if (
            outerwear_archetype == "none"
            and fullbody_archetype == "none"
            and sleeve_length in ("long", "three_quarter")
            and zip_dl >= 11.5
            and peak_ratio >= 2.2
        ):
            has_zipper = True
            has_placket = False
        else:
            has_placket = _has_placket(img, upper_m) or (peak_ratio >= 2.45) or (has_collar and peak_ratio >= 2.15)
        bare_midriff = _bare_midriff_visible(img, masks)
        if sleeve_length == "sleeveless":
            top_archetype = "crop_top" if (hem_length == "cropped" and bare_midriff) else "tank_sleeveless"
            neckline_type = "scoop_tank"
        elif hem_length == "cropped" and bare_midriff:
            top_archetype = "crop_top"
            neckline_type = "crew"
        elif has_zipper:
            top_archetype = "shirt_button_long"
            neckline_type = "zip_collar"
        elif top_bot_n >= 0.56 and fullbody_archetype == "none" and outerwear_archetype == "none":
            top_archetype = "kurta_tunic"
            neckline_type = "collar_button" if has_placket else "crew"
        elif has_placket and outerwear_archetype == "none":
            if sleeve_length in ("long", "three_quarter"):
                top_archetype = "shirt_button_long"
                neckline_type = "collar_button"
            else:
                # Check if placket only spans upper 45% (polo) vs full length (button-down)
                upper_half = upper_m.copy()
                upper_half[u_y0 + int(shirt_h * 0.48) :, :] = 0
                lower_half = upper_m.copy()
                lower_half[: u_y0 + int(shirt_h * 0.48), :] = 0
                if _has_placket(img, upper_half) and not _has_placket(img, lower_half):
                    top_archetype = "polo_shirt"
                    neckline_type = "polo"
                else:
                    top_archetype = "shirt_button_short"
                    neckline_type = "collar_button"
        elif sleeve_length == "long" and loose_ratio > 1.05 and outerwear_archetype == "none":
            # Check hood / scarf / heavy knit
            neck_hood_overlap = int((upper_m[max(0, face_bottom - 4) : min(h, face_bottom + int(ph * 0.04)), :] > 0).sum())
            if (hat_px > 20 or neck_hood_overlap > 24) and top_bot_n >= 0.40:
                top_archetype = "hoodie"
                neckline_type = "hood"
            else:
                top_archetype = "sweater_knit"
                neckline_type = "crew"
        else:
            # Check deep V-neck vs crew
            v_y0 = max(0, face_bottom + 2)
            v_y1 = min(h, v_y0 + max(6, int(ph * 0.11)))
            v_x0 = max(0, cx_mid - max(3, int(shirt_w * 0.12)))
            v_x1 = min(w, cx_mid + max(3, int(shirt_w * 0.12)))
            v_box = upper_m[v_y0:v_y1, v_x0:v_x1]
            v_h = v_box.shape[0]
            v_area = max(1, v_box.size)
            cutout_ratio = float((v_box == 0).sum()) / float(v_area)
            v_mid_r = max(1, v_h // 2)
            upper_cutout_ratio = float((v_box[:v_mid_r, :] == 0).sum()) / float(max(1, v_box[:v_mid_r, :].size))
            lower_cutout_ratio = float((v_box[v_mid_r:, :] == 0).sum()) / float(max(1, v_box[v_mid_r:, :].size))
            if (
                cutout_ratio > 0.42
                or (cutout_ratio > 0.30 and upper_cutout_ratio > lower_cutout_ratio + 0.12 and lower_cutout_ratio > 0.10)
            ) and fullbody_archetype == "none":
                top_archetype = "tshirt_vneck"
                neckline_type = "v_neck"
            else:
                top_archetype = "tshirt_crew"
                neckline_type = "crew"

        if loose_ratio >= 1.18 or top_archetype in ("hoodie", "kurta_tunic") or outerwear_archetype == "coat_long":
            garment_looseness = "oversized" if loose_ratio >= 1.24 else "relaxed"
        elif loose_ratio >= 1.06 or outerwear_archetype != "none":
            garment_looseness = "relaxed"
        elif loose_ratio <= 0.94 or top_archetype in ("tank_sleeveless", "crop_top"):
            garment_looseness = "fitted"
        else:
            garment_looseness = "regular"

    # 4. Bottom archetype (ATR 5=skirt, ATR 6=pants, ATR 12/13=legs)
    bottom_hex = _mask_hex(lab, masks.get("lower_clothes"), _DEFAULT_COLORS["bottom"], l_min=10, l_max=240)
    bottom_archetype = "jeans_straight"
    bottom_mask_for_pat = masks.get("lower_clothes")
    if skirt_px > max(120, int(pants_px * 0.85)) and skirt_m is not None:
        sk_ys = np.flatnonzero((skirt_m > 0).any(axis=1))
        sk_bot_n = (float(sk_ys.max()) - y0) / float(ph) if sk_ys.size else 0.70
        bottom_archetype = "skirt_mini" if sk_bot_n < 0.72 else "skirt_midi_maxi"
        bottom_hex = _mask_hex(lab, skirt_m, _DEFAULT_COLORS["bottom"], l_min=10, l_max=240)
        bottom_mask_for_pat = skirt_m
        if fullbody_archetype == "none":
            hem_length = "mid_thigh" if bottom_archetype == "skirt_mini" else "midi"
    elif pants_px > 40 and pants_m is not None:
        p_ys = np.flatnonzero((pants_m > 0).any(axis=1))
        p_bot_n = (float(p_ys.max()) - y0) / float(ph) if p_ys.size else 0.90
        bottom_hex = _mask_hex(lab, pants_m, _DEFAULT_COLORS["bottom"], l_min=10, l_max=240)
        bottom_mask_for_pat = pants_m
        if p_bot_n < 0.72:
            bottom_archetype = "shorts"
        else:
            thigh_w = max(2.0, _width_at(pants_m, int(y0 + ph * 0.66)))
            ankle_w = _width_at(pants_m, int(y0 + ph * 0.90))
            hem_w = _width_at(pants_m, max(0, int(p_ys.max()) - 3))
            hip_w = max(1.0, _width_at(person, int(y0 + ph * 0.53)))
            ratio = ankle_w / thigh_w
            pat_b = _garment_pattern(delit, pants_m, is_bottom=True)
            b_lab = _hex_to_cie_lab(bottom_hex)
            b_luma = float(b_lab[0])
            b_a, b_b = float(b_lab[1]), float(b_lab[2])
            is_khaki_or_chino = (pat_b != "denim_twill") and (b_b >= 6.0 or (b_luma > 48.0 and b_b > 2.0))
            is_dark_matte = (b_luma < 32.0) and abs(b_a) < 8.0 and abs(b_b) < 8.0
            if thigh_w > hip_w * 1.15 and ratio >= 0.95:
                bottom_archetype = "jeans_wide_leg"
            elif ratio < 0.68:
                bottom_archetype = "leggings" if (is_dark_matte and thigh_w / hip_w < 0.94) else "jeans_skinny"
            elif ratio < 0.80:
                bottom_archetype = "joggers" if (hem_w < ankle_w * 0.88 and garment_looseness in ("relaxed", "oversized")) else "jeans_slim"
            elif ratio < 1.06:
                if top_archetype in ("hoodie",) and pat_b != "denim_twill":
                    bottom_archetype = "joggers"
                elif is_khaki_or_chino or top_archetype in ("shirt_button_short", "shirt_button_long") or outerwear_archetype == "blazer_jacket":
                    bottom_archetype = "chinos_trousers" if pat_b != "denim_twill" else "jeans_straight"
                else:
                    bottom_archetype = "jeans_straight"
            elif ratio < 1.22:
                bottom_archetype = "jeans_bootcut"
            elif ratio < 1.38:
                bottom_archetype = "jeans_relaxed"
            else:
                bottom_archetype = "jeans_wide_leg"

    # 5. Footwear archetype (ATR 9/10 + ATR 12/13 legs overlap)
    footwear_archetype = "sneakers_low"
    footwear_hex = _mask_hex(lab, shoes_m, _DEFAULT_COLORS["footwear"], l_min=10, l_max=240)
    shoes_px = m_px("shoes")
    if shoes_px >= 16 and shoes_m is not None:
        s_ys, s_xs = np.where(shoes_m > 0)
        sy0, sy1 = int(s_ys.min()), int(s_ys.max())
        sx0, sx1 = int(s_xs.min()), int(s_xs.max())
        shoe_h_n = float(sy1 - sy0) / float(ph)
        shoe_box_legs = int((legs_m[sy0 : sy1 + 1, sx0 : sx1 + 1] > 0).sum()) if legs_m is not None else 0
        f_lab = _hex_to_cie_lab(footwear_hex)
        f_luma = float(f_lab[0])
        leg_h = max(8.0, 0.50 * float(ph))
        # Malleolus sits ~9 cm above the sole. Only a shaft continuing up the calf is a boot.
        ankle_y = sy1 - 0.055 * float(ph)
        above_ankle = max(0.0, float(ankle_y - sy0)) / leg_h
        bare_toes = _shoe_shows_bare_skin(img, shoes_m, face_m)
        if above_ankle > 0.07 and shoe_h_n > 0.10:
            footwear_archetype = "boots_ankle"
        elif bare_toes and shoe_box_legs > int(shoes_px * 0.45):
            footwear_archetype = "heels" if (gender != "male" and shoe_h_n > 0.055) else "sandals_flats"
        elif f_luma < 34.0 and (
            top_archetype in ("shirt_button_short", "shirt_button_long", "kurta_tunic")
            or outerwear_archetype == "blazer_jacket"
            or bottom_archetype == "chinos_trousers"
        ):
            footwear_archetype = "loafers_dress"
        else:
            footwear_archetype = "sneakers_low"

    return {
        "top_archetype": top_archetype,
        "outerwear_archetype": outerwear_archetype,
        "bottom_archetype": bottom_archetype,
        "fullbody_archetype": fullbody_archetype,
        "footwear_archetype": footwear_archetype,
        "hijab_detected": bool(hijab_detected),
        "headwear_eyewear": headwear_eyewear,
        "sleeve_length": sleeve_length,
        "neckline_type": neckline_type,
        "hem_length": hem_length,
        "garment_looseness": garment_looseness,
        "declothing_offset_applied_cm": {"chest": 0.0, "waist": 0.0, "hip": 0.0, "thigh": 0.0},
        "colors": {
            "top_hex": top_hex,
            "outerwear_hex": outerwear_hex,
            "bottom_hex": bottom_hex,
            "fullbody_hex": fullbody_hex,
            "footwear_hex": footwear_hex,
            "headwear_hex": headwear_hex,
        },
        "patterns": {
            "top": top_pattern_override or _garment_pattern(delit, upper_m, is_bottom=False),
            "outerwear": _garment_pattern(delit, upper_m, is_bottom=False) if outerwear_archetype != "none" else "none",
            "bottom": _garment_pattern(delit, bottom_mask_for_pat, is_bottom=True),
            "fullbody": _garment_pattern(delit, dress_m, is_bottom=False) if fullbody_archetype != "none" else "none",
        },
        "has_zipper": bool(has_zipper),
        "has_belt": has_belt,
        "has_bag": has_bag,
        "has_scarf": has_scarf,
    }


def _compute_declothing_offsets(
    detected_outfit: Dict[str, Any],
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> tuple[Dict[str, float], float]:
    """Subtract realistic fabric air-gap ease (2-10 cm) & reduce silhouette fusion weight for loose garments."""
    top = str(detected_outfit.get("top_archetype") or "tshirt_crew")
    outer = str(detected_outfit.get("outerwear_archetype") or "none")
    bottom = str(detected_outfit.get("bottom_archetype") or "jeans_straight")
    fullbody = str(detected_outfit.get("fullbody_archetype") or "none")
    looseness = str(detected_outfit.get("garment_looseness") or "regular")

    has_bag = bool(detected_outfit.get("has_bag")) or (
        masks is not None and masks.get("bag") is not None and int((masks["bag"] > 0).sum()) >= 60
    )
    has_scarf = bool(detected_outfit.get("has_scarf")) or (
        masks is not None and masks.get("scarf") is not None and int((masks["scarf"] > 0).sum()) >= 35
    )

    chest_off = 0.0
    waist_off = 0.0
    hip_off = 0.0
    thigh_off = 0.0
    is_loose = False

    if top in ("hoodie", "sweater_knit"):
        chest_off += 4.5
        waist_off += 5.5
        is_loose = True
    elif top == "kurta_tunic":
        chest_off += 4.0
        waist_off += 6.0
        hip_off += 5.0
        is_loose = True
    elif looseness in ("relaxed", "oversized"):
        chest_off += 2.5
        waist_off += 3.0

    if outer == "coat_long":
        chest_off += 5.5
        waist_off += 7.0
        hip_off += 7.5
        thigh_off += 6.5
        is_loose = True
    elif outer in ("blazer_jacket", "denim_leather_jacket", "cardigan_open"):
        chest_off += 4.5
        waist_off += 5.0
        hip_off += 3.0
        is_loose = True

    if fullbody in ("dress_mini", "dress_midi_aline", "dress_maxi"):
        chest_off = max(chest_off, 2.5)
        waist_off = max(waist_off, 5.0)
        hip_off = max(hip_off, 7.5)
        thigh_off = max(thigh_off, 8.5)
        is_loose = True
    elif fullbody == "dress_bodycon":
        waist_off = max(waist_off, 1.5)
        hip_off = max(hip_off, 1.5)

    if bottom in ("skirt_mini", "skirt_midi_maxi"):
        hip_off = max(hip_off, 7.0)
        thigh_off = max(thigh_off, 8.5)
        is_loose = True
    elif bottom in ("jeans_wide_leg", "jeans_relaxed", "joggers"):
        hip_off = max(hip_off, 3.5)
        thigh_off = max(thigh_off, 5.5)
        is_loose = True
    elif bottom == "chinos_trousers":
        hip_off = max(hip_off, 2.0)
        thigh_off = max(thigh_off, 2.5)

    if has_bag:
        waist_off += 2.0
        hip_off += 2.0
        is_loose = True
    if has_scarf:
        chest_off += 2.5
        is_loose = True

    offsets = {
        "chest": round(_clamp(chest_off, 0.0, 10.0), 1),
        "waist": round(_clamp(waist_off, 0.0, 10.0), 1),
        "hip": round(_clamp(hip_off, 0.0, 10.0), 1),
        "thigh": round(_clamp(thigh_off, 0.0, 10.0), 1),
    }
    if is_loose:
        fusion_weight = 0.15
    elif looseness == "fitted":
        fusion_weight = 0.36
    else:
        fusion_weight = 0.26
    return offsets, fusion_weight


def _top_id_from_outfit(outfit: Dict[str, Any]) -> str:
    top = outfit.get("top_archetype", "tshirt_crew")
    loose = outfit.get("garment_looseness", "regular")
    sleeve = outfit.get("sleeve_length", "short")
    if top in ("tank_sleeveless", "crop_top"):
        return "tank_top"
    if top in ("shirt_button_short", "shirt_button_long", "polo_shirt"):
        return "button_shirt"
    if top in ("hoodie", "sweater_knit", "kurta_tunic"):
        return "hoodie_sweater"
    if sleeve == "long":
        return "longsleeve_tee"
    if loose in ("relaxed", "oversized"):
        return "tshirt_relaxed"
    return "tshirt_fitted"


def _bottom_cut_from_outfit(outfit: Dict[str, Any]) -> str:
    bottom = outfit.get("bottom_archetype", "jeans_straight")
    mapping = {
        "jeans_skinny": "skinny",
        "leggings": "skinny",
        "jeans_slim": "slim",
        "jeans_straight": "straight",
        "chinos_trousers": "straight",
        "shorts": "straight",
        "skirt_mini": "straight",
        "skirt_midi_maxi": "straight",
        "jeans_bootcut": "bootcut",
        "jeans_relaxed": "relaxed",
        "joggers": "relaxed",
        "jeans_wide_leg": "wide",
    }
    return mapping.get(bottom, "straight")


def _footwear_id_from_outfit(outfit: Dict[str, Any]) -> str:
    fw = outfit.get("footwear_archetype", "sneakers_low")
    mapping = {
        "boots_ankle": "with_boots",
        "heels": "heels",
        "loafers_dress": "dress",
        "sandals_flats": "sneakers",
        "sneakers_low": "sneakers",
    }
    return mapping.get(fw, "sneakers")


def _measure_image(img: np.ndarray) -> tuple[Dict[str, np.ndarray], Dict[str, float], int, int, bool]:
    small, _scale = _downscale(img)
    kpts_raw = _raw_keypoints(small)
    masks = _segment(small, kpts_raw=kpts_raw)
    y0, y1 = _person_span(masks)
    kpts = _keypoints_from_raw(kpts_raw, small.shape[0])
    levels = _refine_levels(masks["person"], masks.get("face"), y0, y1, _levels_from(y0, y1, kpts), bool(kpts))
    widths = _widths(masks["person"], y0, y1, levels)
    return masks, widths, y0, y1, _trusted(masks, y0, y1)


def _body_shape(waist: float, hip: float, gender: str) -> str:
    ratio = waist / max(1.0, hip)
    male = gender == "male"
    if ratio < 0.76:
        return "athletic" if male else "hourglass"
    if ratio > 0.88:
        return "broad" if male else "apple"
    return "balanced"


def _scan_colors(colors: Dict[str, str]) -> Dict[str, str]:
    return {key: colors[key] for key in _SCAN_COLOR_KEYS}


def _fallback_scan(
    height_cm: float,
    weight_kg: Optional[float],
    gender: str,
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        height = float(height_cm)
    except (TypeError, ValueError):
        height = 170.0
    if not math.isfinite(height) or height <= 0:
        height = 170.0
    gender_key = _gender_key(gender)
    coupled = compute_coupled_proportions(
        gender=gender_key,
        height_cm=height,
        weight_kg=weight_kg,
        age=age,
        body_shape=body_shape,
    )
    meas = coupled.measurement_dict()
    colors = {key: _DEFAULT_COLORS[key] for key in _SCAN_COLOR_KEYS}
    return {
        "estimated_measurements": meas,
        "body_shape": coupled.body_shape,
        "skin_tone_hex": colors["skin"],
        "fitzpatrick_type": _fitzpatrick_type(colors["skin"]),
        "detected_outfit": _default_detected_outfit(),
        "pose_quality": {"front_yaw_deg": 0.0, "arm_pose": "relaxed", "occlusion_flags": []},
        "anthropometry_report": {**coupled.to_dict(), "shoulder_hip_ratio": coupled.shr},
        "extracted_colors": colors,
        "confidence_score": 0.78,
    }


def _apply_declothing_to_photo(photo: Dict[str, float], offsets: Dict[str, float]) -> Dict[str, float]:
    out = dict(photo)
    for short_key, cm_key in (("chest", "chest_cm"), ("waist", "waist_cm"), ("hip", "hip_cm"), ("thigh", "thigh_cm")):
        if cm_key in out and out[cm_key] > 0:
            off = float(offsets.get(short_key, 0.0) or 0.0)
            out[cm_key] = max(35.0, float(out[cm_key]) - max(0.0, off))
    return out


def _analyze_decoded(
    original: np.ndarray,
    side: Optional[np.ndarray],
    gender: str,
    meas: Dict[str, float],
    supplied_keys: Optional[set[str]] = None,
    *,
    back: Optional[np.ndarray] = None,
    weight_kg: Optional[float] = None,
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
) -> Dict[str, Any]:
    small, scale = _downscale(original)
    kpts_raw = _raw_keypoints(small)
    masks = _segment(small, kpts_raw=kpts_raw)
    y0, y1 = _person_span(masks)
    trusted = _trusted(masks, y0, y1)
    kpts = _keypoints_from_raw(kpts_raw, small.shape[0])
    levels = _refine_levels(masks["person"], masks.get("face"), y0, y1, _levels_from(y0, y1, kpts), bool(kpts))
    raw_widths = _widths(masks["person"], y0, y1, levels) if trusted else None
    side_widths = None
    side_masks = None
    side_ok = False
    if side is not None and _usable(side):
        try:
            side_masks, side_widths, _sy0, _sy1, side_ok = _measure_image(side)
            if not side_ok:
                side_widths = None
                side_masks = None
        except Exception:
            side_widths = None
            side_masks = None

    # A back photograph is not interchangeable with a side photograph for body
    # depth, but it is the only trustworthy source for back garment/hair detail.
    # Keep it in its own analysis branch so a bad back image cannot corrupt the
    # front/side anthropometry fit.
    back_masks = None
    back_ok = False
    if back is not None and _usable(back):
        try:
            back_masks, _back_widths, _by0, _by1, back_ok = _measure_image(back)
            if not back_ok:
                back_masks = None
        except Exception:
            back_masks = None

    face_profile, side_profile = _side_profile_metrics(side_masks, side_widths, raw_widths)
    box = _face_box(small, masks, y0, y1) if trusted or int((masks.get("face", np.zeros((1, 1))) > 0).sum()) >= 80 else None
    raw_pts = None
    named = None
    tddfa_info = None
    if box is not None:
        named, raw_pts = _onnx_face_all(small, box)
        if named is None:
            named = _box_points(box)
            _eye_override(small, box, named)
        tddfa_info = predict_3ddfa_pose_and_shape(small, box)
        if tddfa_info is not None:
            face_profile["head_pose"] = tddfa_info

    if raw_widths is not None:
        widths, pose_quality = _normalize_pose_measurements(
            masks["person"],
            masks,
            raw_widths,
            kpts_raw,
            levels,
            y0,
            y1,
            tddfa_info=tddfa_info,
            gender=gender,
        )
    else:
        widths = None
        pose_quality = {"front_yaw_deg": 0.0, "arm_pose": "relaxed", "occlusion_flags": []}

    depth = _depth_ratio(widths, side_widths) if widths else None
    colors = _colors(small, masks, [named["eye_l"], named["eye_r"]] if named else None)
    if raw_pts is not None:
        colors["eye"] = _sample_iris_hex(small, raw_pts, colors["skin"], colors["eye"])
    brow_metrics = _brow_metrics(small, raw_pts, gender)
    facial_hair = _facial_hair_metrics(small, raw_pts, gender, colors["hair"])
    face_crop_png, face_parse_mask_png, parsed_meta, face_hair_mask_png = _face_crop_and_mask(original, box, scale)
    if parsed_meta is not None:
        p_skin = parsed_meta.get("parsed_skin_hex")
        if (
            p_skin
            and not parsed_meta.get("is_sunglasses")
            and _hex_luma(p_skin) >= 58.0
            and (parsed_meta.get("has_glasses") or float(parsed_meta.get("hair_occlusion_frac") or 0.0) > 0.04)
        ):
            colors["skin"] = _clamp_skin_hex(p_skin) if "_clamp_skin_hex" in globals() else p_skin
        if tddfa_info is not None:
            parsed_meta["head_pose"] = tddfa_info
        brow_metrics["hairline_to_brow_frac"] = parsed_meta.get("hairline_to_brow_frac", 0.32)
        brow_metrics["brows_occluded"] = bool(parsed_meta.get("brows_occluded", False))
        brow_metrics["brow_occlusion_reason"] = parsed_meta.get("brow_occlusion_reason", "none")
        if parsed_meta.get("is_sunglasses"):
            pose_quality["occlusion_flags"].append("sunglasses")
        if parsed_meta.get("brow_occlusion_reason") == "bangs":
            pose_quality["occlusion_flags"].append("bangs")

    detected_outfit = _detect_outfit(
        small,
        masks,
        y0,
        y1,
        gender,
        kpts_raw=kpts_raw,
        parsed_meta=parsed_meta,
    )
    minimally_clothed = _is_minimally_clothed_reference(small, masks, y0, y1)
    if minimally_clothed:
        # A body-scan reference is for fitting anatomy, not for copying its
        # underwear as an oversized garment. Render a clean, fitted baseline
        # outfit unless the client explicitly selects a catalog look.
        detected_outfit = _default_detected_outfit()
        detected_outfit["footwear_archetype"] = "sneakers_low"
        detected_outfit["garment_looseness"] = "fitted"
        detected_outfit["reference_body_scan"] = True
        declothing_offsets = {"chest": 0.0, "waist": 0.0, "hip": 0.0, "thigh": 0.0}
        fusion_weight = 0.42
    else:
        declothing_offsets, fusion_weight = _compute_declothing_offsets(detected_outfit, masks=masks)
    detected_outfit["declothing_offset_applied_cm"] = declothing_offsets
    pose_quality["minimal_clothing_reference"] = minimally_clothed
    if detected_outfit.get("has_bag"):
        pose_quality["occlusion_flags"].append("bag_occluded")

    photo = _photo_cm(widths, depth, meas["height_cm"]) if widths else {}
    obs = _apply_declothing_to_photo(photo, declothing_offsets) if photo else {}
    if (
        "waist_cm" in obs
        and "hip_cm" in obs
        and obs["hip_cm"] > 40.0
        and (obs["waist_cm"] / obs["hip_cm"]) > (1.06 if gender == "male" else 0.95)
    ):
        obs.pop("waist_cm", None)
    if side_profile:
        if "chest_depth_dev" in side_profile:
            obs["chest_depth_ratio"] = _clamp(0.70 + float(side_profile["chest_depth_dev"]) / 2.6, 0.55, 0.88)
        if "waist_depth_dev" in side_profile:
            obs["waist_depth_ratio"] = _clamp(0.72 + float(side_profile["waist_depth_dev"]) / 2.6, 0.58, 0.90)
        if "hip_depth_dev" in side_profile:
            obs["hip_depth_ratio"] = _clamp(0.70 + float(side_profile["hip_depth_dev"]) / 2.6, 0.55, 0.88)
    supplied_set = set(supplied_keys or ())
    for k in supplied_set:
        if k in meas and k != "height_cm":
            obs[k] = float(meas[k])

    coupled = compute_coupled_proportions(
        gender=gender,
        height_cm=meas["height_cm"],
        weight_kg=weight_kg,
        age=age,
        body_shape=body_shape,
        observations=obs or None,
        fusion_weights=fusion_weight if trusted else 0.0,
        supplied_keys=supplied_set,
    )
    fused = dict(coupled.measurement_dict())
    # Preserve exact caller-supplied key compatibility while staying physiologically coupled
    for k in MEAS_KEYS:
        if k not in fused and k in meas:
            fused[k] = round(float(meas[k]), 1)

    non_pants_bottom = detected_outfit["fullbody_archetype"] != "none" or detected_outfit["bottom_archetype"] in (
        "skirt_mini",
        "skirt_midi_maxi",
        "shorts",
    )
    if non_pants_bottom:
        colors["bottom"] = _DEFAULT_COLORS["bottom"]
    else:
        colors["bottom"] = detected_outfit["colors"]["bottom_hex"] or colors["bottom"]
    if detected_outfit["colors"].get("top_hex"):
        colors["top"] = detected_outfit["colors"]["top_hex"]
    if detected_outfit["colors"].get("footwear_hex"):
        colors["footwear"] = detected_outfit["colors"]["footwear_hex"]

    hair_id = "hijab" if detected_outfit["hijab_detected"] else _pick(
        _classify_hair(small, masks, y0, y1, gender, (kpts or {}).get("shoulder")),
        HAIR_IDS,
        _neutral_assets(gender)["hair_id"],
    )
    assets = {
        "hair_id": hair_id,
        "top_id": _pick(_top_id_from_outfit(detected_outfit), TOP_IDS, "tshirt_fitted"),
        "bottom_cut": "straight" if non_pants_bottom else _pick(_bottom_cut_from_outfit(detected_outfit), BOTTOM_IDS, "straight"),
        "footwear_id": _footwear_id_from_outfit(detected_outfit),
        "eyebrow_id": brow_metrics["eyebrow_id"],
    }
    top_crop_png = _garment_crop_png(original, masks.get("upper_clothes"), colors["top"], is_pants=False)
    bottom_crop_png = (
        None
        if non_pants_bottom
        else _garment_crop_png(original, masks.get("lower_clothes"), colors["bottom"], is_pants=True)
    )
    side_top_crop_png = (
        _garment_crop_png(side, side_masks.get("upper_clothes"), colors["top"], is_pants=False)
        if side is not None and side_ok and side_masks is not None
        else None
    )
    side_bottom_crop_png = (
        _garment_crop_png(side, side_masks.get("lower_clothes"), colors["bottom"], is_pants=True)
        if side is not None and side_ok and side_masks is not None and not non_pants_bottom
        else None
    )
    back_top_crop_png = (
        _garment_crop_png(back, back_masks.get("upper_clothes"), colors["top"], is_pants=False)
        if back is not None and back_ok and back_masks is not None
        else None
    )
    back_bottom_crop_png = (
        _garment_crop_png(back, back_masks.get("lower_clothes"), colors["bottom"], is_pants=True)
        if back is not None and back_ok and back_masks is not None and not non_pants_bottom
        else None
    )
    pose_quality["source_views"] = {
        "front": True,
        "side": bool(side_ok),
        "back": bool(back_ok),
    }
    face_asymmetry = _face_asymmetry_metrics(raw_pts, head_pose=tddfa_info)
    face_profile["asymmetry"] = face_asymmetry
    face_landmarks = _face_crop_landmarks(original.shape, box, scale, named, raw_pts=raw_pts)
    parsing = parsed_meta if isinstance(parsed_meta, dict) else {}
    glasses = masks.get("sunglasses")
    pose_quality["face_reference_quality"] = _face_reference_quality(
        face_landmarks, tddfa_info, has_crop=bool(face_crop_png),
        occluded=bool(
            parsing.get("is_sunglasses") or parsing.get("has_glasses")
            or float(parsing.get("hair_occlusion_frac") or 0.0) > 0.18
            or (glasses is not None and np.count_nonzero(glasses) >= 16)
        ),
    )
    return {
        "body_morphs": _body_morphs(fused, gender, widths, depth, coupled=coupled),
        "face_morphs": _face_morphs(named, raw_pts=raw_pts, head_pose=tddfa_info, parsed_meta=parsed_meta),
        "face_asymmetry": face_asymmetry,
        "face_profile": face_profile,
        "side_profile": side_profile,
        "selected_assets": assets,
        "colors": colors,
        "measurements": fused,
        "body_shape": coupled.body_shape,
        "fitzpatrick_type": _fitzpatrick_type(colors["skin"]),
        "detected_outfit": detected_outfit,
        "pose_quality": pose_quality,
        "anthropometry_report": {**coupled.to_dict(), "shoulder_hip_ratio": coupled.shr},
        "face_crop_png": face_crop_png,
        "face_parse_mask_png": face_parse_mask_png,
        "face_hair_mask_png": face_hair_mask_png,
        "face_parsing": parsed_meta,
        "face_landmarks": face_landmarks,
        "brow_metrics": brow_metrics,
        "facial_hair": facial_hair,
        "top_crop_png": top_crop_png,
        "bottom_crop_png": bottom_crop_png,
        "side_top_crop_png": side_top_crop_png,
        "side_bottom_crop_png": side_bottom_crop_png,
        "back_top_crop_png": back_top_crop_png,
        "back_bottom_crop_png": back_bottom_crop_png,
    }


def analyze_user_photo(
    photo_bytes: bytes,
    side_photo_bytes: Optional[bytes],
    gender: str,
    measurements: Dict[str, float],
    *,
    back_photo_bytes: Optional[bytes] = None,
    face_photo_bytes: Optional[bytes] = None,
    weight_kg: Optional[float] = None,
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
    body_reference=None,
    face_reference=None,
) -> Dict[str, Any]:

    gender_key = "female"
    meas: Optional[Dict[str, float]] = None
    supplied = False
    eff_weight = weight_kg

    # ---------------------------------------------------------
    # 1. Resolve weight
    # ---------------------------------------------------------
    if eff_weight is None and isinstance(measurements, dict):
        try:
            w_raw = measurements.get("weight_kg")

            if w_raw not in (None, ""):
                eff_weight = float(w_raw)

        except (TypeError, ValueError):
            eff_weight = None

    try:
        # -----------------------------------------------------
        # 2. Normalize input data
        # -----------------------------------------------------
        gender_key = _gender_key(gender)

        supplied = _caller_supplied(measurements)

        supplied_keys = (
            {
                key
                for key in MEAS_KEYS
                if isinstance(measurements, dict)
                and measurements.get(key) not in (None, "")
            }
            if supplied
            else set()
        )

        meas = _coerce_measurements(measurements, gender_key)

        # -----------------------------------------------------
        # 3. Decode body reference images
        # -----------------------------------------------------
        front = _decode(photo_bytes) if photo_bytes else None

        side = (
            _decode(side_photo_bytes)
            if side_photo_bytes
            else None
        )

        back = (
            _decode(back_photo_bytes)
            if back_photo_bytes
            else None
        )

        # Remove invalid images
        if not _usable(front):
            front = None

        if not _usable(side):
            side = None

        if not _usable(back):
            back = None

        # Keep decoded body reference available for downstream use
        body_reference = front

        # -----------------------------------------------------
        # 4. Decode dedicated face reference
        # -----------------------------------------------------
        portrait = (
            _decode(face_photo_bytes)
            if face_photo_bytes
            else None
        )

        if not _usable(portrait):
            portrait = None

        face_reference = portrait

        # -----------------------------------------------------
        # 5. Analyze body reference
        # -----------------------------------------------------
        if front is not None:

            result = _analyze_decoded(
                front,
                side,
                gender_key,
                meas,
                supplied_keys=supplied_keys,
                back=back,
                weight_kg=eff_weight,
                age=age,
                body_shape=body_shape,
            )

        else:
            # No valid body photo.
            # Preserve supplied measurements and generate
            # neutral body analysis instead of failing.
            result = _neutral_analysis(
                gender_key,
                meas,
                supplied,
                weight_kg=eff_weight,
                age=age,
                body_shape=body_shape,
            )

            result.setdefault("pose_quality", {})
            result["pose_quality"]["body_reference"] = "unavailable"

        # -----------------------------------------------------
        # 6. Analyze dedicated face reference
        # -----------------------------------------------------
        if face_reference is not None:

            try:
                portrait_result = _analyze_decoded(
                    face_reference,
                    None,
                    gender_key,
                    meas,
                    supplied_keys=supplied_keys,
                    weight_kg=eff_weight,
                    age=age,
                    body_shape=body_shape,
                )

                # Only copy face-related information.
                # Do not overwrite body measurements or body morphs.
                face_keys = (
                    "face_morphs",
                    "face_asymmetry",
                    "face_profile",
                    "face_crop_png",
                    "face_parse_mask_png",
                    "face_hair_mask_png",
                    "face_parsing",
                    "face_landmarks",
                    "brow_metrics",
                    "facial_hair",
                )

                portrait_quality = (portrait_result.get("pose_quality") or {}).get("face_reference_quality") or {}
                portrait_assets = portrait_result.get("selected_assets") or {}
                body_assets = result.get("selected_assets") or {}
                portrait_has_sunglasses = (
                    (portrait_result.get("detected_outfit") or {}).get("headwear_eyewear") == "sunglasses"
                    or (
                        portrait_quality.get("reason") == "occluded_face"
                        and (result.get("detected_outfit") or {}).get("headwear_eyewear") == "sunglasses"
                    )
                )
                # Sunglasses conceal landmarks around the eyes but leave the hair visible.
                if (
                    gender_key == "male"
                    and portrait_quality.get("landmark_count", 0) >= 12
                    and (portrait_quality.get("usable") or portrait_has_sunglasses)
                    and portrait_assets.get("hair_id") in ("short_curly_3b", "long_curly")
                    and body_assets.get("hair_id") in (
                        "short_crop", "textured_fringe_1a", "short_fade_wavy_2b",
                    )
                ):
                    body_assets["hair_id"] = "short_curly_3b"
                if portrait_quality.get("usable"):

                    for key in face_keys:
                        result[key] = portrait_result.get(key)

                    # Use portrait colors for face-specific appearance.
                    portrait_colors = portrait_result.get("colors") or {}

                    result.setdefault("colors", {})

                    for color_key in ("skin", "hair", "eye"):

                        value = portrait_colors.get(color_key)

                        if (
                            isinstance(value, str)
                            and value.startswith("#")
                        ):
                            result["colors"][color_key] = value

                    result.setdefault("pose_quality", {})

                    result["pose_quality"]["face_reference"] = (
                        "dedicated_portrait"
                    )
                    result["pose_quality"]["face_reference_quality"] = portrait_quality

                else:
                    result.setdefault("pose_quality", {})

                    result["pose_quality"]["face_reference"] = (
                        "portrait_unsuitable"
                    )

            except Exception:
                # Face analysis failure should not destroy
                # the successfully analyzed body result.
                logger.exception(
                    "Dedicated face photo analysis failed"
                )

                result.setdefault("pose_quality", {})

                result["pose_quality"]["face_reference"] = (
                    "analysis_failed"
                )

        else:
            result.setdefault("pose_quality", {})

            result["pose_quality"]["face_reference"] = (
                "portrait_unsuitable" if face_photo_bytes else "not_provided"
            )

        # -----------------------------------------------------
        # 7. Record body reference status
        # -----------------------------------------------------
        if body_reference is not None:
            result.setdefault("pose_quality", {})

            result["pose_quality"]["body_reference"] = (
                "front_photo"
            )

        # -----------------------------------------------------
        # 8. Return final analysis
        # -----------------------------------------------------
        return result

    except Exception:

        logger.exception(
            "Avatar body and face photo analysis failed"
        )

        if meas is None:
            meas = _coerce_measurements(
                measurements
                if isinstance(measurements, dict)
                else None,
                gender_key,
            )

        return _neutral_analysis(
            gender_key,
            meas,
            supplied,
            weight_kg=eff_weight,
            age=age,
            body_shape=body_shape,
        )
def estimate_measurements_from_scan(
    front_bytes: Optional[bytes],
    side_bytes: Optional[bytes],
    height_cm: float = 170.0,
    weight_kg: Optional[float] = None,
    gender: str = "female",
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        height = float(height_cm)
    except (TypeError, ValueError):
        height = 170.0
    if not math.isfinite(height) or height <= 0:
        height = 170.0
    gender_key = _gender_key(gender)
    try:
        has_front = bool(front_bytes)
        has_side = bool(side_bytes)
        confidence = 0.88 if (has_front and has_side) else (0.85 if has_front else 0.78)
        colors = {key: _DEFAULT_COLORS[key] for key in _SCAN_COLOR_KEYS}
        detected_outfit = _default_detected_outfit()
        pose_quality = {"front_yaw_deg": 0.0, "arm_pose": "relaxed", "occlusion_flags": []}
        obs: Dict[str, float] = {}
        fusion_weight = 0.0
        front = _decode(front_bytes)
        if _usable(front):
            assert front is not None
            small, _scale = _downscale(front)
            kpts_raw = _raw_keypoints(small)
            masks = _segment(small, kpts_raw=kpts_raw)
            y0, y1 = _person_span(masks)
            trusted = _trusted(masks, y0, y1)
            colors = _scan_colors(_colors(small, masks, None))
            box = _face_box(small, masks, y0, y1)
            tddfa_info = predict_3ddfa_pose_and_shape(small, box) if box is not None else None
            detected_outfit = _detect_outfit(small, masks, y0, y1, gender_key, kpts_raw=kpts_raw)
            declothing_offsets, fusion_weight = _compute_declothing_offsets(detected_outfit, masks=masks)
            detected_outfit["declothing_offset_applied_cm"] = declothing_offsets

            side_widths = None
            side = _decode(side_bytes) if side_bytes else None
            if _usable(side):
                try:
                    assert side is not None
                    _sm, side_widths, _a, _b, side_ok = _measure_image(side)
                    if not side_ok:
                        side_widths = None
                except Exception:
                    side_widths = None
            if trusted:
                kpts = _keypoints_from_raw(kpts_raw, small.shape[0])
                levels = _refine_levels(
                    masks["person"], masks.get("face"), y0, y1, _levels_from(y0, y1, kpts), bool(kpts)
                )
                raw_widths = _widths(masks["person"], y0, y1, levels)
                widths, pose_quality = _normalize_pose_measurements(
                    masks["person"],
                    masks,
                    raw_widths,
                    kpts_raw,
                    levels,
                    y0,
                    y1,
                    tddfa_info=tddfa_info,
                    gender=gender_key,
                )
                depth = _depth_ratio(widths, side_widths)
                photo = _photo_cm(widths, depth, height)
                obs = _apply_declothing_to_photo(photo, declothing_offsets)
                if (
                    "waist_cm" in obs
                    and "hip_cm" in obs
                    and obs["hip_cm"] > 40.0
                    and (obs["waist_cm"] / obs["hip_cm"]) > (1.06 if gender_key == "male" else 0.95)
                ):
                    obs.pop("waist_cm", None)
            else:
                fusion_weight = 0.0
        coupled = compute_coupled_proportions(
            gender=gender_key,
            height_cm=height,
            weight_kg=weight_kg,
            age=age,
            body_shape=body_shape,
            observations=obs or None,
            fusion_weights=fusion_weight,
        )
        return {
            "estimated_measurements": coupled.measurement_dict(),
            "body_shape": coupled.body_shape,
            "skin_tone_hex": colors["skin"],
            "fitzpatrick_type": _fitzpatrick_type(colors["skin"]),
            "detected_outfit": detected_outfit,
            "pose_quality": pose_quality,
            "anthropometry_report": {**coupled.to_dict(), "shoulder_hip_ratio": coupled.shr},
            "extracted_colors": colors,
            "confidence_score": float(confidence),
        }
    except Exception:
        return _fallback_scan(height, weight_kg, gender_key, age=age, body_shape=body_shape)


if __name__ == "__main__":
    female = analyze_user_photo(b"bad-photo", None, "female", {})
    assert female["selected_assets"]["hair_id"] == "layered_shoulder_waves_2c"
    assert female["selected_assets"]["top_id"] == "tshirt_fitted"
    assert female["selected_assets"]["footwear_id"] == "sneakers"
    assert female["face_crop_png"] is None
    assert all(value == 0.0 for value in female["face_morphs"].values())
    tiny = np.zeros((8, 8, 3), np.uint8)
    ok, buf = cv2.imencode(".png", tiny)
    assert ok
    male = analyze_user_photo(buf.tobytes(), None, "male", {"height_cm": 180.0})
    assert male["selected_assets"]["hair_id"] == "short_crop"
    assert male["face_crop_png"] is None
    scan = estimate_measurements_from_scan(None, None, height_cm=168, weight_kg=62, gender="female")
    assert scan["estimated_measurements"]["height_cm"] == 168.0
    assert 50.0 < scan["estimated_measurements"]["waist_cm"] < 120.0
    hands = np.zeros((20, 90), np.uint8)
    hands[10, 4:12] = 255
    hands[10, 30:58] = 255
    hands[10, 76:84] = 255
    torso = _torso_width(hands, 10, 0, 44.0)
    assert 24.0 <= torso <= 30.0, torso
    assert _depth_ratio({"chest": 0.30}, {"chest": 0.29}) is None
    assert abs(_depth_ratio({"chest": 0.30}, {"chest": 0.20}) - 0.6667) < 0.02
    blank = np.zeros((220, 80, 3), np.uint8)
    body = np.zeros((220, 80), np.uint8)
    body[8:200, 28:52] = 255
    shoulder_hair = np.zeros_like(body)
    shoulder_hair[8:54, 24:56] = 255
    bob_hair = np.zeros_like(body)
    bob_hair[8:44, 24:56] = 255
    assert _classify_hair(blank, {"hair": shoulder_hair, "person": body}, 8, 200, "female") == "shoulder_straight"
    assert _classify_hair(blank, {"hair": bob_hair, "person": body}, 8, 200, "female") == "bob"
    assert _classify_hair(blank, {"hair": bob_hair, "person": body}, 8, 200, "female", shoulder_y=44) == "shoulder_straight"
    print("vision_analyzer ok", scan["estimated_measurements"]["waist_cm"])
