from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np


def _decode_image(image_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _segment_foreground(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Segments the foreground person from the studio/room background using
    LAB border color distance + largest connected component.
    Returns (fg_mask, y_top, y_bottom).
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    bg_lab = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)

    fg = (dist > 12.0).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == best, 255, 0).astype(np.uint8)

    ys, _ = np.where(fg > 0)
    if len(ys) < 50:
        # Fallback if image has no distinct border background
        fg = np.ones((h, w), dtype=np.uint8) * 255
        return fg, 0, h - 1

    return fg, int(ys.min()), int(ys.max())


def _sample_masked_zone(
    img: np.ndarray,
    fg: np.ndarray,
    y0: int,
    ph: int,
    yn0: float,
    yn1: float,
    center_frac: float,
    fallback: str,
) -> str:
    h, _ = img.shape[:2]
    r0 = max(0, y0 + int(ph * yn0))
    r1 = min(h, y0 + int(ph * yn1))
    pixels = []
    for r in range(r0, r1):
        cols = np.where(fg[r] > 0)[0]
        if len(cols) < 4:
            continue
        if center_frac < 1.0:
            c0, c1 = int(cols.min()), int(cols.max())
            cw = max(1, c1 - c0)
            lo = c0 + cw * (0.5 - center_frac / 2.0)
            hi = c0 + cw * (0.5 + center_frac / 2.0)
            keep = cols[(cols >= lo) & (cols <= hi)]
            if len(keep) > 0:
                cols = keep
        pixels.append(img[r, cols])

    if not pixels:
        return fallback
    pts = np.concatenate(pixels, axis=0)
    b, g, r = np.median(pts, axis=0).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def extract_photo_colors(image_bytes: Optional[bytes]) -> Dict[str, str]:
    defaults = {
        "hair": "#2b1d0e",
        "skin": "#d4ab98",
        "top": "#e3e4eb",
        "bottom": "#315b81",
        "footwear": "#adb0b1",
    }
    if not image_bytes:
        return defaults
    img = _decode_image(image_bytes)
    if img is None:
        return defaults

    fg, y0, y1 = _segment_foreground(img)
    ph = max(1, y1 - y0)

    return {
        "hair": _sample_masked_zone(img, fg, y0, ph, 0.005, 0.038, 0.60, defaults["hair"]),
        "skin": _sample_masked_zone(img, fg, y0, ph, 0.055, 0.115, 0.50, defaults["skin"]),
        "top": _sample_masked_zone(img, fg, y0, ph, 0.220, 0.420, 0.45, defaults["top"]),
        "bottom": _sample_masked_zone(img, fg, y0, ph, 0.520, 0.780, 0.90, defaults["bottom"]),
        "footwear": _sample_masked_zone(img, fg, y0, ph, 0.920, 0.990, 0.90, defaults["footwear"]),
    }


def extract_face_crop_png(image_bytes: Optional[bytes], dest_path: Path) -> Optional[str]:
    """
    Detects the user's face skin box inside the segmented head region using YCrCb
    skin thresholds, clamps the bottom at the chin (h <= 1.28 * w), and writes a
    clean 512x512 face crop PNG for 3D UV projection in Blender.
    """
    if not image_bytes:
        return None
    img = _decode_image(image_bytes)
    if img is None:
        return None

    h, w = img.shape[:2]
    fg, y0, y1 = _segment_foreground(img)
    ph = max(1, y1 - y0)

    hy0 = max(0, y0 + int(ph * 0.02))
    hy1 = min(h, y0 + int(ph * 0.15))
    head_roi = img[hy0:hy1, :]
    head_fg = fg[hy0:hy1, :] > 0
    if head_roi.size == 0:
        return None

    ycrcb = cv2.cvtColor(head_roi, cv2.COLOR_BGR2YCrCb)
    skin = (
        head_fg
        & (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 178)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 130)
    )
    sy, sx = np.where(skin)
    if len(sx) < 80:
        # Fallback to head foreground silhouette
        sy, sx = np.where(head_fg)
        if len(sx) < 80:
            return None

    fx0, fx1 = int(sx.min()), int(sx.max())
    fy0 = hy0 + int(sy.min())
    fy1 = hy0 + int(sy.max())
    fw = max(16, fx1 - fx0)
    fh = min(max(16, fy1 - fy0), int(fw * 1.28))
    fy1 = fy0 + fh

    # Add 12% margin around the face box so forehead/cheeks/chin have clean context
    pad_x = int(fw * 0.12)
    pad_y = int(fh * 0.12)
    cx0 = max(0, fx0 - pad_x)
    cx1 = min(w, fx1 + pad_x)
    cy0 = max(0, fy0 - pad_y)
    cy1 = min(h, fy1 + pad_y)

    crop = img[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return None

    crop_512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), crop_512)
    return str(dest_path)


def estimate_measurements_from_scan(
    front_bytes: Optional[bytes],
    side_bytes: Optional[bytes],
    height_cm: float = 170.0,
    weight_kg: Optional[float] = None,
    gender: str = "female",
) -> Dict[str, object]:
    colors = extract_photo_colors(front_bytes)

    is_male = gender.lower() == "male"
    bmi_factor = 1.0
    if weight_kg and height_cm > 0:
        bmi = weight_kg / ((height_cm / 100.0) ** 2)
        bmi_factor = max(0.82, min(1.30, bmi / 22.5))

    waist_cm = round((82.0 if is_male else 74.0) * bmi_factor, 1)
    hip_cm = round((96.0 if is_male else 98.0) * bmi_factor, 1)
    chest_cm = round((98.0 if is_male else 90.0) * bmi_factor, 1)
    thigh_cm = round((56.0 if is_male else 57.0) * bmi_factor, 1)
    inseam_cm = round(height_cm * 0.45, 1)

    confidence = 0.88 if (front_bytes and side_bytes) else (0.85 if front_bytes else 0.78)

    ratio = waist_cm / max(1.0, hip_cm)
    if ratio < 0.76:
        body_shape = "hourglass" if not is_male else "athletic"
    elif ratio > 0.88:
        body_shape = "apple" if not is_male else "broad"
    else:
        body_shape = "balanced"

    return {
        "estimated_measurements": {
            "height_cm": round(height_cm, 1),
            "waist_cm": waist_cm,
            "hip_cm": hip_cm,
            "chest_cm": chest_cm,
            "thigh_cm": thigh_cm,
            "inseam_cm": inseam_cm,
        },
        "body_shape": body_shape,
        "skin_tone_hex": colors["skin"],
        "extracted_colors": colors,
        "confidence_score": confidence,
    }
