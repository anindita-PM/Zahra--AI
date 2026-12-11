"""
CPU-only Photo-to-3D Human Avatar Reconstruction Engine.

Converts a user's full-body front photo (and optional side photo) into:
1. High-accuracy foreground person mask & tight crop (cleanly rejecting studio/floor shadows
   while preserving white clothing, hair, hands, and white footwear)
2. Automatic anatomical landmark & semantic part masks (head, torso, arms, pants, footwear)
3. True 360-degree asymmetric anatomical 3D coordinate & depth grids (optional side-photo fusion)
4. Fit-preference pant reshaping (skinny, slim, straight, bootcut, relaxed, wide) + rise/length
5. Dual-sided Front + Back packed UV texture atlas (preserving exact user face, hair, body,
   outfit on front, and realistic hair-back + denim back-pockets on back) for headless Blender.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d


# Semantic part IDs
PART_BG = 0
PART_HEAD = 1
PART_TORSO = 2
PART_ARMS = 3
PART_PANTS = 4
PART_SHOES = 5


# Fit-cut profiles: (hip_mult, thigh_mult, knee_mult, ankle_mult, min_knee_of_thigh, min_ankle_of_thigh)
CUT_PROFILES: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "skinny": (0.98, 0.91, 0.80, 0.72, 0.00, 0.00),
    "slim": (0.99, 0.96, 0.89, 0.82, 0.00, 0.00),
    "straight": (1.01, 1.03, 1.07, 1.18, 0.74, 0.74),
    "bootcut": (0.99, 0.97, 0.93, 1.42, 0.62, 0.96),
    "relaxed": (1.05, 1.12, 1.20, 1.30, 0.86, 0.86),
    "wide": (1.07, 1.18, 1.34, 1.54, 0.98, 1.14),
    "wide_leg": (1.07, 1.18, 1.34, 1.54, 0.98, 1.14),
    "baggy": (1.08, 1.20, 1.36, 1.52, 1.00, 1.12),
}


def _hex_to_bgr(hex_color: str) -> Optional[np.ndarray]:
    if not hex_color:
        return None
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return None
    try:
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        return np.array([b, g, r], dtype=np.float32)
    except ValueError:
        return None


def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def _fill_small_holes(mask_bool: np.ndarray, max_hole_frac: float = 0.018) -> np.ndarray:
    filled = binary_fill_holes(mask_bool)
    holes = filled & (~mask_bool)
    if not np.any(holes):
        return mask_bool
    fg_area = max(1, int(mask_bool.sum()))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        holes.astype(np.uint8), connectivity=8
    )
    out = mask_bool.copy()
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area <= fg_area * max_hole_frac:
            out[labels == lbl] = True
    return out


def segment_person_mask(img_bgr: np.ndarray) -> np.ndarray:
    """
    Robust multi-cue CPU foreground person segmentation.
    Uses a 2D bilinear wall/floor background plane + smoothed LAB multi-channel gradients
    to cleanly strip studio backdrops (including left-to-right lighting gradients and
    soft cast shadows) while preserving white clothing, hair, hands, and white sneakers.
    Refines the exact silhouette boundary via trimap-seeded GrabCut.
    """
    orig_h, orig_w = img_bgr.shape[:2]
    seg_scale = min(1.0, 600.0 / max(orig_h, orig_w))
    sw = max(64, int(round(orig_w * seg_scale)))
    sh = max(64, int(round(orig_h * seg_scale)))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    # Mild blur suppresses JPEG 8x8 block noise in flat studio backgrounds
    smooth = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 2D bilinear background plane fitted from left & right border strips (handles horizontal + vertical studio gradients)
    strip_w = max(4, int(sw * 0.04))
    left_strip = lab[:, :strip_w, :]
    right_strip = lab[:, sw - strip_w :, :]
    left_bg = gaussian_filter1d(np.median(left_strip, axis=1), sigma=max(3.0, sh * 0.02), axis=0)
    right_bg = gaussian_filter1d(np.median(right_strip, axis=1), sigma=max(3.0, sh * 0.02), axis=0)
    t_x = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :, None]
    bg_plane = left_bg[:, None, :] * (1.0 - t_x) + right_bg[:, None, :] * t_x

    border_spread = float(
        0.5
        * (
            np.median(np.linalg.norm(left_strip - left_bg[:, None, :], axis=2))
            + np.median(np.linalg.norm(right_strip - right_bg[:, None, :], axis=2))
        )
    )

    chroma_diff = np.linalg.norm(lab[:, :, 1:3] - bg_plane[:, :, 1:3], axis=2)
    luma_diff = np.abs(lab[:, :, 0] - bg_plane[:, :, 0])
    dist_bg = np.linalg.norm(lab - bg_plane, axis=2)

    # Multi-channel LAB Sobel gradient (emphasizes chromatic boundaries & white-on-gray seams)
    g2 = np.zeros((sh, sw), dtype=np.float32)
    for ch in range(3):
        gx = cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)
        w_ch = 1.0 if ch == 0 else 2.2
        g2 += (w_ch * w_ch) * (gx * gx + gy * gy)
    grad = np.sqrt(g2)

    # Background candidate: smooth low-gradient pixels matching background chroma & lighting/shadow range.
    # Studio key-light can brighten the center wall up to +18 L relative to the linear left-right edge plane,
    # while keeping near-zero chroma_diff (< 2.0) and smooth low gradient (< 10).
    # White clothing/sneakers have higher chroma_diff (> 2.3) and/or strong seam/lace/sole gradients.
    luma_signed = lab[:, :, 0] - bg_plane[:, :, 0]
    bg_cand = (
        (grad < 11.5)
        & (luma_signed > -34.0)
        & (luma_signed < 22.0)
        & (
            ((luma_signed <= 5.0) & (chroma_diff < 2.9))
            | ((luma_signed > 5.0) & (chroma_diff < 2.1) & (grad < 8.5))
        )
    )
    # Near floor (bottom 14%), reject cast shadows (darker than wall) while strictly protecting bright white sneakers
    floor_y0 = int(sh * 0.86)
    bg_cand[floor_y0:, :] |= (
        (grad[floor_y0:, :] < 12.0)
        & (chroma_diff[floor_y0:, :] < 3.0)
        & (luma_signed[floor_y0:, :] > -44.0)
        & (luma_signed[floor_y0:, :] < 3.0)
    )
    bg_cand_clean = cv2.morphologyEx(
        bg_cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    ) > 0

    num_c, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(
        bg_cand_clean.astype(np.uint8), connectivity=4
    )
    border_labels = set()
    border_labels.update(np.unique(c_labels[0, :]).tolist())
    border_labels.update(np.unique(c_labels[:, 0]).tolist())
    border_labels.update(np.unique(c_labels[:, -1]).tolist())
    border_labels.update(np.unique(c_labels[-1, :]).tolist())
    border_labels.discard(0)

    # Also treat enclosed neutral background pockets (e.g. narrow crotch/between-legs gap) as background
    min_pocket_area = max(20, int(sw * sh * 0.0012))
    bg_pocket_labels = set(border_labels)
    for lbl in range(1, num_c):
        if lbl in bg_pocket_labels:
            continue
        if int(c_stats[lbl, cv2.CC_STAT_AREA]) >= min_pocket_area:
            pocket_mask = c_labels == lbl
            if float(np.median(chroma_diff[pocket_mask])) < 1.9 and float(np.median(luma_signed[pocket_mask])) < 18.0:
                bg_pocket_labels.add(lbl)

    bg_mask = np.isin(c_labels, list(bg_pocket_labels))

    if border_spread < 9.5 and 0.05 < (1.0 - bg_mask.mean()) < 0.88:
        fg_rough = _fill_small_holes(~bg_mask, max_hole_frac=0.010)
        fg_u8 = _keep_largest_component(fg_rough.astype(np.uint8) * 255)
        fg_bool = fg_u8 > 0

        # Trimap-seeded GrabCut snaps silhouette rim cleanly without eating bright white sneakers or filling crotch apex
        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_fg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        sure_bg = cv2.erode(bg_mask.astype(np.uint8) * 255, k_bg) > 0
        # Keep narrow crotch/between-legs background gap crisp
        sure_bg[int(sh * 0.45) :, :] |= (
            bg_mask[int(sh * 0.45) :, :]
            & (chroma_diff[int(sh * 0.45) :, :] < 1.8)
            & (grad[int(sh * 0.45) :, :] < 8.5)
        )
        sure_fg = (cv2.erode(fg_u8, k_fg) > 0) & (~bg_cand)
        # Protect bright white sneakers in bottom 12% as definite foreground (high gradient or high chroma diff)
        shoe_fg = fg_bool & ((chroma_diff > 2.2) | (grad > 14.0))
        shoe_fg[: int(sh * 0.86), :] = False

        gc_mask[fg_bool] = cv2.GC_PR_FGD
        gc_mask[bg_mask] = cv2.GC_PR_BGD
        gc_mask[sure_bg] = cv2.GC_BGD
        gc_mask[sure_fg | shoe_fg] = cv2.GC_FGD
        gc_mask[0:2, :] = cv2.GC_BGD
        gc_mask[:, 0:2] = cv2.GC_BGD
        gc_mask[:, -2:] = cv2.GC_BGD

        if sure_fg.sum() >= 60 and sure_bg.sum() >= 60:
            bg_model = np.zeros((1, 65), np.float64)
            fg_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(small, gc_mask, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
                fg_mask = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                ).astype(np.uint8)
                fg_mask[sure_bg] = 0
            except cv2.error:
                fg_mask = fg_u8
        else:
            fg_mask = fg_u8
    else:
        # Cluttered/indoor room background path
        gc_mask = np.zeros((sh, sw), np.uint8)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        mx = max(2, int(sw * 0.08))
        my = max(2, int(sh * 0.03))
        rect = (mx, my, sw - 2 * mx, sh - 2 * my)
        cv2.grabCut(small, gc_mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)

    fg_mask = _keep_largest_component(fg_mask)
    fg_bool = _fill_small_holes(fg_mask > 0, max_hole_frac=0.012)
    fg_mask = fg_bool.astype(np.uint8) * 255

    k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_smooth)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_smooth)
    fg_mask = _keep_largest_component(fg_mask)

    if int((fg_mask > 0).sum()) < max(100, int(sw * sh * 0.02)):
        fg_mask[:] = 0
        cv2.ellipse(
            fg_mask,
            (sw // 2, sh // 2),
            (int(sw * 0.24), int(sh * 0.44)),
            0,
            0,
            360,
            255,
            -1,
        )

    if (sw, sh) != (orig_w, orig_h):
        fg_full = cv2.resize(fg_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        fg_full = (fg_full >= 128).astype(np.uint8) * 255
        return _keep_largest_component(fg_full)
    return fg_mask


def _row_runs(row_mask: np.ndarray) -> list[Tuple[int, int]]:
    """Returns inclusive (x0, x1) foreground runs in a 1D boolean row."""
    if not np.any(row_mask):
        return []
    padded = np.concatenate(([False], row_mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e >= s]


def detect_anatomical_landmarks(
    crop_bgr: np.ndarray,
    crop_mask: np.ndarray,
    rise: str = "mid_rise",
    length: str = "full_length",
) -> dict:
    """
    Detects normalized vertical anatomical landmarks (0.0=top of head, 1.0=bottom of feet)
    directly from the tightly cropped user silhouette and garment color transitions.
    """
    h, w = crop_mask.shape[:2]
    mask_b = crop_mask > 127

    mid_band = mask_b[int(h * 0.25) : int(h * 0.55), :]
    _, mxs = np.where(mid_band)
    x_mid = float(np.median(mxs)) if len(mxs) > 20 else w * 0.5

    # 1. Neck: minimum central run width in [0.11, 0.21]
    neck_r0, neck_r1 = int(h * 0.11), int(h * 0.21)
    best_neck_r, best_neck_w = int(h * 0.16), w
    for r in range(neck_r0, max(neck_r0 + 1, neck_r1)):
        runs = _row_runs(mask_b[r])
        if not runs:
            continue
        center_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
        rw = center_run[1] - center_run[0] + 1
        if rw < best_neck_w:
            best_neck_w = rw
            best_neck_r = r
    y_neck = best_neck_r / max(1.0, h - 1)

    # 2. Shoulder: row just below neck where silhouette widens rapidly
    sh_r0 = best_neck_r + 1
    sh_r1 = min(h - 1, int(h * (y_neck + 0.08)))
    y_shoulder = min(0.24, y_neck + 0.045)
    prev_w = best_neck_w
    best_jump = 0
    for r in range(sh_r0, max(sh_r0 + 1, sh_r1)):
        runs = _row_runs(mask_b[r])
        if not runs:
            continue
        rw = runs[-1][1] - runs[0][0] + 1
        jump = rw - prev_w
        if jump > best_jump:
            best_jump = jump
            y_shoulder = r / max(1.0, h - 1)
        prev_w = rw

    # 3. Crotch: first row in [0.44, 0.62] where the central pelvis run splits into 2 legs
    # Require the gap to lie strictly inside the central torso/pelvis span (immune to armpit gaps!)
    torso_ref_r = int(h * 0.40)
    torso_runs = _row_runs(mask_b[torso_ref_r])
    if torso_runs:
        t_run = min(torso_runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
        x_mid = 0.5 * (t_run[0] + t_run[1])
        pelvis_span_hw = max(w * 0.08, 0.5 * (t_run[1] - t_run[0]))
    else:
        pelvis_span_hw = w * 0.16

    y_crotch = 0.50
    cr_r0, cr_r1 = int(h * 0.44), int(h * 0.62)
    consec_split = 0
    first_split_r = None
    min_leg_gap = max(2, int(w * 0.010))
    for r in range(cr_r0, cr_r1):
        runs = _row_runs(mask_b[r])
        # Only consider runs overlapping the pelvis/leg corridor around x_mid
        leg_cands = [
            ab for ab in runs
            if (ab[1] - ab[0] + 1) >= max(3, int(w * 0.035))
            and abs(0.5 * (ab[0] + ab[1]) - x_mid) <= pelvis_span_hw * 1.45
        ]
        left_runs = [ab for ab in leg_cands if 0.5 * (ab[0] + ab[1]) < x_mid]
        right_runs = [ab for ab in leg_cands if 0.5 * (ab[0] + ab[1]) >= x_mid]
        if left_runs and right_runs:
            l_leg = max(left_runs, key=lambda ab: ab[1])
            r_leg = min(right_runs, key=lambda ab: ab[0])
            gap_center = 0.5 * (l_leg[1] + r_leg[0])
            if (r_leg[0] - l_leg[1]) >= min_leg_gap and abs(gap_center - x_mid) <= pelvis_span_hw * 0.45:
                if consec_split == 0:
                    first_split_r = r
                consec_split += 1
                if consec_split >= max(4, int(h * 0.025)):
                    y_crotch = first_split_r / max(1.0, h - 1)
                    break
            else:
                consec_split = 0
                first_split_r = None
        else:
            consec_split = 0
            first_split_r = None

    # 4. Waist & Hip
    y_waist = max(y_shoulder + 0.14, y_crotch - 0.11)
    y_hip = max(y_waist + 0.04, y_crotch - 0.025)
    min_w_val = w
    for r in range(int(h * (y_shoulder + 0.12)), max(int(h * (y_shoulder + 0.13)), int(h * (y_crotch - 0.05)))):
        runs = _row_runs(mask_b[r])
        if not runs:
            continue
        c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
        rw = c_run[1] - c_run[0] + 1
        if rw < min_w_val:
            min_w_val = rw
            y_waist = r / max(1.0, h - 1)

    # 5. Pant waistband (y_pant_top): strongest vertical LAB transition in [y_waist - 0.03, y_crotch - 0.01]
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    row_colors = np.zeros((h, 3), dtype=np.float32)
    row_valid = np.zeros(h, dtype=bool)
    for r in range(h):
        runs = _row_runs(mask_b[r])
        if not runs:
            continue
        c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
        rw = c_run[1] - c_run[0]
        if rw < 6:
            continue
        c0 = c_run[0] + int(rw * 0.25)
        c1 = max(c0 + 1, c_run[1] - int(rw * 0.25))
        row_colors[r] = np.median(lab[r, c0 : c1 + 1], axis=0)
        row_valid[r] = True

    pt_r0 = max(4, int(h * max(0.36, y_waist - 0.03)))
    pt_r1 = min(h - 5, int(h * min(0.52, y_crotch - 0.01)))
    y_pant_top = min(y_crotch - 0.035, max(0.39, y_waist + 0.03))
    best_diff = 14.0
    win = max(3, int(h * 0.012))
    for r in range(pt_r0, max(pt_r0 + 1, pt_r1)):
        if r - win < 0 or r + win >= h:
            continue
        if not (row_valid[r - win] and row_valid[r + win]):
            continue
        d = float(np.linalg.norm(row_colors[r + win] - row_colors[r - win]))
        if d > best_diff:
            best_diff = d
            y_pant_top = r / max(1.0, h - 1)

    rise_key = (rise or "mid_rise").lower().replace("-", "_").replace(" ", "_")
    if "high" in rise_key:
        y_pant_top = max(0.35, y_pant_top - 0.022)
    elif "low" in rise_key:
        y_pant_top = min(y_crotch - 0.02, y_pant_top + 0.022)

    # 6. Ankle / Hem (y_ankle): compare each lower-leg row against median mid-leg pant color
    # Finds exact row where pant fabric transitions into footwear or bare ankle/foot!
    mid_leg_r0 = int(h * (y_crotch + 0.10))
    mid_leg_r1 = int(h * min(0.84, y_crotch + 0.30))
    pant_samples = []
    for r in range(mid_leg_r0, max(mid_leg_r0 + 1, mid_leg_r1)):
        cols = np.where(mask_b[r])[0]
        if len(cols) >= 6:
            pant_samples.append(lab[r, cols])
    pant_med_lab = (
        np.median(np.concatenate(pant_samples, axis=0), axis=0)
        if pant_samples
        else np.array([110.0, 128.0, 105.0], dtype=np.float32)
    )

    y_ankle = 0.918
    an_r0, an_r1 = int(h * 0.85), int(h * 0.955)
    # Find the LAST row in [an_r0, an_r1] whose leg pixels still match the pant color
    last_pant_r = None
    for r in range(an_r0, min(h, an_r1)):
        cols = np.where(mask_b[r])[0]
        if len(cols) < 6:
            continue
        row_med = np.median(lab[r, cols], axis=0)
        dist_pant = float(np.linalg.norm(row_med - pant_med_lab))
        if dist_pant < 26.0:
            last_pant_r = r
        elif last_pant_r is not None and (r - last_pant_r) >= max(3, int(h * 0.008)):
            y_ankle = last_pant_r / max(1.0, h - 1)
            break
    else:
        if last_pant_r is not None:
            y_ankle = min(0.938, last_pant_r / max(1.0, h - 1))

    len_key = (length or "full_length").lower().replace("-", "_").replace(" ", "_")
    if "crop" in len_key:
        y_ankle = max(y_crotch + 0.25, y_ankle - 0.055)
    elif "ankle" in len_key:
        y_ankle = max(y_crotch + 0.30, y_ankle - 0.020)

    y_knee = y_crotch + 0.48 * (y_ankle - y_crotch)

    return {
        "x_mid_norm": round(x_mid / max(1.0, w - 1), 4),
        "y_neck": round(float(y_neck), 4),
        "y_shoulder": round(float(y_shoulder), 4),
        "y_waist": round(float(y_waist), 4),
        "y_hip": round(float(y_hip), 4),
        "y_pant_top": round(float(y_pant_top), 4),
        "y_crotch": round(float(y_crotch), 4),
        "y_knee": round(float(y_knee), 4),
        "y_ankle": round(float(y_ankle), 4),
    }


def build_semantic_part_mask(grid_mask: np.ndarray, landmarks: dict) -> Tuple[np.ndarray, dict]:
    """
    Labels each foreground pixel in the (gh, gw) mesh grid with a semantic body-part ID:
      1=HEAD, 2=TORSO, 3=ARMS, 4=PANTS/LEGS, 5=SHOES.
    Also extracts smooth left/right leg centerlines & half-widths from crotch to ankle.
    """
    gh, gw = grid_mask.shape
    parts = np.zeros((gh, gw), dtype=np.uint8)
    x_mid = landmarks["x_mid_norm"] * (gw - 1)

    r_neck = int(round(landmarks["y_neck"] * (gh - 1)))
    r_shoulder = int(round(landmarks["y_shoulder"] * (gh - 1)))
    r_pant_top = int(round(landmarks["y_pant_top"] * (gh - 1)))
    r_crotch = int(round(landmarks["y_crotch"] * (gh - 1)))
    r_ankle = int(round(landmarks["y_ankle"] * (gh - 1)))

    torso_half_widths = []
    for r in range(max(r_shoulder + 2, int(gh * 0.26)), min(gh, r_pant_top)):
        runs = _row_runs(grid_mask[r])
        if len(runs) >= 3:
            c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
            torso_half_widths.append(0.5 * (c_run[1] - c_run[0]))
    base_torso_hw = float(np.median(torso_half_widths)) if torso_half_widths else gw * 0.22

    pelvis_hw_list = []
    for r in range(r_pant_top, min(gh, r_crotch + 1)):
        runs = _row_runs(grid_mask[r])
        if not runs:
            continue
        c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
        pelvis_hw_list.append(0.5 * (c_run[1] - c_run[0]))
    pelvis_hw = float(np.median(pelvis_hw_list)) if pelvis_hw_list else max(base_torso_hw * 1.15, gw * 0.24)

    cx_L = np.full(gh, np.nan, dtype=np.float32)
    cx_R = np.full(gh, np.nan, dtype=np.float32)
    rx_L = np.full(gh, np.nan, dtype=np.float32)
    rx_R = np.full(gh, np.nan, dtype=np.float32)

    for r in range(gh):
        runs = _row_runs(grid_mask[r])
        if not runs:
            continue

        if r < r_neck:
            for c0, c1 in runs:
                parts[r, c0 : c1 + 1] = PART_HEAD
        elif r < r_pant_top:
            c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
            for c0, c1 in runs:
                if (c0, c1) == c_run:
                    if r > r_shoulder + 2 and (c1 - c0) > base_torso_hw * 2.7:
                        arm_l_end = int(round(x_mid - base_torso_hw * 1.25))
                        arm_r_start = int(round(x_mid + base_torso_hw * 1.25))
                        parts[r, c0 : c1 + 1] = PART_TORSO
                        if arm_l_end > c0:
                            parts[r, c0:arm_l_end] = PART_ARMS
                        if arm_r_start <= c1:
                            parts[r, arm_r_start : c1 + 1] = PART_ARMS
                    else:
                        parts[r, c0 : c1 + 1] = PART_TORSO
                else:
                    parts[r, c0 : c1 + 1] = PART_ARMS
        elif r <= r_crotch:
            c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
            for c0, c1 in runs:
                if (c0, c1) == c_run:
                    parts[r, c0 : c1 + 1] = PART_PANTS
                    hw_r = 0.5 * (c1 - c0)
                    cx_L[r] = c0 + 0.5 * hw_r
                    cx_R[r] = c1 - 0.5 * hw_r
                    rx_L[r] = 0.5 * hw_r
                    rx_R[r] = 0.5 * hw_r
                else:
                    parts[r, c0 : c1 + 1] = PART_ARMS
        elif r <= r_ankle:
            max_leg_dist = max(pelvis_hw * 1.45, gw * 0.34)
            left_cands = [
                ab for ab in runs
                if 0.5 * (ab[0] + ab[1]) < x_mid and (x_mid - 0.5 * (ab[0] + ab[1])) <= max_leg_dist
            ]
            right_cands = [
                ab for ab in runs
                if 0.5 * (ab[0] + ab[1]) >= x_mid and (0.5 * (ab[0] + ab[1]) - x_mid) <= max_leg_dist
            ]
            chosen = set()
            if left_cands and right_cands:
                l_leg = max(left_cands, key=lambda ab: ab[1])
                r_leg = min(right_cands, key=lambda ab: ab[0])
                chosen.add(l_leg)
                chosen.add(r_leg)
                cx_L[r] = 0.5 * (l_leg[0] + l_leg[1])
                rx_L[r] = max(1.0, 0.5 * (l_leg[1] - l_leg[0]))
                cx_R[r] = 0.5 * (r_leg[0] + r_leg[1])
                rx_R[r] = max(1.0, 0.5 * (r_leg[1] - r_leg[0]))
            else:
                c_run = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - x_mid))
                chosen.add(c_run)
                hw_r = max(2.0, 0.5 * (c_run[1] - c_run[0]))
                cx_L[r] = c_run[0] + 0.5 * hw_r
                rx_L[r] = 0.5 * hw_r
                cx_R[r] = c_run[1] - 0.5 * hw_r
                rx_R[r] = 0.5 * hw_r

            for ab in runs:
                if ab in chosen:
                    parts[r, ab[0] : ab[1] + 1] = PART_PANTS
                else:
                    parts[r, ab[0] : ab[1] + 1] = PART_ARMS
        else:
            for c0, c1 in runs:
                parts[r, c0 : c1 + 1] = PART_SHOES

    def _fill_and_smooth(arr: np.ndarray, default_val: float) -> np.ndarray:
        valid = np.isfinite(arr)
        if not np.any(valid):
            return np.full(gh, default_val, dtype=np.float32)
        idx = np.arange(gh)
        interp = np.interp(idx, idx[valid], arr[valid]).astype(np.float32)
        return gaussian_filter1d(interp, sigma=2.0).astype(np.float32)

    cx_L = _fill_and_smooth(cx_L, x_mid - pelvis_hw * 0.5)
    cx_R = _fill_and_smooth(cx_R, x_mid + pelvis_hw * 0.5)
    rx_L = _fill_and_smooth(rx_L, pelvis_hw * 0.45)
    rx_R = _fill_and_smooth(rx_R, pelvis_hw * 0.45)

    leg_info = {
        "x_mid": float(x_mid),
        "r_neck": r_neck,
        "r_shoulder": r_shoulder,
        "r_pant_top": r_pant_top,
        "r_crotch": r_crotch,
        "r_knee": int(round(landmarks["y_knee"] * (gh - 1))),
        "r_ankle": r_ankle,
        "pelvis_hw": pelvis_hw,
        "cx_L": cx_L,
        "cx_R": cx_R,
        "rx_L": rx_L,
        "rx_R": rx_R,
    }
    return parts, leg_info


def _extract_side_depth_profile(
    side_bytes: Optional[bytes], gh: int, height_m: float
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Extracts normalized front & back depth extents (in meters) per vertical row from
    an optional side-view user scan photo.
    """
    if not side_bytes:
        return None
    arr = np.frombuffer(side_bytes, np.uint8)
    side_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if side_bgr is None:
        return None

    side_mask = segment_person_mask(side_bgr)
    ys, xs = np.where(side_mask > 0)
    if len(xs) < 200:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    sh = max(1, y1 - y0 + 1)
    sw = max(1, x1 - x0 + 1)
    aspect_side = sw / float(sh)
    if aspect_side < 0.08 or aspect_side > 0.65:
        return None

    crop_sm = side_mask[y0 : y1 + 1, x0 : x1 + 1]
    gw_s = max(16, int(round(gh * aspect_side)))
    sm_grid = cv2.resize(crop_sm, (gw_s, gh), interpolation=cv2.INTER_NEAREST) > 127

    m_per_px = height_m / float(gh)
    front_m = np.zeros(gh, dtype=np.float32)
    back_m = np.zeros(gh, dtype=np.float32)

    foot_band = sm_grid[int(gh * 0.92) :, :]
    _, fxs = np.where(foot_band)
    torso_band = sm_grid[int(gh * 0.25) : int(gh * 0.65), :]
    _, txs = np.where(torso_band)
    if len(fxs) < 5 or len(txs) < 20:
        return None
    axis_x = float(np.median(txs))
    facing_left = float(np.mean(fxs)) < axis_x

    for r in range(gh):
        cols = np.where(sm_grid[r])[0]
        if len(cols) < 2:
            continue
        c_min, c_max = float(cols.min()), float(cols.max())
        if facing_left:
            f_px = max(1.0, axis_x - c_min)
            b_px = max(1.0, c_max - axis_x)
        else:
            f_px = max(1.0, c_max - axis_x)
            b_px = max(1.0, axis_x - c_min)
        front_m[r] = min(height_m * 0.16, f_px * m_per_px)
        back_m[r] = min(height_m * 0.16, b_px * m_per_px)

    front_m = gaussian_filter1d(front_m, sigma=3.0).astype(np.float32)
    back_m = gaussian_filter1d(back_m, sigma=3.0).astype(np.float32)
    return front_m, back_m


def build_anatomical_3d_grids(
    grid_mask: np.ndarray,
    part_mask: np.ndarray,
    landmarks: dict,
    leg_info: dict,
    height_m: float,
    width_m: float,
    cut: str,
    measurements: dict,
    gender: str = "female",
    side_profile: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """
    Computes exact 3D world coordinates (x_grid, z_grid, y_front, y_back) for every
    foreground grid vertex in Blender coordinates (+X right, -Y front, +Z up from 0..height_m).
    """
    gh, gw = grid_mask.shape
    m_per_px_x = width_m / max(1.0, float(gw - 1))
    m_per_px_z = height_m / max(1.0, float(gh - 1))

    x_mid_px = leg_info["x_mid"]
    cols_idx = np.arange(gw, dtype=np.float32)[None, :]
    rows_idx = np.arange(gh, dtype=np.float32)[:, None]

    x_grid = np.broadcast_to((cols_idx - x_mid_px) * m_per_px_x, (gh, gw)).copy()
    z_grid = np.broadcast_to(((gh - 1) - rows_idx) * m_per_px_z, (gh, gw)).copy()

    y_front = np.zeros((gh, gw), dtype=np.float32)
    y_back = np.zeros((gh, gw), dtype=np.float32)

    is_female = gender.lower() != "male"
    y_neck = landmarks["y_neck"]
    y_shoulder = landmarks["y_shoulder"]
    y_waist = landmarks["y_waist"]
    y_crotch = landmarks["y_crotch"]
    y_ankle = landmarks["y_ankle"]

    dist_2d = cv2.distanceTransform(grid_mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    # Precompute continuous smooth torso/pelvis depth curves along Y so there is ZERO seam at waistband
    chest_y = y_shoulder + 0.36 * (y_waist - y_shoulder)
    glute_y = y_crotch - 0.02

    for r in range(gh):
        yn = r / max(1.0, float(gh - 1))
        runs = _row_runs(grid_mask[r])
        if not runs:
            continue

        # Smooth anatomical curves continuous across torso & pelvis
        chest_curve = float(np.exp(-((yn - chest_y) ** 2) / (2 * 0.068 ** 2)))
        glute_curve = float(np.exp(-((yn - glute_y) ** 2) / (2 * 0.065 ** 2)))

        for c0, c1 in runs:
            run_len = c1 - c0 + 1
            rx_px = max(0.5, 0.5 * (c1 - c0))
            rx_m = rx_px * m_per_px_x
            c_center = 0.5 * (c0 + c1)
            cs = np.arange(c0, c1 + 1, dtype=np.float32)
            u = np.clip((cs - c_center) / max(0.5, rx_px), -1.0, 1.0)
            ell = np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))

            run_parts = part_mask[r, c0 : c1 + 1]
            part_id = int(np.bincount(run_parts).argmax()) if run_len > 0 else PART_TORSO

            if part_id == PART_HEAD:
                cap_r = min(rx_m, height_m * 0.066)
                rf = cap_r * 1.08
                rb = cap_r * 1.18
                # Very gentle natural facial bridge (never spiky from side view)
                face_t = np.clip((yn - 0.03) / max(0.04, y_neck - 0.04), 0.0, 1.0)
                face_curve = (
                    0.005
                    * np.exp(-((face_t - 0.56) ** 2) / (2 * 0.18 ** 2))
                    * np.exp(-(u ** 2) / (2 * 0.35 ** 2))
                )
                yf_run = rf * ell + face_curve * ell
                yb_run = rb * ell
            elif part_id == PART_ARMS:
                hand_fade = 0.55 if yn > 0.48 else 0.88
                cap_r = min(rx_m, height_m * 0.036)
                yf_run = cap_r * hand_fade * ell
                yb_run = cap_r * hand_fade * ell
            elif part_id == PART_TORSO or (part_id == PART_PANTS and yn <= y_crotch):
                # Unified continuous torso + pelvis anatomical depth (zero step at waistband!)
                if yn <= y_shoulder:
                    t_ns = np.clip((yn - y_neck) / max(0.02, y_shoulder - y_neck), 0.0, 1.0)
                    ratio_f = 0.88 * (1.0 - t_ns) + 0.58 * t_ns
                    ratio_b = 0.88 * (1.0 - t_ns) + 0.56 * t_ns
                    cap_r = min(rx_m, height_m * (0.044 + 0.062 * t_ns))
                else:
                    ratio_f = 0.56 + (0.12 if is_female else 0.08) * chest_curve
                    ratio_b = 0.54 + 0.05 * chest_curve + (0.18 if is_female else 0.12) * glute_curve
                    cap_r = min(rx_m, height_m * 0.115)
                yf_run = cap_r * ratio_f * ell
                yb_run = cap_r * ratio_b * ell
            elif part_id == PART_PANTS:
                cap_r = min(rx_m, height_m * 0.070)
                t_leg = np.clip((yn - y_crotch) / max(0.05, y_ankle - y_crotch), 0.0, 1.0)
                calf_bump = 0.07 * float(np.exp(-((t_leg - 0.68) ** 2) / (2 * 0.15 ** 2)))
                yf_run = cap_r * 0.90 * ell
                yb_run = cap_r * (0.92 + calf_bump) * ell
            else:
                t_foot = np.clip((yn - y_ankle) / max(0.02, 1.0 - y_ankle), 0.0, 1.0)
                cap_r = min(rx_m, height_m * 0.042)
                toe_boost = 1.05 + 1.10 * t_foot
                yf_run = cap_r * toe_boost * ell
                yb_run = cap_r * 0.78 * ell

            d_cap = np.minimum(1.0, dist_2d[r, c0 : c1 + 1] / max(1.0, min(rx_px, 4.0)))
            tip_smooth = np.sqrt(np.clip(2.0 * d_cap - d_cap * d_cap, 0.0, 1.0))

            y_front[r, c0 : c1 + 1] = yf_run * tip_smooth
            y_back[r, c0 : c1 + 1] = yb_run * tip_smooth

    # Optional side-photo depth fusion for central body
    if side_profile is not None:
        sf_m, sb_m = side_profile
        for r in range(gh):
            fg_cols = np.where(
                (part_mask[r] == PART_HEAD) | (part_mask[r] == PART_TORSO) | (part_mask[r] == PART_PANTS)
            )[0]
            if len(fg_cols) < 4:
                continue
            cur_f_max = float(y_front[r, fg_cols].max())
            cur_b_max = float(y_back[r, fg_cols].max())
            if cur_f_max > 0.01 and sf_m[r] > 0.01:
                gain_f = np.clip(sf_m[r] / cur_f_max, 0.72, 1.35)
                y_front[r, fg_cols] *= 0.45 + 0.55 * gain_f
            if cur_b_max > 0.01 and sb_m[r] > 0.01:
                gain_b = np.clip(sb_m[r] / cur_b_max, 0.72, 1.35)
                y_back[r, fg_cols] *= 0.45 + 0.55 * gain_b

    # Masked smoothing inside foreground eliminates vertical shading creases on white shirts
    mask_f = grid_mask.astype(np.float32)
    den = np.maximum(1e-4, cv2.GaussianBlur(mask_f, (7, 11), 0))
    y_front = np.where(grid_mask, cv2.GaussianBlur(y_front, (7, 11), 0) / den, 0.0).astype(np.float32)
    y_back = np.where(grid_mask, cv2.GaussianBlur(y_back, (7, 11), 0) / den, 0.0).astype(np.float32)

    # 2. Subtle anthropometric measurement scaling (waist/hip/chest/thigh)
    waist_cm = float(measurements.get("waist_cm", 74.0 if is_female else 82.0))
    hip_cm = float(measurements.get("hip_cm", 96.0))
    chest_cm = float(measurements.get("chest_cm", 90.0 if is_female else 98.0))
    thigh_cm = float(measurements.get("thigh_cm", 56.0))

    ref_waist = 74.0 if is_female else 82.0
    ref_chest = 90.0 if is_female else 98.0
    w_scale = float(np.clip(1.0 + (waist_cm / ref_waist - 1.0) * 0.45, 0.88, 1.18))
    h_scale = float(np.clip(1.0 + (hip_cm / 96.0 - 1.0) * 0.45, 0.88, 1.18))
    c_scale = float(np.clip(1.0 + (chest_cm / ref_chest - 1.0) * 0.40, 0.90, 1.16))
    t_scale = float(np.clip(1.0 + (thigh_cm / 56.0 - 1.0) * 0.40, 0.90, 1.16))

    y_hip = landmarks["y_hip"]
    y_chest = y_shoulder + 0.35 * (y_waist - y_shoulder)
    for r in range(gh):
        yn = r / max(1.0, float(gh - 1))
        if yn <= y_shoulder or yn >= y_ankle:
            continue
        w_c = float(np.exp(-((yn - y_chest) ** 2) / (2 * 0.065 ** 2)))
        w_w = float(np.exp(-((yn - y_waist) ** 2) / (2 * 0.055 ** 2)))
        w_h = float(np.exp(-((yn - y_hip) ** 2) / (2 * 0.060 ** 2)))
        s_torso = 1.0 + (c_scale - 1.0) * w_c + (w_scale - 1.0) * w_w + (h_scale - 1.0) * w_h
        if abs(s_torso - 1.0) < 1e-4:
            continue
        sel = (part_mask[r] == PART_TORSO) | ((part_mask[r] == PART_PANTS) & (yn <= y_crotch))
        if np.any(sel):
            x_grid[r, sel] *= s_torso
            y_front[r, sel] *= s_torso
            y_back[r, sel] *= s_torso

    # 3. Fit-Preference Pant Cut Reshaping (Skinny / Slim / Straight / Bootcut / Relaxed / Wide)
    cut_key = (cut or "straight").lower().strip().replace(" ", "_").replace("-", "_")
    c_hip, c_thigh, c_knee, c_ankle, min_k_rat, min_a_rat = CUT_PROFILES.get(
        cut_key, CUT_PROFILES["straight"]
    )

    r_pant_top = leg_info["r_pant_top"]
    r_crotch = leg_info["r_crotch"]
    r_ankle = leg_info["r_ankle"]
    cx_L_px = leg_info["cx_L"]
    cx_R_px = leg_info["cx_R"]
    rx_L_px = leg_info["rx_L"]
    rx_R_px = leg_info["rx_R"]

    thigh_band_r0 = min(gh - 1, r_crotch + 2)
    thigh_band_r1 = min(gh, r_crotch + max(4, int((r_ankle - r_crotch) * 0.18)))
    rx_thigh_L = float(np.median(rx_L_px[thigh_band_r0:thigh_band_r1])) if thigh_band_r1 > thigh_band_r0 else 10.0
    rx_thigh_R = float(np.median(rx_R_px[thigh_band_r0:thigh_band_r1])) if thigh_band_r1 > thigh_band_r0 else 10.0
    rx_thigh_ref = max(3.0, 0.5 * (rx_thigh_L + rx_thigh_R))

    # Build cut scale curve strictly over [r_pant_top .. r_ankle] and smooth with mode='nearest'
    # so the hem at r_ankle reaches FULL target flare/taper with ZERO pinch-back!
    span_len = max(2, r_ankle - r_pant_top + 1)
    seg_L = np.ones(span_len, dtype=np.float32)
    seg_R = np.ones(span_len, dtype=np.float32)

    for i in range(span_len):
        r = r_pant_top + i
        if r <= r_crotch:
            t_hip = (r - r_pant_top) / max(1.0, float(r_crotch - r_pant_top))
            blend = 0.5 * (1.0 - np.cos(np.pi * t_hip))
            # Keep waistband attached to shirt (1.0) and smoothly expand toward hip/thigh
            s_val = 1.0 + blend * ((0.45 * c_hip + 0.55 * (c_thigh * t_scale)) - 1.0)
            seg_L[i] = s_val
            seg_R[i] = s_val
        else:
            t_leg = (r - r_crotch) / max(1.0, float(r_ankle - r_crotch))
            if t_leg <= 0.52:
                u = t_leg / 0.52
                s_base = (c_thigh * t_scale) * (1.0 - u) + c_knee * u
                min_rat = min_k_rat * u
            else:
                u = (t_leg - 0.52) / 0.48
                # Smooth S-curve flare extending all the way to the hem edge (u=1.0)
                u_flare = u * u * (3.0 - 2.0 * u)
                s_base = c_knee * (1.0 - u_flare) + c_ankle * u_flare
                min_rat = min_k_rat * (1.0 - u_flare) + min_a_rat * u_flare

            floor_L = (min_rat * rx_thigh_ref) / max(2.0, float(rx_L_px[r])) if min_rat > 0 else 0.0
            floor_R = (min_rat * rx_thigh_ref) / max(2.0, float(rx_R_px[r])) if min_rat > 0 else 0.0
            seg_L[i] = max(s_base, floor_L)
            seg_R[i] = max(s_base, floor_R)

    seg_L = gaussian_filter1d(seg_L, sigma=2.2, mode="nearest").astype(np.float32)
    seg_R = gaussian_filter1d(seg_R, sigma=2.2, mode="nearest").astype(np.float32)
    # Pin waistband row cleanly to 1.0 so shirt-to-waistband join is 100% seamless
    pin_n = min(4, span_len)
    for k in range(pin_n):
        w_pin = k / float(pin_n)
        seg_L[k] = 1.0 + w_pin * (seg_L[k] - 1.0)
        seg_R[k] = 1.0 + w_pin * (seg_R[k] - 1.0)

    min_center_gap_m = 0.008
    for i in range(span_len):
        r = r_pant_top + i
        if r >= gh:
            break
        pant_cols = np.where(part_mask[r] == PART_PANTS)[0]
        if len(pant_cols) < 2:
            continue

        if r <= r_crotch:
            s_row = float(0.5 * (seg_L[i] + seg_R[i]))
            x_grid[r, pant_cols] *= s_row
            y_front[r, pant_cols] *= s_row
            y_back[r, pant_cols] *= s_row
        else:
            cx_l_m = (cx_L_px[r] - x_mid_px) * m_per_px_x
            cx_r_m = (cx_R_px[r] - x_mid_px) * m_per_px_x

            left_cols = pant_cols[pant_cols < x_mid_px]
            right_cols = pant_cols[pant_cols >= x_mid_px]

            if len(left_cols) > 0:
                s_l = float(seg_L[i])
                new_x = cx_l_m + (x_grid[r, left_cols] - cx_l_m) * s_l
                max_inner = float(new_x.max())
                if max_inner > -min_center_gap_m:
                    overflow = max_inner + min_center_gap_m
                    new_x = np.minimum(-min_center_gap_m, new_x - overflow * 0.70)
                x_grid[r, left_cols] = new_x
                y_front[r, left_cols] *= 0.30 + 0.70 * s_l
                y_back[r, left_cols] *= 0.30 + 0.70 * s_l

            if len(right_cols) > 0:
                s_r = float(seg_R[i])
                new_x = cx_r_m + (x_grid[r, right_cols] - cx_r_m) * s_r
                min_inner = float(new_x.min())
                if min_inner < min_center_gap_m:
                    overflow = min_center_gap_m - min_inner
                    new_x = np.maximum(min_center_gap_m, new_x + overflow * 0.70)
                x_grid[r, right_cols] = new_x
                y_front[r, right_cols] *= 0.30 + 0.70 * s_r
                y_back[r, right_cols] *= 0.30 + 0.70 * s_r

    return {
        "x_grid": x_grid.astype(np.float32),
        "z_grid": z_grid.astype(np.float32),
        "y_front": y_front.astype(np.float32),
        "y_back": y_back.astype(np.float32),
    }


def _tint_pants_region(
    tex_bgr: np.ndarray,
    part_full: np.ndarray,
    product_color: str,
) -> np.ndarray:
    """
    Luminance-preserving denim color tint applied ONLY to semantic pants pixels (PART_PANTS),
    retaining natural cloth folds, highlights, and shadows.
    """
    target_bgr = _hex_to_bgr(product_color)
    if target_bgr is None:
        return tex_bgr

    pant_mask = (part_full == PART_PANTS).astype(np.float32)
    if pant_mask.sum() < 50:
        return tex_bgr

    alpha = cv2.GaussianBlur(pant_mask, (7, 7), 0)[:, :, None]
    out = tex_bgr.astype(np.float32)

    lum = 0.114 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.299 * out[:, :, 2]
    pant_lums = lum[part_full == PART_PANTS]
    med_lum = float(np.median(pant_lums))
    std_lum = max(10.0, float(np.std(pant_lums)))

    detail = np.clip(0.98 + 0.26 * ((lum - med_lum) / (std_lum * 2.1)), 0.68, 1.18)
    recolored = np.clip(target_bgr[None, None, :] * detail[:, :, None], 0.0, 255.0)

    blended = out * (1.0 - alpha) + recolored * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _synthesize_back_texture(
    front_bgr: np.ndarray,
    crop_mask: np.ndarray,
    part_full: np.ndarray,
    landmarks: dict,
) -> np.ndarray:
    """
    Synthesizes a realistic back-of-body texture aligned 1:1 with the front silhouette mask:
      - Head/face replaced by the user's real sampled hair color + vertical hair strand texture
        + soft spherical shading, transitioning cleanly into skin tone at the nape of the neck.
      - Clean curved back shirt neckline (no blotchy collar patches).
      - Front jeans fly replaced with smooth denim + realistic back yoke & two back pockets.
    """
    h, w = front_bgr.shape[:2]
    back = front_bgr.copy().astype(np.float32)
    mask_b = crop_mask > 127

    r_neck = int(round(landmarks["y_neck"] * (h - 1)))
    r_shoulder = int(round(landmarks["y_shoulder"] * (h - 1)))
    r_pant_top = int(round(landmarks["y_pant_top"] * (h - 1)))
    r_crotch = int(round(landmarks["y_crotch"] * (h - 1)))
    x_mid = int(round(landmarks["x_mid_norm"] * (w - 1)))

    # 1. Sample real hair color & real skin color
    hair_roi = (part_full == PART_HEAD) & mask_b
    hair_top = np.zeros_like(hair_roi)
    hair_top[: max(2, int(h * 0.048)), :] = hair_roi[: max(2, int(h * 0.048)), :]
    hair_pts = front_bgr[hair_top]
    if len(hair_pts) >= 15:
        lums = 0.114 * hair_pts[:, 0] + 0.587 * hair_pts[:, 1] + 0.299 * hair_pts[:, 2]
        keep = lums <= np.percentile(lums, 60)
        hair_bgr = np.median(hair_pts[keep], axis=0).astype(np.float32)
    else:
        hair_bgr = np.array([25.0, 34.0, 48.0], dtype=np.float32)

    skin_band = np.zeros_like(mask_b)
    sb0, sb1 = max(0, r_neck - int(h * 0.015)), min(h, r_neck + int(h * 0.020))
    skin_band[sb0:sb1, :] = mask_b[sb0:sb1, :]
    skin_pts = front_bgr[skin_band]
    skin_bgr = (
        np.median(skin_pts, axis=0).astype(np.float32)
        if len(skin_pts) >= 10
        else np.array([152.0, 171.0, 212.0], dtype=np.float32)
    )

    # Fill back of head with realistic hair + vertical strands + smooth nape skin transition
    head_ys, head_xs = np.where(hair_roi)
    if len(head_xs) > 20:
        hy0, hy1 = int(head_ys.min()), int(head_ys.max())
        hx0, hx1 = int(head_xs.min()), int(head_xs.max())
        hh = max(1, hy1 - hy0)
        hw = max(1, hx1 - hx0)
        h_cx = 0.5 * (hx0 + hx1)
        h_cy = hy0 + 0.42 * hh

        rng = np.random.default_rng(42)
        col_strands = rng.normal(1.0, 0.055, size=(1, w)).astype(np.float32)
        col_strands = cv2.GaussianBlur(col_strands, (3, 1), 0)

        yy, xx = np.mgrid[hy0 : hy1 + 1, hx0 : hx1 + 1].astype(np.float32)
        dx = (xx - h_cx) / max(1.0, 0.52 * hw)
        dy = (yy - h_cy) / max(1.0, 0.55 * hh)
        r2 = np.clip(dx * dx + dy * dy, 0.0, 1.4)
        shade = np.clip(1.06 - 0.28 * r2 + 0.14 * np.exp(-((dy + 0.35) ** 2) / 0.08), 0.70, 1.22)
        strand_patch = shade * col_strands[0, hx0 : hx1 + 1][None, :]

        hair_patch = np.clip(hair_bgr[None, None, :] * strand_patch[:, :, None], 0, 255)

        nape_y0 = hy0 + int(hh * 0.78)
        nape_w = np.clip((yy - nape_y0) / max(1.0, float(hy1 - nape_y0)), 0.0, 1.0)[:, :, None]
        skin_patch = np.clip(skin_bgr[None, None, :] * (0.94 - 0.10 * dx * dx)[:, :, None], 0, 255)
        head_fill = hair_patch * (1.0 - nape_w) + skin_patch * nape_w

        # Softly blend outer temple/ear rim of back head toward front edge colors to eliminate side-view seam
        front_head_crop = front_bgr[hy0 : hy1 + 1, hx0 : hx1 + 1].astype(np.float32)
        side_rim_w = (
            np.clip((np.abs(dx) - 0.68) / 0.30, 0.0, 1.0)
            * np.clip((dy + 0.15) / 0.25, 0.0, 1.0)
            * 0.75
        )[:, :, None]
        head_fill = head_fill * (1.0 - side_rim_w) + front_head_crop * side_rim_w

        sub_mask = hair_roi[hy0 : hy1 + 1, hx0 : hx1 + 1]
        back[hy0 : hy1 + 1, hx0 : hx1 + 1][sub_mask] = head_fill[sub_mask]

    # 2. Clean smooth curved back shirt collar (fills front V/U scoop cleanly without touching neck)
    top_roi = (part_full == PART_TORSO) & mask_b
    top_mid = np.zeros_like(top_roi)
    tm0 = min(h - 1, r_shoulder + int(h * 0.05))
    tm1 = min(h, r_pant_top - int(h * 0.03))
    if tm1 > tm0:
        top_mid[tm0:tm1, :] = top_roi[tm0:tm1, :]
    top_pts = front_bgr[top_mid]
    if len(top_pts) >= 20:
        top_bgr = np.median(top_pts, axis=0).astype(np.float32)
        # Only replace skin pixels BELOW r_shoulder (the front chest scoop)
        collar_r0 = max(0, r_shoulder + int(h * 0.002))
        collar_r1 = min(h, r_shoulder + int(h * 0.060))
        cw_half = max(6, int(w * 0.13))
        collar_zone = np.zeros_like(mask_b)
        collar_zone[collar_r0:collar_r1, max(0, x_mid - cw_half) : min(w, x_mid + cw_half)] = True
        collar_zone &= top_roi
        if np.any(collar_zone):
            px_diff_skin = np.linalg.norm(back - skin_bgr[None, None, :], axis=2)
            px_diff_top = np.linalg.norm(back - top_bgr[None, None, :], axis=2)
            scoop = collar_zone & (px_diff_skin < px_diff_top * 0.90)
            if np.any(scoop):
                # Dilate scoop slightly and smooth alpha so no stray fringe remains
                k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                scoop_u8 = cv2.dilate(scoop.astype(np.uint8) * 255, k_d)
                scoop_u8[~top_roi] = 0
                nl_alpha = cv2.GaussianBlur(scoop_u8.astype(np.float32) / 255.0, (9, 9), 0)[:, :, None]
                back = back * (1.0 - nl_alpha) + (top_bgr * 0.98)[None, None, :] * nl_alpha

    # 3. Smooth back denim seat & subtle realistic denim back yoke + two back pockets
    seat_r0 = r_pant_top + int((r_crotch - r_pant_top) * 0.08)
    seat_r1 = min(h - 1, r_crotch + int(h * 0.03))
    seat_mask = np.zeros_like(mask_b)
    seat_mask[seat_r0:seat_r1, :] = (part_full[seat_r0:seat_r1, :] == PART_PANTS) & mask_b[seat_r0:seat_r1, :]
    seat_ys, seat_xs = np.where(seat_mask)
    if len(seat_xs) > 40:
        sx0, sx1 = int(seat_xs.min()), int(seat_xs.max())
        sw_seat = max(1, sx1 - sx0)
        sh_seat = max(1, seat_r1 - seat_r0)
        fly_hw = max(4, int(sw_seat * 0.13))
        fly_roi = back[seat_r0:seat_r1, max(0, x_mid - fly_hw) : min(w, x_mid + fly_hw)]
        if fly_roi.size > 0:
            blurred_fly = cv2.GaussianBlur(fly_roi, (17, 17), 0)
            back[seat_r0:seat_r1, max(0, x_mid - fly_hw) : min(w, x_mid + fly_hw)] = (
                0.20 * fly_roi + 0.80 * blurred_fly
            )

        overlay = np.ones((h, w), dtype=np.float32)
        thick = max(2, w // 220)
        cv2.line(overlay, (x_mid, seat_r0), (x_mid, seat_r1), 0.85, thickness=thick)

        yoke_y_outer = seat_r0 + int(sh_seat * 0.16)
        yoke_y_mid = seat_r0 + int(sh_seat * 0.28)
        cv2.line(overlay, (sx0 + int(sw_seat * 0.08), yoke_y_outer), (x_mid, yoke_y_mid), 0.87, thickness=thick)
        cv2.line(overlay, (sx1 - int(sw_seat * 0.08), yoke_y_outer), (x_mid, yoke_y_mid), 0.87, thickness=thick)

        pk_top = seat_r0 + int(sh_seat * 0.30)
        pk_bot = seat_r0 + int(sh_seat * 0.82)
        pk_pt = seat_r0 + int(sh_seat * 0.93)
        pk_w = int(sw_seat * 0.28)
        for sign in (-1, 1):
            px_c = x_mid + sign * int(sw_seat * 0.22)
            pts = np.array(
                [
                    [px_c - pk_w // 2, pk_top],
                    [px_c + pk_w // 2, pk_top],
                    [px_c + int(pk_w * 0.44), pk_bot],
                    [px_c, pk_pt],
                    [px_c - int(pk_w * 0.44), pk_bot],
                ],
                dtype=np.int32,
            )
            cv2.polylines(overlay, [pts], isClosed=True, color=0.83, thickness=thick)

        overlay = cv2.GaussianBlur(overlay, (3, 3), 0)
        seat_f = seat_mask.astype(np.float32)
        mod = 1.0 - seat_f + seat_f * overlay
        back *= mod[:, :, None]

    return np.clip(back, 0, 255).astype(np.uint8)


def _inpaint_outside_mask(img_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """
    Erodes the foreground edge by 2px before outward inpainting so anti-aliased gray
    studio halo pixels are replaced with pure skin/hair/garment color along the UV rim.
    """
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner_mask = cv2.erode(mask_u8, k_er)
    if int((inner_mask > 0).sum()) < 100:
        inner_mask = mask_u8
    inv_inner = cv2.bitwise_not(inner_mask)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    ring = cv2.bitwise_and(cv2.dilate(mask_u8, k_dil), inv_inner)
    inpainted = cv2.inpaint(img_bgr, ring, 6, cv2.INPAINT_TELEA)
    far_bg = cv2.bitwise_and(inv_inner, cv2.bitwise_not(ring)) > 0
    if np.any(far_bg) and np.any(inner_mask > 0):
        med = np.median(img_bgr[inner_mask > 0], axis=0).astype(np.uint8)
        inpainted[far_bg] = med
    return inpainted


def prepare_image_to_3d_assets(
    photo_bytes: bytes,
    work_dir: Path,
    height_cm: float = 170.0,
    cut: str = "straight",
    measurements: Optional[dict] = None,
    gender: str = "female",
    product_color: Optional[str] = None,
    rise: str = "mid_rise",
    length: str = "full_length",
    side_photo_bytes: Optional[bytes] = None,
    grid_max_h: int = 210,
) -> dict:
    """
    Full Photo-to-3D preparation pipeline.
    Returns paths to `mesh_data.npz` and `avatar_atlas.png` for headless Blender GLB assembly.
    """
    arr = np.frombuffer(photo_bytes, np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Unable to decode uploaded user image.")

    orig_h, orig_w = img_bgr.shape[:2]

    # 1. Precision foreground segmentation
    fg_mask = segment_person_mask(img_bgr)
    ys, xs = np.where(fg_mask > 0)
    if len(xs) < 100:
        raise ValueError("Unable to detect person silhouette in uploaded image.")

    pad = max(4, int(min(orig_h, orig_w) * 0.01))
    ox0 = max(0, int(xs.min()) - pad)
    ox1 = min(orig_w, int(xs.max()) + 1 + pad)
    oy0 = max(0, int(ys.min()) - pad)
    oy1 = min(orig_h, int(ys.max()) + 1 + pad)

    crop_bgr = img_bgr[oy0:oy1, ox0:ox1].copy()
    crop_mask = fg_mask[oy0:oy1, ox0:ox1].copy()

    ch, cw = crop_bgr.shape[:2]
    target_tex_h = min(1024, max(512, ch))
    t_scale = target_tex_h / float(ch)
    target_tex_w = max(128, int(round(cw * t_scale)))
    tex_bgr = cv2.resize(
        crop_bgr,
        (target_tex_w, target_tex_h),
        interpolation=cv2.INTER_AREA if t_scale < 1.0 else cv2.INTER_CUBIC,
    )
    tex_mask = (
        cv2.resize(crop_mask, (target_tex_w, target_tex_h), interpolation=cv2.INTER_LINEAR) >= 128
    ).astype(np.uint8) * 255

    # 2. Detect anatomical landmarks directly from user silhouette
    landmarks = detect_anatomical_landmarks(tex_bgr, tex_mask, rise=rise, length=length)

    # 3. Build mesh grid & semantic part mask
    aspect = target_tex_w / max(1.0, float(target_tex_h))
    gh = grid_max_h
    gw = max(40, int(round(gh * aspect)))

    grid_mask = cv2.resize(tex_mask, (gw, gh), interpolation=cv2.INTER_AREA) >= 120
    grid_mask = _keep_largest_component(grid_mask.astype(np.uint8) * 255) > 0
    grid_mask = _fill_small_holes(grid_mask, max_hole_frac=0.015)

    part_grid, leg_info = build_semantic_part_mask(grid_mask, landmarks)

    # Trim stray lateral floor-shadow wings below the ankles outside the anatomical foot corridor
    r_ankle = leg_info["r_ankle"]
    if r_ankle < gh - 1:
        rx_a_l = max(4.0, float(leg_info["rx_L"][r_ankle]))
        rx_a_r = max(4.0, float(leg_info["rx_R"][r_ankle]))
        cx_a_l = float(leg_info["cx_L"][r_ankle])
        cx_a_r = float(leg_info["cx_R"][r_ankle])
        cols_arr = np.arange(gw, dtype=np.float32)
        in_left_foot = (cols_arr >= cx_a_l - rx_a_l * 1.95) & (cols_arr <= cx_a_l + rx_a_l * 1.35)
        in_right_foot = (cols_arr >= cx_a_r - rx_a_r * 1.35) & (cols_arr <= cx_a_r + rx_a_r * 1.95)
        foot_corridor = in_left_foot | in_right_foot
        for r in range(r_ankle + 1, gh):
            stray = grid_mask[r] & (~foot_corridor)
            if np.any(stray):
                grid_mask[r, stray] = False
                part_grid[r, stray] = PART_BG
        # Also remove narrow background bridge between left and right shoes when legs are separated
        if (cx_a_r - rx_a_r * 1.15) > (cx_a_l + rx_a_l * 1.15):
            mid_gap = (cols_arr > cx_a_l + rx_a_l * 1.25) & (cols_arr < cx_a_r - rx_a_r * 1.25)
            for r in range(r_ankle + 1, gh):
                grid_mask[r, mid_gap] = False
                part_grid[r, mid_gap] = PART_BG

    part_full = cv2.resize(part_grid, (target_tex_w, target_tex_h), interpolation=cv2.INTER_NEAREST)

    # 4. Physical scale & optional side-photo depth profile
    height_m = float(np.clip(height_cm / 100.0, 1.25, 2.20))
    width_m = height_m * aspect
    side_profile = _extract_side_depth_profile(side_photo_bytes, gh, height_m)

    # 5. Build true 3D anatomical coordinates + fit-cut leg deformation
    grids = build_anatomical_3d_grids(
        grid_mask=grid_mask,
        part_mask=part_grid,
        landmarks=landmarks,
        leg_info=leg_info,
        height_m=height_m,
        width_m=width_m,
        cut=cut,
        measurements=measurements or {},
        gender=gender,
        side_profile=side_profile,
    )

    # 6. Prepare Front + Back textures and pack into side-by-side UV atlas
    front_tex = tex_bgr.copy()
    if product_color:
        front_tex = _tint_pants_region(front_tex, part_full, product_color)

    back_tex = _synthesize_back_texture(front_tex, tex_mask, part_full, landmarks)

    front_clean = _inpaint_outside_mask(front_tex, tex_mask)
    back_clean = _inpaint_outside_mask(back_tex, tex_mask)

    pad_px = 12
    panel_w = target_tex_w + 2 * pad_px
    panel_h = target_tex_h + 2 * pad_px
    atlas_w = panel_w * 2
    atlas_h = panel_h

    front_padded = cv2.copyMakeBorder(
        front_clean, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REPLICATE
    )
    back_padded = cv2.copyMakeBorder(
        back_clean, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REPLICATE
    )
    atlas_bgr = np.concatenate([front_padded, back_padded], axis=1)

    work_dir.mkdir(parents=True, exist_ok=True)
    atlas_path = work_dir / "avatar_atlas.png"
    cv2.imwrite(str(atlas_path), atlas_bgr)

    u_local = np.linspace(0.0, 1.0, gw, dtype=np.float32)[None, :]
    v_local = np.linspace(1.0, 0.0, gh, dtype=np.float32)[:, None]

    u_front_0 = pad_px / float(atlas_w)
    u_front_1 = (pad_px + target_tex_w) / float(atlas_w)
    u_back_0 = (panel_w + pad_px) / float(atlas_w)
    u_back_1 = (panel_w + pad_px + target_tex_w) / float(atlas_w)
    v_0 = pad_px / float(atlas_h)
    v_1 = (pad_px + target_tex_h) / float(atlas_h)

    u_front = np.broadcast_to(u_front_0 + u_local * (u_front_1 - u_front_0), (gh, gw)).astype(np.float32)
    u_back = np.broadcast_to(u_back_0 + u_local * (u_back_1 - u_back_0), (gh, gw)).astype(np.float32)
    v_uv = np.broadcast_to(v_0 + v_local * (v_1 - v_0), (gh, gw)).astype(np.float32)

    mesh_npz_path = work_dir / "mesh_data.npz"
    np.savez_compressed(
        mesh_npz_path,
        mask=grid_mask.astype(np.uint8),
        x_grid=grids["x_grid"],
        z_grid=grids["z_grid"],
        y_front=grids["y_front"],
        y_back=grids["y_back"],
        u_front=u_front,
        u_back=u_back,
        v_uv=v_uv,
    )

    return {
        "mesh_data_path": str(mesh_npz_path),
        "atlas_path": str(atlas_path),
        "grid_shape": [gh, gw],
        "atlas_shape": [atlas_h, atlas_w],
        "height_m": round(height_m, 3),
        "width_m": round(width_m, 3),
        "landmarks": landmarks,
        "used_side_photo": side_profile is not None,
    }
