"""2K Skin PBR atlas baking, CPU cavity AO, photo micro-normals, and melanin-adaptive ORM.

Runs inside Blender's bundled Python (`bpy`, `bmesh`, `numpy`, and optional `cv2`).
100% pure CPU — zero Cycles, zero OpenGL, zero GPU dependencies.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


_CACHE_VERSION = "v2"

_SKIN_PRESETS = {
    "female": (
        ("young_african_female", "young_darkskinned_female_diffuse.png", (0.376, 0.219, 0.159), "young"),
        ("young_asian_female", "young_lightskinned_female_diffuse3.png", (0.810, 0.618, 0.494), "young"),
        ("young_caucasian_female", "young_lightskinned_female_diffuse.png", (0.809, 0.620, 0.513), "young"),
        ("young_caucasian_female2", "young_lightskinned_female_diffuse2.png", (0.803, 0.602, 0.499), "young"),
        ("middleage_african_female", "middleage_darkskinned_female_diffuse.png", (0.376, 0.219, 0.159), "middleage"),
        ("middleage_asian_female", "middleage_lightskinned_female_diffuse3.png", (0.800, 0.610, 0.490), "middleage"),
        ("middleage_caucasian_female", "middleage_lightskinned_female_diffuse.png", (0.800, 0.612, 0.505), "middleage"),
        ("old_african_female", "old_darkskinned_female_diffuse.png", (0.376, 0.219, 0.159), "old"),
        ("old_asian_female", "old_lightskinned_female_diffuse3.png", (0.790, 0.605, 0.490), "old"),
        ("old_caucasian_female", "old_lightskinned_female_diffuse.png", (0.795, 0.608, 0.505), "old"),
    ),
    "male": (
        ("young_african_male", "young_darkskinned_male_diffuse.png", (0.341, 0.221, 0.160), "young"),
        ("young_asian_male", "young_lightskinned_male_diffuse3.png", (0.781, 0.609, 0.508), "young"),
        ("young_caucasian_male", "young_lightskinned_male_diffuse.png", (0.877, 0.661, 0.537), "young"),
        ("young_caucasian_male2", "young_lightskinned_male_diffuse2.png", (0.781, 0.609, 0.503), "young"),
        ("middleage_african_male", "middleage_darkskinned_male_diffuse.png", (0.341, 0.221, 0.160), "middleage"),
        ("middleage_asian_male", "middleage_lightskinned_male_diffuse3.png", (0.775, 0.602, 0.502), "middleage"),
        ("middleage_caucasian_male", "middleage_lightskinned_male_diffuse.png", (0.840, 0.635, 0.520), "middleage"),
        ("old_african_male", "old_darkskinned_male_diffuse.png", (0.341, 0.221, 0.160), "old"),
        ("old_asian_male", "old_lightskinned_male_diffuse3.png", (0.765, 0.595, 0.498), "old"),
        ("old_caucasian_male", "old_lightskinned_male_diffuse.png", (0.815, 0.622, 0.512), "old"),
    ),
}

# 52 verified hm08 base-mesh body vertex indices for Z-up / -Y-forward head landmarks.
_HM08_FACE_INDICES = {
    # Eyes & eyelids (8)
    "eye_l_in": 166,
    "eye_l_out": 6,
    "eye_l_top": 174,
    "eye_l_bot": 4865,
    "eye_r_in": 6943,
    "eye_r_out": 6790,
    "eye_r_top": 6950,
    "eye_r_bot": 11483,
    # Eyebrows: inner, mid, outer, upper arch, lower arch (10)
    "brow_l_in": 208,
    "brow_l_mid": 223,
    "brow_l_out": 224,
    "brow_l_up": 230,
    "brow_l_low": 205,
    "brow_r_in": 6983,
    "brow_r_mid": 6997,
    "brow_r_out": 6998,
    "brow_r_up": 7003,
    "brow_r_low": 6980,
    # Nose: root, bridge, mid-dorsum, tip, nostrils, alar wings, septum, subnasale (10)
    "nose_top": 169,
    "nose_bridge": 133,
    "nose_mid": 164,
    "nose_tip": 297,
    "nostril_l": 391,
    "nostril_r": 7151,
    "nose_wing_l": 5056,
    "nose_wing_r": 11673,
    "nose_septum": 312,
    "subnasale": 317,
    # Philtrum, Cupid's bow & lips (8)
    "philtrum_l": 5345,
    "philtrum_r": 11947,
    "cupids_bow_l": 456,
    "cupids_bow_r": 7215,
    "lip_top": 362,
    "lip_bot": 5337,
    "lip_l": 369,
    "lip_r": 7129,
    # Nasolabial folds, cheeks, temples, forehead, jawline gonions & chin (16)
    "nasolabial_l": 5075,
    "nasolabial_r": 11690,
    "cheek_l": 5324,
    "cheek_r": 11928,
    "temple_l": 263,
    "temple_r": 7032,
    "temple_high_l": 5200,
    "temple_high_r": 11811,
    "fore_m": 5192,
    "fore_l_mid": 5190,
    "fore_r_mid": 11802,
    "gonion_l": 894,
    "gonion_r": 7596,
    "jaw_l": 5299,
    "jaw_r": 11904,
    "chin": 5225,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def age_bucket(age) -> str:
    try:
        val = float(age)
    except (TypeError, ValueError):
        return "young"
    if val >= 55.0:
        return "old"
    if val >= 35.0:
        return "middleage"
    return "young"


def pick_skin_texture(assets_dir: Path, gender: str, skin_rgb, age=None) -> Path | None:
    skins_dir = assets_dir / "mpfb2" / "data" / "skins"
    presets = _SKIN_PRESETS.get(gender, _SKIN_PRESETS["female"])
    bucket = age_bucket(age)
    bucket_presets = [p for p in presets if p[3] == bucket] or list(presets)
    best_path = None
    best_dist = 1e9
    for folder, fname, mean_rgb, _b in bucket_presets:
        candidate = skins_dir / folder / fname
        if not candidate.is_file():
            continue
        d = sum((skin_rgb[i] - mean_rgb[i]) ** 2 for i in range(3))
        if d < best_dist:
            best_dist = d
            best_path = candidate
    if best_path is not None:
        return best_path
    for folder, fname, mean_rgb, _b in presets:
        candidate = skins_dir / folder / fname
        if candidate.is_file():
            d = sum((skin_rgb[i] - mean_rgb[i]) ** 2 for i in range(3))
            if d < best_dist:
                best_dist = d
                best_path = candidate
    return best_path


def _find_mpfb_textures_dir() -> Path | None:
    try:
        for mod in list(__import__("sys").modules.values()):
            if getattr(mod, "__name__", "").endswith("mpfb.services.locationservice"):
                loc = getattr(mod, "LocationService", None)
                if loc is not None:
                    p = Path(str(loc.get_mpfb_data("textures")))
                    if p.is_dir():
                        return p
    except Exception:
        pass
    ext = (
        Path.home()
        / "AppData"
        / "Roaming"
        / "Blender Foundation"
        / "Blender"
        / "5.3"
        / "extensions"
        / "user_default"
        / "mpfb"
        / "data"
        / "textures"
    )
    return ext if ext.is_dir() else None


def pack_numpy_image(
    name: str,
    arr: np.ndarray,
    colorspace: str = "sRGB",
    quality: int = 92,
    *,
    file_format: str = "JPEG",
):
    """Pack a float image for glTF without throwing away material detail.

    Color maps are compact JPEGs, while data maps (normal/ORM) should be PNGs.
    JPEG ringing in a normal or ambient-occlusion map is especially visible as
    shimmering skin when the viewer rotates a close-up avatar.
    """
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
    tmp_img = bpy.data.images.new(f"__tmp_{name}", w, h, alpha=False)
    try:
        tmp_img.colorspace_settings.name = colorspace
    except Exception:
        pass
    tmp_img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    prev_q = None
    try:
        prev_q = int(bpy.context.scene.render.image_settings.quality)
        bpy.context.scene.render.image_settings.quality = int(max(70, min(95, quality)))
    except Exception:
        prev_q = None
    try:
        fmt = str(file_format or "JPEG").upper()
        if fmt not in {"JPEG", "PNG"}:
            raise ValueError(f"Unsupported packed image format: {fmt}")
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / f"{name}.{ 'png' if fmt == 'PNG' else 'jpg' }"
            tmp_img.filepath_raw = str(image_path)
            tmp_img.file_format = fmt
            tmp_img.save()
            bpy.data.images.remove(tmp_img)
            packed = bpy.data.images.load(str(image_path))
            packed.name = name
            try:
                packed.colorspace_settings.name = colorspace
            except Exception:
                pass
            packed.pack()
            return packed
    finally:
        if prev_q is not None:
            try:
                bpy.context.scene.render.image_settings.quality = prev_q
            except Exception:
                pass


def pack_numpy_jpeg(name: str, arr: np.ndarray, colorspace: str = "sRGB", quality: int = 92):
    """Backward-compatible JPEG helper for colour textures."""
    return pack_numpy_image(name, arr, colorspace=colorspace, quality=quality, file_format="JPEG")


def _load_image_array(path: Path, width: int, height: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path))
    if int(img.size[0]) != width or int(img.size[1]) != height:
        img.scale(width, height)
    ch = int(img.channels)
    buf = np.empty(height * width * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return np.clip(buf.reshape(height, width, ch), 0.0, 1.0)


def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable box blur using cumulative sums (zero SciPy/cv2 dependency)."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    inv_k = 1.0 / float(k)
    extra = ((0, 0),) * max(0, img.ndim - 2)
    pad_y = np.pad(img, ((radius + 1, radius), (0, 0)) + extra, mode="edge")
    cs_y = np.cumsum(pad_y, axis=0)
    blur_y = (cs_y[k:] - cs_y[:-k]) * inv_k
    pad_x = np.pad(blur_y, ((0, 0), (radius + 1, radius)) + extra, mode="edge")
    cs_x = np.cumsum(pad_x, axis=1)
    return ((cs_x[:, k:] - cs_x[:, :-k]) * inv_k)[: img.shape[0], : img.shape[1]]


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation by `radius` pixels (4-neighborhood). No OpenCV required."""
    acc = np.clip(mask.astype(np.float32), 0.0, 1.0)
    for _ in range(max(0, int(radius))):
        pad = np.pad(acc, 1, mode="edge")
        acc = np.maximum(
            np.maximum(np.maximum(pad[1:-1, 1:-1], pad[:-2, 1:-1]), pad[2:, 1:-1]),
            np.maximum(pad[1:-1, :-2], pad[1:-1, 2:]),
        )
    return acc


def _front_hairline_alpha(coords: np.ndarray) -> np.ndarray | None:
    """4 mm Gaussian under the Rule-of-Thirds hairline curve. Peak alpha 0.22, no sine waves."""
    n = int(coords.shape[0])

    def co(name: str):
        i = _HM08_FACE_INDICES.get(name)
        if i is None or i >= n:
            return None
        return coords[i]

    brows = [p for p in (co(name) for name in ("brow_l_mid", "brow_r_mid", "brow_l_up", "brow_r_up")) if p is not None]
    nose = co("subnasale")
    if nose is None:
        nose = co("nose_tip")
    temple_l, temple_r, chin = co("temple_l"), co("temple_r"), co("chin")
    if len(brows) < 2 or nose is None or temple_l is None or temple_r is None:
        return None
    brow_z = float(np.mean([p[2] for p in brows]))
    nose_base_z = float(nose[2])
    head_cx = float(0.5 * (temple_l[0] + temple_r[0]))
    head_cy = float(0.5 * (temple_l[1] + temple_r[1]))
    base = brow_z + 0.96 * (brow_z - nose_base_z)
    dx = (coords[:, 0] - head_cx) / 0.065
    z_target = base - 0.014 * np.minimum(1.0, dx * dx)
    band = np.exp(-((coords[:, 2] - (z_target - 0.002)) / 0.004) ** 2)
    front = (coords[:, 1] < (head_cy + 0.01)) & (np.abs(coords[:, 0] - head_cx) < 0.085)
    if chin is not None:
        front = front & (coords[:, 2] > float(chin[2]) + 0.006)
    return np.where(front, np.minimum(0.22, band * 0.22), 0.0).astype(np.float32)


def _gaussian_blur_f32(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 2D or 3D float32 Gaussian blur using OpenCV when available, else box-blur cascade."""
    if sigma <= 0.2:
        return img
    if cv2 is not None:
        return cv2.GaussianBlur(np.ascontiguousarray(img, dtype=np.float32), (0, 0), sigmaX=float(sigma))
    rad = max(1, int(round(sigma * 1.4)))
    if img.ndim == 2:
        return _box_blur(_box_blur(img, rad), max(1, rad // 2))
    return np.stack([_box_blur(_box_blur(img[:, :, c], rad), max(1, rad // 2)) for c in range(img.shape[2])], axis=-1)


def _scharr_grad(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Scharr gradients (d/dx, d/dy) on a 2D float32 array."""
    f = np.ascontiguousarray(field, dtype=np.float32)
    if cv2 is not None:
        gx = cv2.Scharr(f, cv2.CV_32F, 1, 0) / 32.0
        gy = cv2.Scharr(f, cv2.CV_32F, 0, 1) / 32.0
        return gx, gy
    p = np.pad(f, 1, mode="edge")
    gx = (3.0 * (p[:-2, 2:] - p[:-2, :-2]) + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2]) + 3.0 * (p[2:, 2:] - p[2:, :-2])) / 32.0
    gy = (3.0 * (p[2:, :-2] - p[:-2, :-2]) + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1]) + 3.0 * (p[2:, 2:] - p[:-2, 2:])) / 32.0
    return gx.astype(np.float32), gy.astype(np.float32)


def _save_array_as_file(arr: np.ndarray, out_path: Path, fmt: str = "JPEG") -> None:
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
    img = bpy.data.images.new("__cache_bake", w, h, alpha=(fmt == "PNG"))
    img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out_path)
    img.file_format = fmt
    img.save()
    bpy.data.images.remove(img)


def rgb_to_cie_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float32 [0, 1] (..., 3) to CIE L*a*b* (D65, L* in [0, 100])."""
    srgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    if cv2 is not None and srgb.ndim >= 2 and srgb.shape[-1] == 3:
        orig_shape = srgb.shape
        buf = srgb.reshape(1, -1, 3) if srgb.ndim == 2 else np.ascontiguousarray(srgb)
        lab = cv2.cvtColor(buf, cv2.COLOR_RGB2Lab)
        return lab.reshape(orig_shape).astype(np.float32)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kap * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kap * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kap * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def cie_lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (..., 3) back to sRGB float32 [0, 1]."""
    lab_f = np.asarray(lab, dtype=np.float32)
    if cv2 is not None and lab_f.ndim >= 2 and lab_f.shape[-1] == 3:
        orig_shape = lab_f.shape
        buf = lab_f.reshape(1, -1, 3) if lab_f.ndim == 2 else np.ascontiguousarray(lab_f)
        rgb = cv2.cvtColor(buf, cv2.COLOR_Lab2RGB)
        return np.clip(rgb.reshape(orig_shape), 0.0, 1.0).astype(np.float32)
    L, a, b_ch = lab_f[..., 0], lab_f[..., 1], lab_f[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b_ch / 200.0
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    x = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kap) * 0.95047
    y = np.where(L > kap * eps, ((L + 16.0) / 116.0) ** 3, L / kap)
    z = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kap) * 1.08883
    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    return np.clip(
        np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (np.maximum(lin, 1e-6) ** (1.0 / 2.4)) - 0.055),
        0.0,
        1.0,
    ).astype(np.float32)


def cie_lab_delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    diff = np.asarray(lab_a, dtype=np.float32) - np.asarray(lab_b, dtype=np.float32)
    return float(np.sqrt(np.sum(diff * diff)))


def compute_melanin_profile(skin_rgb, fitzpatrick_type: int | None = None) -> dict[str, float | int | tuple[float, float, float]]:
    """Compute Fitzpatrick I-VI melanin index, SSS warmth, and Fresnel roughness contrast [0.42-0.56]."""
    lab = rgb_to_cie_lab(np.array(skin_rgb, dtype=np.float32).reshape(1, 3))[0]
    l_star = float(lab[0])
    if fitzpatrick_type is None or int(fitzpatrick_type) not in (1, 2, 3, 4, 5, 6):
        if l_star >= 78.0:
            fitz = 1
        elif l_star >= 68.0:
            fitz = 2
        elif l_star >= 56.0:
            fitz = 3
        elif l_star >= 44.0:
            fitz = 4
        elif l_star >= 32.0:
            fitz = 5
        else:
            fitz = 6
    else:
        fitz = int(fitzpatrick_type)

    melanin = _clamp((82.0 - l_star) / 56.0, 0.0, 1.0)
    # Blend discrete phototype anchor with continuous LAB L*
    melanin = _clamp(0.75 * melanin + 0.25 * ((fitz - 1) / 5.0), 0.0, 1.0)

    # Calibrated Fresnel roughness contrast strictly in [0.42, 0.56]:
    # Deep melanin skin (V-VI) uses richer satin roughness to prevent chalky grey washout.
    tzone_rough = _clamp(0.42 + 0.02 * (1.0 - melanin), 0.42, 0.45)
    cheek_rough = _clamp(0.54 - 0.05 * melanin, 0.47, 0.55)
    body_rough = _clamp(0.56 - 0.04 * melanin, 0.50, 0.56)
    specular_level = _clamp(0.42 - 0.07 * melanin, 0.34, 0.44)

    # Warm hemoglobin/melanin subsurface scatter tint
    sss_tint = (
        1.0 + 0.14 * (1.0 - 0.35 * melanin),
        1.0 - 0.05 * (1.0 - 0.20 * melanin),
        1.0 - 0.13 * (1.0 - 0.15 * melanin),
    )
    return {
        "fitzpatrick_type": fitz,
        "l_star": l_star,
        "melanin_index": melanin,
        "tzone_rough": tzone_rough,
        "cheek_rough": cheek_rough,
        "body_rough": body_rough,
        "specular_level": specular_level,
        "sss_strength": _clamp(0.16 + 0.08 * (1.0 - 0.45 * melanin), 0.12, 0.24),
        "sss_tint": sss_tint,
    }


def ensure_skin_aux_maps(assets_dir: Path) -> dict[str, Path]:
    """Resolve pre-cached static skin Normal/ORM maps and generate SSS-tint + face-mask maps."""
    cache_root = assets_dir / "cache"
    pre_norm = cache_root / "skin_pore_normal_1024.jpg"
    pre_orm = cache_root / "skin_base_orm_1024.jpg"

    cache_dir = cache_root / "skin_pbr"
    ver_file = cache_dir / "version.txt"
    paths = {
        "normal": pre_norm if pre_norm.is_file() else (cache_dir / "skin_normal_1024.jpg"),
        "orm": pre_orm if pre_orm.is_file() else (cache_dir / "skin_orm_1024.jpg"),
        "sss": cache_dir / "skin_sss_tint_1024.jpg",
        "face_mask": cache_dir / "skin_face_mask_1024.png",
    }
    if (
        ver_file.is_file()
        and ver_file.read_text(encoding="utf-8").strip() == _CACHE_VERSION
        and all(p.is_file() for p in paths.values())
    ):
        return paths

    tex_dir = _find_mpfb_textures_dir()
    size = 1024

    def _mask(fname: str) -> np.ndarray:
        if tex_dir is None:
            return np.zeros((size, size), dtype=np.float32)
        arr = _load_image_array(tex_dir / fname, size, size)
        if arr is None:
            return np.zeros((size, size), dtype=np.float32)
        return arr[:, :, 0]

    face_m = _mask("mpfb_face.jpg")
    lips_m = _mask("mpfb_lips.jpg")
    eyelids_m = _mask("mpfb_eyelids.jpg")
    ears_m = _mask("mpfb_ears.jpg")
    nails_m = _mask("mpfb_fingernails.jpg")

    if not paths["normal"].is_file():
        rng = np.random.default_rng(101)
        fine_noise = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        pore_pits = _box_blur(fine_noise, 1) - _box_blur(fine_noise, 4)
        macro_grain = _box_blur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 3)
        yy, _xx = np.mgrid[0:size, 0:size].astype(np.float32)
        lip_lines = np.sin(yy * 0.85 + 0.4 * macro_grain) * lips_m
        amp = 0.042 * np.clip(face_m, 0.25, 1.0) + 0.014 * (1.0 - face_m)
        height_map = amp * pore_pits + 0.012 * macro_grain + 0.028 * lip_lines
        dx = np.roll(height_map, -1, axis=1) - np.roll(height_map, 1, axis=1)
        dy = np.roll(height_map, -1, axis=0) - np.roll(height_map, 1, axis=0)
        nx, ny, nz = -dx * 1.6, -dy * 1.6, np.ones_like(height_map)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        norm_rgb = np.stack(
            [0.5 + 0.5 * (nx * inv_len), 0.5 + 0.5 * (ny * inv_len), 0.5 + 0.5 * (nz * inv_len)],
            axis=-1,
        )
        _save_array_as_file(norm_rgb, paths["normal"], "JPEG")

    if not paths["orm"].is_file():
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        macro_grain = _box_blur(np.random.default_rng(102).normal(0.0, 1.0, (size, size)).astype(np.float32), 3)
        ao = np.ones((size, size), dtype=np.float32)
        ao -= 0.24 * _box_blur(eyelids_m, 4)
        ao -= 0.20 * _box_blur(ears_m, 4)
        ao -= 0.12 * _box_blur(lips_m, 3)
        ao -= 0.10 * _box_blur(nails_m, 2)
        ao = np.clip(ao, 0.64, 1.0)
        tzone = np.exp(-(((xx / size - 0.86) / 0.07) ** 2 + ((yy / size - 0.48) / 0.07) ** 2)) * face_m
        rough = np.full((size, size), 0.56, dtype=np.float32)
        rough = rough * (1.0 - face_m) + 0.54 * face_m
        rough = rough * (1.0 - np.clip(tzone, 0.0, 1.0)) + 0.44 * np.clip(tzone, 0.0, 1.0)
        rough = rough * (1.0 - lips_m) + 0.45 * lips_m
        rough = rough * (1.0 - nails_m) + 0.28 * nails_m
        rough = np.clip(rough + 0.014 * macro_grain, 0.24, 0.68)
        _save_array_as_file(np.stack([ao, rough, np.zeros_like(ao)], axis=-1), paths["orm"], "JPEG")

    if not paths["sss"].is_file():
        sss_arr = _load_image_array(tex_dir / "sss.png", size, size) if tex_dir else None
        if sss_arr is not None:
            sss_rgb = sss_arr[:, :, :3]
            sss_rel = np.clip(0.5 + 0.35 * (sss_rgb - sss_rgb.mean(axis=(0, 1), keepdims=True)), 0.0, 1.0)
        else:
            sss_rel = np.full((size, size, 3), 0.5, dtype=np.float32)
        _save_array_as_file(sss_rel, paths["sss"], "JPEG")

    if not paths["face_mask"].is_file():
        soft_face = np.clip(_box_blur(face_m, 10), 0.0, 1.0)
        _save_array_as_file(np.repeat(soft_face[:, :, None], 3, axis=-1), paths["face_mask"], "PNG")

    cache_dir.mkdir(parents=True, exist_ok=True)
    ver_file.write_text(_CACHE_VERSION, encoding="utf-8")
    return paths


def _dilate_uv_mask(img: np.ndarray, filled: np.ndarray, passes: int = 2) -> np.ndarray:
    """Fill unrasterized UV border texels from filled neighbors so bilinear filtering never samples zeros."""
    out = img.copy()
    mask = filled.copy()
    for _ in range(passes):
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            s_val = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            s_msk = np.roll(np.roll(mask, dy, axis=0), dx, axis=1).astype(np.float32)
            acc += s_val * s_msk
            cnt += s_msk
        grow = (~mask) & (cnt > 0.0)
        if not np.any(grow):
            break
        out[grow] = acc[grow] / cnt[grow]
        mask |= grow
    return out


def _rasterize_vertex_scalar_uv(
    mesh,
    vertex_vals: np.ndarray,
    uv_size: int = 1024,
    default_val: float = 1.0,
    valid_vert_mask: np.ndarray | None = None,
    uv_u_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized barycentric UV triangle rasterization of a per-vertex scalar field."""
    out = np.full((uv_size, uv_size), float(default_val), dtype=np.float32)
    filled = np.zeros((uv_size, uv_size), dtype=bool)
    if not mesh.uv_layers or mesh.uv_layers.active is None or len(mesh.vertices) == 0:
        return out, filled

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    if n_tris == 0:
        return out, filled

    tri_v = np.empty((n_tris, 3), dtype=np.int32)
    tri_l = np.empty((n_tris, 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_v.ravel())
    mesh.loop_triangles.foreach_get("loops", tri_l.ravel())

    n_loops = len(mesh.loops)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uv_flat)
    uv_all = uv_flat.reshape(n_loops, 2)

    tri_uv = uv_all[tri_l]  # (T, 3, 2)
    keep = np.ones(n_tris, dtype=bool)
    if valid_vert_mask is not None:
        keep &= valid_vert_mask[tri_v[:, 0]] & valid_vert_mask[tri_v[:, 1]] & valid_vert_mask[tri_v[:, 2]]
    if uv_u_min > 0.0:
        keep &= tri_uv[:, :, 0].max(axis=1) >= uv_u_min
    tri_v = tri_v[keep]
    tri_uv = tri_uv[keep]
    if tri_v.shape[0] == 0:
        return out, filled

    scale = float(uv_size - 1)
    u = tri_uv[:, :, 0] * scale
    v = tri_uv[:, :, 1] * scale
    u0, u1, u2 = u[:, 0], u[:, 1], u[:, 2]
    v0, v1, v2 = v[:, 0], v[:, 1], v[:, 2]
    denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)

    x0 = np.clip(np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32), 0, uv_size - 1)
    x1 = np.clip(np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32), 0, uv_size - 1)
    y0 = np.clip(np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32), 0, uv_size - 1)
    y1 = np.clip(np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32), 0, uv_size - 1)
    w_box = x1 - x0 + 1
    h_box = y1 - y0 + 1
    area = w_box * h_box
    tri_ok = (np.abs(denom) > 1e-5) & (w_box <= uv_size // 2) & (h_box <= uv_size // 2) & (area > 0) & (area <= 32768)
    if not np.any(tri_ok):
        return out, filled

    tri_v = tri_v[tri_ok]
    u0, u1, u2 = u0[tri_ok], u1[tri_ok], u2[tri_ok]
    v0, v1, v2 = v0[tri_ok], v1[tri_ok], v2[tri_ok]
    denom = denom[tri_ok]
    x0, y0 = x0[tri_ok], y0[tri_ok]
    w_box, area = w_box[tri_ok], area[tri_ok]

    # Vectorized candidate pixel generation across all valid triangles
    t_idx = np.repeat(np.arange(tri_v.shape[0], dtype=np.int32), area)
    starts = np.cumsum(area, dtype=np.int64) - area
    local = np.arange(t_idx.shape[0], dtype=np.int64) - starts[t_idx]
    wb = w_box[t_idx]
    px = x0[t_idx] + (local % wb).astype(np.int32)
    py = y0[t_idx] + (local // wb).astype(np.int32)

    gx = px.astype(np.float32)
    gy = py.astype(np.float32)
    inv_d = 1.0 / denom[t_idx]
    b0 = ((v1[t_idx] - v2[t_idx]) * (gx - u2[t_idx]) + (u2[t_idx] - u1[t_idx]) * (gy - v2[t_idx])) * inv_d
    b1 = ((v2[t_idx] - v0[t_idx]) * (gx - u2[t_idx]) + (u0[t_idx] - u2[t_idx]) * (gy - v2[t_idx])) * inv_d
    b2 = 1.0 - b0 - b1
    inside = (b0 >= -0.015) & (b1 >= -0.015) & (b2 >= -0.015)
    if not np.any(inside):
        return out, filled

    ti = t_idx[inside]
    vals = (
        b0[inside] * vertex_vals[tri_v[ti, 0]]
        + b1[inside] * vertex_vals[tri_v[ti, 1]]
        + b2[inside] * vertex_vals[tri_v[ti, 2]]
    )
    iy = py[inside]
    ix = px[inside]
    out[iy, ix] = vals
    filled[iy, ix] = True
    out = _dilate_uv_mask(out, filled, passes=1)
    return out, filled


def _non_helper_vertex_mask(obj) -> np.ndarray:
    mesh = obj.data
    n_verts = len(mesh.vertices)
    valid = np.ones(n_verts, dtype=bool)
    helper_gids = {
        vg.index
        for vg in obj.vertex_groups
        if vg.name in ("HelperGeometry", "JointCubes") or vg.name.startswith("helper-")
    }
    if not helper_gids:
        return valid
    body_vg = obj.vertex_groups.get("body")
    body_gid = body_vg.index if body_vg is not None else None
    for v in mesh.vertices:
        gids = {g.group for g in v.groups}
        if body_gid is not None and body_gid in gids:
            continue
        if gids & helper_gids:
            valid[v.index] = False
    return valid


def bake_cpu_cavity_ao(obj, uv_size: int = 1024) -> np.ndarray:
    """Pure-CPU headless BMesh + NumPy anatomical cavity AO & curvature baker (< 0.4s CPU).

    Computes multi-scale discrete mean curvature & concave neighborhood occlusion on the
    morphed hm08 mesh (clavicle hollows, neck sternocleidomastoid tendons, under-chin shadow,
    ear concha, nostrils, philtrum, eyelid creases, armpits, inner elbows, finger webbing,
    and knee contours) and rasterizes via UV triangle interpolation into `(uv_size, uv_size)`.
    """
    mesh = obj.data
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    if n_verts == 0 or n_edges == 0:
        return np.ones((uv_size, uv_size), dtype=np.float32)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    coords = np.empty(n_verts * 3, dtype=np.float32)
    norms = np.empty(n_verts * 3, dtype=np.float32)
    edges = np.empty(n_edges * 2, dtype=np.int32)
    mesh.vertices.foreach_get("co", coords)
    mesh.vertices.foreach_get("normal", norms)
    mesh.edges.foreach_get("vertices", edges)
    coords = coords.reshape(n_verts, 3)
    norms = norms.reshape(n_verts, 3)
    edges = edges.reshape(n_edges, 2)

    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = norms / np.maximum(n_len, 1e-6)

    valid_v = _non_helper_vertex_mask(obj)
    e_valid = valid_v[edges[:, 0]] & valid_v[edges[:, 1]]
    if np.any(e_valid):
        edges = edges[e_valid]

    u_idx = edges[:, 0]
    v_idx = edges[:, 1]
    diff = coords[v_idx] - coords[u_idx]
    elen = np.linalg.norm(diff, axis=1).astype(np.float32)
    inv_elen = 1.0 / np.maximum(elen, 1e-5)

    # 1. 1-ring mean neighbor position & mean edge length
    deg = np.zeros(n_verts, dtype=np.float32)
    np.add.at(deg, u_idx, 1.0)
    np.add.at(deg, v_idx, 1.0)
    deg_safe = np.maximum(deg, 1.0)

    mean_p = np.zeros((n_verts, 3), dtype=np.float32)
    np.add.at(mean_p, u_idx, coords[v_idx])
    np.add.at(mean_p, v_idx, coords[u_idx])
    mean_p /= deg_safe[:, None]

    mean_l = np.zeros(n_verts, dtype=np.float32)
    np.add.at(mean_l, u_idx, elen)
    np.add.at(mean_l, v_idx, elen)
    mean_l /= deg_safe

    # Positive dot((mean_P - P), N) => concave hollow/crease
    lap1 = np.sum((mean_p - coords) * norms, axis=1)
    c1 = np.clip(lap1 / np.maximum(mean_l, 1e-4), 0.0, 1.5)

    # 2. 1-ring horizon elevation angle sin(theta) = max(0, dot(P_v - P_u, N_u) / |P_v - P_u|)
    sin_uv = np.clip(np.sum(diff * norms[u_idx], axis=1) * inv_elen, 0.0, 1.0)
    sin_vu = np.clip(np.sum(-diff * norms[v_idx], axis=1) * inv_elen, 0.0, 1.0)
    horizon = np.zeros(n_verts, dtype=np.float32)
    np.add.at(horizon, u_idx, sin_uv)
    np.add.at(horizon, v_idx, sin_vu)
    horizon /= deg_safe

    # 3. 3-ring diffused neighborhood occlusion (clavicles, neck tendons, under-chin, armpits, elbows, knees)
    p_smooth = mean_p.copy()
    for _ in range(3):
        acc = np.zeros((n_verts, 3), dtype=np.float32)
        np.add.at(acc, u_idx, p_smooth[v_idx])
        np.add.at(acc, v_idx, p_smooth[u_idx])
        p_smooth = acc / deg_safe[:, None]
    lap3 = np.sum((p_smooth - coords) * norms, axis=1)
    c3 = np.clip(lap3 / np.maximum(2.5 * mean_l, 0.004), 0.0, 1.5)

    # Gentle downward-facing under-chin / armpit ambient drop
    down_shade = np.clip((-norms[:, 2] - 0.30) / 0.70, 0.0, 1.0) * 0.20

    concavity = np.clip(1.15 * c1 + 1.45 * c3 + 1.25 * horizon + down_shade, 0.0, 1.0)
    vert_ao = np.clip(1.0 - 0.54 * concavity, 0.46, 1.0).astype(np.float32)

    # 1-pass neighbor smoothing to keep transitions silky across triangles
    ao_smooth = np.zeros(n_verts, dtype=np.float32)
    np.add.at(ao_smooth, u_idx, vert_ao[v_idx])
    np.add.at(ao_smooth, v_idx, vert_ao[u_idx])
    ao_smooth /= deg_safe
    vert_ao = np.clip(0.68 * vert_ao + 0.32 * ao_smooth, 0.46, 1.0).astype(np.float32)

    # Rasterize linear per-vertex field at 384px (~7x faster than 1024px) and upsample smoothly
    rast_size = 384 if uv_size > 512 else uv_size
    cavity_rast, _ = _rasterize_vertex_scalar_uv(mesh, vert_ao, uv_size=rast_size, default_val=1.0, valid_vert_mask=valid_v)
    if rast_size != uv_size:
        cavity_ao = _upsample_like(cavity_rast, (uv_size, uv_size))
        return np.clip(cavity_ao, 0.46, 1.0).astype(np.float32)
    return cavity_rast


def capture_mesh_face_landmarks(obj) -> dict[str, tuple[float, float]]:
    """Capture deformed 3D (x, z) facial anchor coordinates across all 52 verified hm08 vertices."""
    verts = obj.data.vertices
    n_verts = len(verts)
    out: dict[str, tuple[float, float]] = {}
    for name, idx in _HM08_FACE_INDICES.items():
        if idx < n_verts:
            co = verts[idx].co
            out[name] = (float(co.x), float(co.z))
    if "eye_l_in" in out and "eye_l_out" in out:
        out["eye_l"] = (
            0.5 * (out["eye_l_in"][0] + out["eye_l_out"][0]),
            0.5 * (out["eye_l_in"][1] + out["eye_l_out"][1]) - 0.005,
        )
    if "eye_r_in" in out and "eye_r_out" in out:
        out["eye_r"] = (
            0.5 * (out["eye_r_in"][0] + out["eye_r_out"][0]),
            0.5 * (out["eye_r_in"][1] + out["eye_r_out"][1]) - 0.005,
        )
    if "lip_top" in out and "lip_bot" in out:
        out["lip_mid"] = (
            0.5 * (out["lip_top"][0] + out["lip_bot"][0]),
            0.5 * (out["lip_top"][1] + out["lip_bot"][1]),
        )
    return out


def add_face_identity_decal(
    obj,
    face_path: str | None,
    face_landmarks: dict | None,
    mesh_landmarks: dict[str, tuple[float, float]] | None,
) -> bool:
    """Add a landmark-aligned portrait layer when UV-atlas projection is weak.

    MPFB's skin atlas is coherent for a full body but can underweight a portrait
    near the centre of the face. This layer uses the same eye/chin anchors as
    the atlas projection and preserves visible identity detail without changing
    base mesh topology.
    """
    path = Path(face_path) if face_path else None
    m = dict(mesh_landmarks or {})
    p = face_landmarks if isinstance(face_landmarks, dict) else {}
    needed = ("eye_l", "eye_r", "chin")
    if path is None or not path.is_file() or any(k not in m or k not in p for k in needed):
        return False
    try:
        photo = bpy.data.images.load(str(path), check_existing=False)
        src = np.array(
            [[m["eye_l"][0], m["eye_l"][1], 1.0], [m["eye_r"][0], m["eye_r"][1], 1.0], [m["chin"][0], m["chin"][1], 1.0]],
            dtype=np.float64,
        )
        dst = np.array(
            [[float(p["eye_l"][0]), float(p["eye_l"][1])], [float(p["eye_r"][0]), float(p["eye_r"][1])], [float(p["chin"][0]), float(p["chin"][1])]],
            dtype=np.float64,
        )
        if abs(np.linalg.det(src)) < 1e-8:
            bpy.data.images.remove(photo)
            return False
        affine = np.linalg.solve(src, dst)
    except Exception:
        try:
            bpy.data.images.remove(photo)
        except Exception:
            pass
        return False

    mesh = obj.data
    mesh.calc_loop_triangles()
    eye_l, eye_r, chin = m["eye_l"], m["eye_r"], m["chin"]
    eye_dist = max(0.035, abs(eye_r[0] - eye_l[0]))
    face_h = max(0.055, abs(0.5 * (eye_l[1] + eye_r[1]) - chin[1]))
    cx = 0.5 * (eye_l[0] + eye_r[0])
    z_lo = chin[1] - 0.12 * face_h
    z_hi = 0.5 * (eye_l[1] + eye_r[1]) + 1.05 * face_h
    x_lim = 1.42 * eye_dist
    selected = []
    for tri in mesh.loop_triangles:
        if tri.normal.y > -0.08:
            continue
        vs = [mesh.vertices[index] for index in tri.vertices]
        if all(z_lo <= v.co.z <= z_hi and abs(v.co.x - cx) <= x_lim for v in vs):
            selected.append((tri, vs))
    if len(selected) < 12:
        bpy.data.images.remove(photo)
        return False

    old_to_new = {}
    positions = []
    uvs = []
    faces = []
    for tri, vs in selected:
        face = []
        for index, vert in zip(tri.vertices, vs):
            out_i = old_to_new.get(index)
            if out_i is None:
                out_i = len(positions)
                old_to_new[index] = out_i
                co = vert.co - vert.normal * 0.00065
                positions.append((float(co.x), float(co.y), float(co.z)))
                uv = np.array([float(vert.co.x), float(vert.co.z), 1.0]) @ affine
                uvs.append((float(np.clip(uv[0], 0.0, 1.0)), float(np.clip(uv[1], 0.0, 1.0))))
            face.append(out_i)
        faces.append(tuple(face))

    decal_mesh = bpy.data.meshes.new("MPFBFaceIdentityProjection")
    decal_mesh.from_pydata(positions, [], faces)
    decal_mesh.update()
    uv_layer = decal_mesh.uv_layers.new(name="UVMap")
    for poly in decal_mesh.polygons:
        for loop_index in poly.loop_indices:
            uv_layer.data[loop_index].uv = uvs[decal_mesh.loops[loop_index].vertex_index]
    decal = bpy.data.objects.new("MPFBFaceIdentityProjection", decal_mesh)
    bpy.context.scene.collection.objects.link(decal)

    mat = bpy.data.materials.new("MPFBFaceIdentityMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.49
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = photo
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    decal_mesh.materials.append(mat)
    return True


def _augment_photo_landmarks(photo_pts: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Fill derived 52-anchor landmarks on the photo crop when upstream FaceMesh supplies the core 34."""
    out = dict(photo_pts)

    def _lerp_pt(a_k: str, b_k: str, t: float) -> tuple[float, float] | None:
        a = out.get(a_k)
        b = out.get(b_k)
        if a is None or b is None:
            return None
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    if "eye_l" in out and "eye_r" in out and "chin" in out:
        eye_dist = max(1e-3, abs(out["eye_r"][0] - out["eye_l"][0]))
        face_h = max(1e-3, abs(0.5 * (out["eye_l"][1] + out["eye_r"][1]) - out["chin"][1]))
    else:
        eye_dist = 0.25
        face_h = 0.40

    # Brow upper & lower arches
    for side in ("l", "r"):
        bm = out.get(f"brow_{side}_mid")
        if bm is not None:
            out.setdefault(f"brow_{side}_up", (bm[0], _clamp(bm[1] + 0.04 * face_h, 0.0, 1.0)))
            out.setdefault(f"brow_{side}_low", (bm[0], _clamp(bm[1] - 0.04 * face_h, 0.0, 1.0)))

    # Nose dorsum, wings & septum
    if "nose_bridge" in out and "eye_l_in" in out and "eye_r_in" in out:
        out.setdefault("nose_top", (out["nose_bridge"][0], _clamp(out["nose_bridge"][1] + 0.05 * face_h, 0.0, 1.0)))
    p = _lerp_pt("nose_bridge", "nose_tip", 0.52)
    if p is not None:
        out.setdefault("nose_mid", p)
    for side in ("l", "r"):
        if f"nostril_{side}" in out and f"cheek_{side}" in out:
            p_w = _lerp_pt(f"nostril_{side}", f"cheek_{side}", 0.22)
            if p_w is not None:
                out.setdefault(f"nose_wing_{side}", p_w)
    if "subnasale" in out and "nose_tip" in out:
        p_s = _lerp_pt("subnasale", "nose_tip", 0.25)
        if p_s is not None:
            out.setdefault("nose_septum", p_s)

    # Philtrum, cupid's bow & nasolabial folds
    for side in ("l", "r"):
        if "subnasale" in out and f"lip_{side}" in out and "lip_top" in out:
            cb_x = out["lip_top"][0] + (out[f"lip_{side}"][0] - out["lip_top"][0]) * 0.28
            cb_y = out["lip_top"][1] + 0.015 * face_h
            out.setdefault(f"cupids_bow_{side}", (_clamp(cb_x, 0.0, 1.0), _clamp(cb_y, 0.0, 1.0)))
            ph_y = 0.5 * (out["subnasale"][1] + cb_y)
            out.setdefault(f"philtrum_{side}", (_clamp(cb_x * 0.9 + out["subnasale"][0] * 0.1, 0.0, 1.0), _clamp(ph_y, 0.0, 1.0)))
        if f"nostril_{side}" in out and f"lip_{side}" in out and f"cheek_{side}" in out:
            nl_x = 0.52 * out[f"nostril_{side}"][0] + 0.30 * out[f"lip_{side}"][0] + 0.18 * out[f"cheek_{side}"][0]
            nl_y = 0.58 * out[f"nostril_{side}"][1] + 0.42 * out[f"lip_{side}"][1]
            out.setdefault(f"nasolabial_{side}", (_clamp(nl_x, 0.0, 1.0), _clamp(nl_y, 0.0, 1.0)))

    # High temples, forehead mid-sides, and jaw gonions
    for side in ("l", "r"):
        if f"temple_{side}" in out and "fore_m" in out:
            out.setdefault(
                f"temple_high_{side}",
                (out[f"temple_{side}"][0], _clamp(0.55 * out[f"temple_{side}"][1] + 0.45 * out["fore_m"][1], 0.0, 1.0)),
            )
            p_fm = _lerp_pt("fore_m", f"temple_high_{side}", 0.55)
            if p_fm is not None:
                out.setdefault(f"fore_{side}_mid", p_fm)
        if f"jaw_{side}" in out and f"temple_{side}" in out:
            sgn = -1.0 if side == "l" else 1.0
            out.setdefault(
                f"gonion_{side}",
                (_clamp(out[f"jaw_{side}"][0] + sgn * 0.05 * eye_dist, 0.0, 1.0), out[f"jaw_{side}"][1]),
            )
    return out


def _add_boundary_anchors(pts: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    out = dict(pts)
    if all(k in out for k in ("fore_m", "temple_l", "temple_r", "eye_l", "eye_r", "chin", "jaw_l", "jaw_r")):
        cy = 0.5 * (out["eye_l"][1] + out["eye_r"][1])
        fw = max(1e-4, abs(out["temple_r"][0] - out["temple_l"][0]))
        fh = max(1e-4, abs(out["fore_m"][1] - out["chin"][1]))
        out["fore_top"] = (out["fore_m"][0], out["fore_m"][1] + 0.16 * fh)
        out["fore_l"] = (out["temple_l"][0] - 0.08 * fw, out["fore_m"][1] + 0.08 * fh)
        out["fore_r"] = (out["temple_r"][0] + 0.08 * fw, out["fore_m"][1] + 0.08 * fh)
        out["ear_l"] = (out["temple_l"][0] - 0.16 * fw, cy - 0.22 * fh)
        out["ear_r"] = (out["temple_r"][0] + 0.16 * fw, cy - 0.22 * fh)
        out["chin_l"] = (out["jaw_l"][0] - 0.06 * fw, out["chin"][1] - 0.08 * fh)
        out["chin_r"] = (out["jaw_r"][0] + 0.06 * fw, out["chin"][1] - 0.08 * fh)
        out["chin_bot"] = (out["chin"][0], out["chin"][1] - 0.14 * fh)
    return out


def _delaunay_triangles(pts_dict: dict[str, tuple[float, float]]) -> list[tuple[str, str, str]]:
    """Exact Bowyer-Watson 2D Delaunay triangulation over named 2D points (<1ms for ~60 pts)."""
    names = list(pts_dict.keys())
    if len(names) < 3:
        return []
    coords = [pts_dict[n] for n in names]
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(1e-4, max(max_x - min_x, max_y - min_y))
    mx, my = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    n = len(coords)
    all_pts = list(coords) + [
        (mx - 20.0 * span, my - 10.0 * span),
        (mx, my + 20.0 * span),
        (mx + 20.0 * span, my - 10.0 * span),
    ]

    def in_circumcircle(tri, p):
        ax, ay = all_pts[tri[0]]
        bx, by = all_pts[tri[1]]
        cx, cy = all_pts[tri[2]]
        px, py = p
        ax -= px; ay -= py
        bx -= px; by -= py
        cx -= px; cy -= py
        det = (
            (ax * ax + ay * ay) * (bx * cy - cx * by)
            - (bx * bx + by * by) * (ax * cy - cx * ay)
            + (cx * cx + cy * cy) * (ax * by - bx * ay)
        )
        orient = (all_pts[tri[1]][0] - all_pts[tri[0]][0]) * (all_pts[tri[2]][1] - all_pts[tri[0]][1]) - (
            all_pts[tri[1]][1] - all_pts[tri[0]][1]
        ) * (all_pts[tri[2]][0] - all_pts[tri[0]][0])
        return (det > 1e-18) if orient > 0 else (det < -1e-18)

    tris = [(n, n + 1, n + 2)]
    for pi in range(n):
        p = all_pts[pi]
        bad = [t for t in tris if in_circumcircle(t, p)]
        edge_counts: dict[tuple[int, int], int] = {}
        for t in bad:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                key = (a, b) if a < b else (b, a)
                edge_counts[key] = edge_counts.get(key, 0) + 1
        tris = [t for t in tris if t not in bad]
        for (a, b), cnt in edge_counts.items():
            if cnt == 1:
                tris.append((a, b, pi))
    return [(names[a], names[b], names[c]) for (a, b, c) in tris if a < n and b < n and c < n]


def _gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [img]
    cur = img
    for _ in range(levels - 1):
        blur = _box_blur(cur, 2) if cur.ndim == 2 else np.stack([_box_blur(cur[:, :, c], 2) for c in range(cur.shape[2])], axis=-1)
        down = blur[::2, ::2]
        if min(down.shape[:2]) < 8:
            break
        pyr.append(down)
        cur = down
    return pyr


def _upsample_like(img: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    th, tw = target_shape
    if cv2 is not None:
        return cv2.resize(np.ascontiguousarray(img, dtype=np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
    h_in, w_in = img.shape[:2]
    yy = np.clip(np.arange(th, dtype=np.float32) * ((h_in - 1) / float(max(1, th - 1))), 0.0, h_in - 1.0001)
    y0 = yy.astype(np.int32)
    y1 = np.minimum(y0 + 1, h_in - 1)
    wy = (yy - y0)[:, None] if img.ndim == 2 else (yy - y0)[:, None, None]
    tmp = img[y0] * (1.0 - wy) + img[y1] * wy
    xx = np.clip(np.arange(tw, dtype=np.float32) * ((w_in - 1) / float(max(1, tw - 1))), 0.0, w_in - 1.0001)
    x0 = xx.astype(np.int32)
    x1 = np.minimum(x0 + 1, w_in - 1)
    wx = (xx - x0)[None, :] if img.ndim == 2 else (xx - x0)[None, :, None]
    return (tmp[:, x0] * (1.0 - wx) + tmp[:, x1] * wx).astype(np.float32)


def _laplacian_blend(base: np.ndarray, overlay: np.ndarray, mask: np.ndarray, levels: int = 4) -> np.ndarray:
    """Multi-band Laplacian pyramid blend inside a compact ROI."""
    gp_base = _gaussian_pyramid(base, levels)
    gp_over = _gaussian_pyramid(overlay, levels)
    gp_mask = _gaussian_pyramid(mask, levels)
    n_lv = min(len(gp_base), len(gp_over), len(gp_mask))
    blended = gp_base[n_lv - 1] * (1.0 - gp_mask[n_lv - 1][:, :, None]) + gp_over[n_lv - 1] * gp_mask[n_lv - 1][:, :, None]
    for lv in range(n_lv - 2, -1, -1):
        up_b = _upsample_like(gp_base[lv + 1], gp_base[lv].shape[:2])
        up_o = _upsample_like(gp_over[lv + 1], gp_over[lv].shape[:2])
        lap_b = gp_base[lv] - up_b
        lap_o = gp_over[lv] - up_o
        m = gp_mask[lv][:, :, None]
        lap_mix = lap_b * (1.0 - m) + lap_o * m
        blended = _upsample_like(blended, gp_base[lv].shape[:2]) + lap_mix
    return np.clip(blended, 0.0, 1.0)


def _suppress_photo_eyebrows(
    face: np.ndarray,
    photo_pts: dict[str, tuple[float, float]],
    strength: float = 0.15,
) -> None:
    """Attenuate photo eyebrows softly (0.15 when unoccluded so real brows project; 0.90 if occluded)."""
    strength = _clamp(strength, 0.0, 1.0)
    if strength <= 0.01:
        return
    if not all(k in photo_pts for k in ("brow_l_out", "brow_l_in", "brow_r_in", "brow_r_out", "eye_l", "eye_r")):
        return
    fh, fw = face.shape[:2]
    eye_dist = max(12.0, abs(photo_pts["eye_r"][0] - photo_pts["eye_l"][0]) * fw)
    r_v = max(5.0, 0.17 * eye_dist)
    for k0, km, k1 in (("brow_l_out", "brow_l_mid", "brow_l_in"), ("brow_r_in", "brow_r_mid", "brow_r_out")):
        pts_uv = [photo_pts.get(k0), photo_pts.get(km), photo_pts.get(k1)]
        if any(p is None for p in pts_uv):
            continue
        xs = [p[0] * (fw - 1) for p in pts_uv]
        ys = [p[1] * (fh - 1) for p in pts_uv]
        x0 = max(0, int(min(xs) - 0.14 * eye_dist))
        x1 = min(fw, int(max(xs) + 0.14 * eye_dist))
        y0 = max(0, int(min(ys) - 1.9 * r_v))
        y1 = min(fh, int(max(ys) + 1.9 * r_v))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        ref_y0 = max(0, y1 + 2)
        ref_y1 = min(fh, y1 + max(8, int(0.18 * eye_dist)))
        if ref_y1 <= ref_y0:
            continue
        ref_skin = np.median(face[ref_y0:ref_y1, x0:x1], axis=(0, 1))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.full((y1 - y0, x1 - x0), 1e9, dtype=np.float32)
        for i in range(2):
            ax, ay = xs[i], ys[i]
            bx, by = xs[i + 1], ys[i + 1]
            dx, dy = bx - ax, by - ay
            len2 = max(1.0, dx * dx + dy * dy)
            t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / len2, 0.0, 1.0)
            cx, cy = ax + t * dx, ay + t * dy
            dist = np.minimum(dist, np.hypot(xx - cx, (yy - cy) * 1.40))
        w = np.clip(1.0 - dist / (1.40 * r_v), 0.0, 1.0) ** 1.35
        patch = face[y0:y1, x0:x1]
        luma_p = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        luma_r = float(0.299 * ref_skin[0] + 0.587 * ref_skin[1] + 0.114 * ref_skin[2])
        dark_mask = np.clip((luma_r - luma_p) / 0.14, 0.0, 1.0)
        blend = (strength * w * dark_mask)[:, :, None]
        face[y0:y1, x0:x1] = patch * (1.0 - blend) + ref_skin[None, None, :] * blend


def _neutralize_mouth_teeth(
    face: np.ndarray,
    photo_pts: dict[str, tuple[float, float]],
    parse_mask_crop: np.ndarray | None,
) -> np.ndarray | None:
    """Exclude _CLS_MOUTH open-mouth teeth/oral pixels so closed hm08 lips never get white teeth bleed."""
    if not all(k in photo_pts for k in ("lip_l", "lip_r", "lip_top", "lip_bot")):
        return None
    fh, fw = face.shape[:2]
    lx0 = max(0, int(min(photo_pts["lip_l"][0], photo_pts["lip_r"][0]) * fw))
    lx1 = min(fw, int(max(photo_pts["lip_l"][0], photo_pts["lip_r"][0]) * fw) + 1)
    ly0 = max(0, int(min(photo_pts["lip_top"][1], photo_pts["lip_bot"][1]) * fh))
    ly1 = min(fh, int(max(photo_pts["lip_top"][1], photo_pts["lip_bot"][1]) * fh) + 1)
    if lx1 - lx0 < 8 or ly1 - ly0 < 6:
        return None

    patch = face[ly0:ly1, lx0:lx1]
    luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    chroma = patch.max(axis=2) - patch.min(axis=2)
    yy, xx = np.mgrid[ly0:ly1, lx0:lx1].astype(np.float32)
    cx = 0.5 * (lx0 + lx1)
    cy = ly0 + 0.62 * (ly1 - ly0)
    rx = max(4.0, 0.48 * (lx1 - lx0))
    ry = max(3.0, 0.58 * (ly1 - ly0))
    slit = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0

    if parse_mask_crop is not None:
        pm_patch = parse_mask_crop[ly0:ly1, lx0:lx1]
        valid_lip = slit & (pm_patch >= 0.55)
        if not np.any(valid_lip):
            valid_lip = pm_patch >= 0.55
        med_lip = np.median(patch[valid_lip], axis=0) if np.any(valid_lip) else np.median(patch, axis=(0, 1))
        med_l = float(0.299 * med_lip[0] + 0.587 * med_lip[1] + 0.114 * med_lip[2])
        teeth_or_oral = slit & (
            (pm_patch < 0.48) | (luma > med_l + 0.10) | (luma < med_l - 0.18)
        )
    else:
        border_lip = (~slit) & (luma > 0.15)
        med_lip = np.median(patch[border_lip], axis=0) if np.any(border_lip) else np.median(patch, axis=(0, 1))
        med_l = float(0.299 * med_lip[0] + 0.587 * med_lip[1] + 0.114 * med_lip[2])
        teeth_or_oral = slit & ((luma > med_l + 0.10) | (luma < med_l - 0.18))

    if np.any(teeth_or_oral):
        # Smoothly replace teeth/oral pixels with clean vermilion lip tone (slightly shaded at center seam)
        seam_shade = 1.0 - 0.12 * np.clip(1.0 - np.abs(yy - cy) / max(1.5, ry * 0.6), 0.0, 1.0)
        fill = np.clip(med_lip[None, None, :] * seam_shade[:, :, None], 0.0, 1.0)
        soft_m = _gaussian_blur_f32(teeth_or_oral.astype(np.float32), 1.6)[:, :, None]
        face[ly0:ly1, lx0:lx1] = patch * (1.0 - soft_m) + fill * soft_m

    full_teeth_mask = np.zeros((fh, fw), dtype=bool)
    full_teeth_mask[ly0:ly1, lx0:lx1] = teeth_or_oral
    return full_teeth_mask


def extract_photo_micro_normals_and_detail(
    face_rgb: np.ndarray,
    parse_mask: np.ndarray | None = None,
    photo_pts: dict[str, tuple[float, float]] | None = None,
    mouth_exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CPU frequency separation on delit face crop for Scharr micro-normals + dermal detail reinjection."""
    fh, fw = face_rgb.shape[:2]
    luma = (0.299 * face_rgb[:, :, 0] + 0.587 * face_rgb[:, :, 1] + 0.114 * face_rgb[:, :, 2]).astype(np.float32)

    valid = np.ones((fh, fw), dtype=np.float32)
    if parse_mask is not None:
        valid *= np.clip((parse_mask - 0.35) / 0.45, 0.0, 1.0)
    if mouth_exclude_mask is not None:
        valid *= (~mouth_exclude_mask).astype(np.float32)

    # Exclude harsh shadow valleys and specular highlights
    p10 = float(np.percentile(luma[valid > 0.2], 8)) if np.any(valid > 0.2) else 0.12
    valid *= np.clip((luma - max(0.06, p10 * 0.75)) / 0.10, 0.0, 1.0)
    valid *= np.clip((0.96 - luma) / 0.08, 0.0, 1.0)

    # Exclude eyeball/sclera discs so catchlights don't emboss onto eyelids
    if photo_pts and "eye_l" in photo_pts and "eye_r" in photo_pts:
        ed = max(12.0, abs(photo_pts["eye_r"][0] - photo_pts["eye_l"][0]) * fw)
        yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
        for ek in ("eye_l", "eye_r"):
            ex, ey = photo_pts[ek][0] * (fw - 1), photo_pts[ek][1] * (fh - 1)
            d = np.hypot((xx - ex) / (0.24 * ed), (yy - ey) / (0.16 * ed))
            valid *= np.clip((d - 0.80) / 0.35, 0.0, 1.0)

    # OpenCV multi-scale frequency separation
    low = _gaussian_blur_f32(luma, max(4.0, fw * 0.014))
    mid = _gaussian_blur_f32(luma, max(1.5, fw * 0.004)) - low
    high = luma - _gaussian_blur_f32(luma, max(1.0, fw * 0.0022))
    relief = np.clip((0.55 * mid + 0.85 * high) * valid, -0.04, 0.04).astype(np.float32)

    # High-frequency RGB dermal detail for post-Laplacian reinjection
    rgb_low = _gaussian_blur_f32(face_rgb, max(1.4, fw * 0.0025))
    high_rgb = np.clip(face_rgb - rgb_low, -0.04, 0.04) * valid[:, :, None]
    return relief, high_rgb.astype(np.float32)


def _sample_delit_cheek_lab(
    face_rgb: np.ndarray,
    parse_mask: np.ndarray | None,
    photo_pts: dict[str, tuple[float, float]] | None,
) -> np.ndarray:
    """Measure clean delit cheek CIE LAB (L*, a*, b*) avoiding shadows, eyes, lips, hair, and glasses."""
    fh, fw = face_rgb.shape[:2]
    mask = np.zeros((fh, fw), dtype=bool)
    if photo_pts and ("cheek_l" in photo_pts or "cheek_r" in photo_pts):
        yy, xx = np.mgrid[0:fh, 0:fw]
        rad = max(12.0, fw * 0.09)
        for ck in ("cheek_l", "cheek_r"):
            if ck in photo_pts:
                cx = photo_pts[ck][0] * (fw - 1)
                cy = photo_pts[ck][1] * (fh - 1)
                mask |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
    if not np.any(mask):
        mask[int(fh * 0.36) : int(fh * 0.62), int(fw * 0.28) : int(fw * 0.72)] = True
    if parse_mask is not None:
        refined = mask & (parse_mask > 0.70)
        if np.sum(refined) >= 64:
            mask = refined
    pix = face_rgb[mask]
    if pix.shape[0] < 32:
        pix = face_rgb[int(fh * 0.32) : int(fh * 0.68), int(fw * 0.28) : int(fw * 0.72)].reshape(-1, 3)
    luma = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
    p25, p85 = float(np.percentile(luma, 25)), float(np.percentile(luma, 85))
    clean = pix[(luma >= p25) & (luma <= p85)]
    if clean.shape[0] < 16:
        clean = pix
    lab_pix = rgb_to_cie_lab(clean)
    return np.median(lab_pix, axis=0).astype(np.float32)


def _apply_male_facial_hair(
    atlas_roi: np.ndarray,
    px_roi: np.ndarray,
    pz_roi: np.ndarray,
    valid_roi: np.ndarray,
    mesh_pts: dict[str, tuple[float, float]],
    facial_hair: dict | None,
    lips_mask_roi: np.ndarray | None,
    hair_rgb: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Render 6-state facial hair onto jaw/chin/mustache UV & return (follicle_height_roi, fh_ao_roi)."""
    h, w = atlas_roi.shape[:2]
    follicle_h = np.zeros((h, w), dtype=np.float32)
    fh_ao = np.ones((h, w), dtype=np.float32)
    if not isinstance(facial_hair, dict):
        return follicle_h, fh_ao
    fh_type = str(facial_hair.get("type") or "none").lower().strip()
    density = float(facial_hair.get("density") or 0.0)
    if fh_type == "none" or density < 0.22:
        return follicle_h, fh_ao
    if not all(k in mesh_pts for k in ("lip_mid", "chin", "jaw_l", "jaw_r", "subnasale")):
        return follicle_h, fh_ao

    lip_z = mesh_pts["lip_mid"][1]
    chin_z = mesh_pts["chin"][1]
    jaw_span = max(0.04, abs(mesh_pts["jaw_r"][0] - mesh_pts["jaw_l"][0]) * 0.5)
    sub_z = mesh_pts["subnasale"][1]
    face_cx = mesh_pts["chin"][0]
    dx_c = np.abs(px_roi - face_cx)
    must_sc = float(facial_hair.get("mustache_score") or 0.0)

    # Anatomic regions: mustache, goatee chin/soul-patch, full jaw/cheek beard
    must_band = (
        (must_sc >= 0.35)
        & (pz_roi >= lip_z + 0.004)
        & (pz_roi <= sub_z - 0.001)
        & (dx_c <= jaw_span * 0.50)
    )
    must_fade = np.clip(1.0 - (dx_c / (jaw_span * 0.50)) ** 2, 0.0, 1.0)

    if fh_type == "goatee":
        chin_w = jaw_span * 0.46
        jaw_fade = np.clip(1.0 - (dx_c / chin_w) ** 2, 0.0, 1.0)
        lower_beard = (pz_roi < lip_z + 0.003) & (pz_roi >= chin_z - 0.025) & (dx_c <= chin_w)
        area = np.where(lower_beard, jaw_fade, 0.0)
        area = np.maximum(area, np.where(must_band, must_fade, 0.0))
    else:
        jaw_y = np.clip((sub_z - pz_roi) / max(1e-4, sub_z - chin_z), 0.0, 1.35)
        cheek_lim = jaw_span * (1.12 if fh_type == "full_beard" else 1.05)
        cheek_fade = np.clip(1.0 - (dx_c / cheek_lim) ** 2, 0.0, 1.0)
        upper_cut = lip_z + (0.014 if fh_type in ("full_beard", "heavy_stubble") else 0.008)
        lower_beard = (pz_roi <= upper_cut) & (pz_roi >= chin_z - 0.028) & (dx_c <= cheek_lim)
        area = np.where(lower_beard, cheek_fade * np.clip(jaw_y * 2.2, 0.25, 1.0), 0.0)
        area = np.maximum(area, np.where(must_band, must_fade, 0.0))

    if lips_mask_roi is not None:
        area *= np.clip(1.0 - lips_mask_roi * 1.4, 0.0, 1.0)
    area *= valid_roi.astype(np.float32)
    if not np.any(area > 0.01):
        return follicle_h, fh_ao

    # Crisp directional 3D-oriented follicle hairs (growing downward + slightly outward along jaw)
    sx = np.sign(px_roi - face_cx) * 0.22
    u_hair = (px_roi - sx * (pz_roi - lip_z)) * 1150.0
    v_hair = pz_roi * 240.0
    phase = np.sin(u_hair * 3.1 + 1.4 * np.sin(v_hair * 1.7)) * np.cos(v_hair * 2.4 + 0.7 * np.sin(u_hair * 1.3))
    strand_noise = 0.5 + 0.5 * phase
    rng = np.random.default_rng(77)
    fine_jit = rng.uniform(0.82, 1.0, size=(h, w)).astype(np.float32)

    if fh_type == "light_stubble":
        follicles = np.clip((strand_noise - 0.44) / 0.36, 0.0, 1.0) * fine_jit
        alpha = np.clip(area * density * 0.48 * (0.28 + 0.72 * follicles), 0.0, 0.58)
        fh_col = np.array(hair_rgb, dtype=np.float32).reshape(1, 1, 3)
        atlas_roi[:] = atlas_roi * (1.0 - alpha[:, :, None]) + fh_col * alpha[:, :, None]
        follicle_h = alpha * follicles * 0.55
        fh_ao = 1.0 - 0.08 * alpha
    elif fh_type in ("heavy_stubble", "goatee"):
        follicles = np.clip((strand_noise - 0.28) / 0.40, 0.0, 1.0) * fine_jit
        strength = 0.78 if fh_type == "goatee" else 0.68
        alpha = np.clip(area * density * strength * (0.38 + 0.62 * follicles), 0.0, 0.82)
        fh_col = np.array(hair_rgb, dtype=np.float32).reshape(1, 1, 3)
        atlas_roi[:] = atlas_roi * (1.0 - alpha[:, :, None]) + fh_col * alpha[:, :, None]
        follicle_h = alpha * follicles * 0.85
        fh_ao = 1.0 - 0.16 * alpha
    else:
        # short_boxed_beard / full_beard: subtle skin-side shadow + perimeter stubble fade under 3D beard proxy
        shadow_alpha = np.clip(area * density * 0.46, 0.0, 0.48)
        follicles = np.clip((strand_noise - 0.25) / 0.45, 0.0, 1.0)
        shadow_col = np.array([c * 0.55 for c in hair_rgb], dtype=np.float32).reshape(1, 1, 3)
        atlas_roi[:] = atlas_roi * (1.0 - shadow_alpha[:, :, None] * (0.55 + 0.45 * follicles[:, :, None])) + (
            shadow_col * (shadow_alpha[:, :, None] * (0.55 + 0.45 * follicles[:, :, None]))
        )
        follicle_h = shadow_alpha * follicles * 0.35
        fh_ao = 1.0 - 0.22 * shadow_alpha

    return follicle_h.astype(np.float32), np.clip(fh_ao, 0.68, 1.0).astype(np.float32)


def _paint_scalp_hairline_transition(
    obj,
    arr_2k: np.ndarray,
    orm_1k: np.ndarray,
    hair_rgb: tuple[float, float, float],
    skin_rgb: tuple[float, float, float],
) -> None:
    """Paint a soft feathered scalp-shadow + baby-hair hairline transition along forehead/temples/nape."""
    scalp_vg = obj.vertex_groups.get("scalp")
    if scalp_vg is None:
        return
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return

    scalp_gid = scalp_vg.index
    in_scalp = np.zeros(n_verts, dtype=bool)
    for v in mesh.vertices:
        if any(g.group == scalp_gid for g in v.groups):
            in_scalp[v.index] = True
    if not np.any(in_scalp):
        return

    boundary_verts = set()
    for poly in mesh.polygons:
        vids = poly.vertices
        has_s = any(in_scalp[i] for i in vids)
        has_ns = any(not in_scalp[i] for i in vids)
        if has_s and has_ns:
            for i in vids:
                if in_scalp[i]:
                    boundary_verts.add(i)
    if not boundary_verts:
        return

    b_coords = np.array([mesh.vertices[i].co for i in boundary_verts], dtype=np.float32)
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(n_verts, 3)

    # Restrict distance eval to head vertices near scalp Z to stay < 5 ms
    min_sz = float(b_coords[:, 2].min()) - 0.04
    head_mask = coords[:, 2] >= min_sz
    head_idx = np.flatnonzero(head_mask)
    scalp_w = np.zeros(n_verts, dtype=np.float32)
    scalp_w[in_scalp] = 1.0

    if head_idx.size > 0:
        h_co = coords[head_idx]
        d2 = np.sum((h_co[:, None, :] - b_coords[None, :, :]) ** 2, axis=2)
        min_d = np.sqrt(np.min(d2, axis=1))
        # Outside scalp: smooth radial fade, at most 5 mm and opacity 0.22. No periodic stripes.
        out_w = np.clip(1.0 - min_d / 0.005, 0.0, 1.0) ** 2.0
        not_s = ~in_scalp[head_idx]
        scalp_w[head_idx[not_s]] = out_w[not_s] * 0.22
        curve = _front_hairline_alpha(coords)
        if curve is not None:
            hit = curve > 0.004
            scalp_w[hit] = np.maximum(scalp_w[hit], curve[hit])
            chin_i = _HM08_FACE_INDICES.get("chin")
            if chin_i is not None and chin_i < n_verts:
                neck = (coords[:, 2] < float(coords[chin_i, 2]) + 0.004) & (coords[:, 1] < float(coords[chin_i, 1]) + 0.02)
                scalp_w[neck] = 0.0

    valid_v = _non_helper_vertex_mask(obj)
    scalp_256, _ = _rasterize_vertex_scalar_uv(mesh, scalp_w, uv_size=256, default_val=0.0, valid_vert_mask=valid_v, uv_u_min=0.60)
    if not np.any(scalp_256 > 0.02):
        return
    scalp_1k = _upsample_like(scalp_256, (1024, 1024))

    # Operate strictly on head/scalp UV ROI (u in [0.58, 0.96], v in [0.10, 0.90])
    hh, hw = arr_2k.shape[:2]
    x0, x1 = int(0.58 * hw), int(0.96 * hw)
    y0, y1 = int(0.10 * hh), int(0.90 * hh)
    scalp_roi = _upsample_like(scalp_1k[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2], (y1 - y0, x1 - x0))
    outside = np.clip(scalp_roi, 0.0, 0.22)
    inside_core = np.clip((scalp_roi - 0.82) / 0.18, 0.0, 1.0) * 0.45
    baby_alpha = _gaussian_blur_f32(np.maximum(outside, inside_core), 2.2)
    baby_alpha = np.clip(baby_alpha, 0.0, 0.55)
    baby_alpha = np.where(scalp_roi >= 0.50, baby_alpha, np.minimum(baby_alpha, 0.22))

    root_col = np.array([0.72 * hair_rgb[c] + 0.28 * skin_rgb[c] for c in range(3)], dtype=np.float32).reshape(1, 1, 3)
    deep_col = np.array([0.82 * hair_rgb[c] + 0.18 * skin_rgb[c] for c in range(3)], dtype=np.float32).reshape(1, 1, 3)
    inside_core = np.clip((scalp_roi - 0.75) / 0.25, 0.0, 1.0)[:, :, None]
    target_col = root_col * (1.0 - inside_core) + deep_col * inside_core

    arr_2k[y0:y1, x0:x1] = arr_2k[y0:y1, x0:x1] * (1.0 - baby_alpha[:, :, None]) + target_col * baby_alpha[:, :, None]
    orm_1k[:, :, 0] *= np.clip(1.0 - 0.16 * scalp_1k, 0.78, 1.0)


def _paint_male_upper_lash_margin(
    arr_roi: np.ndarray,
    orm_1k: np.ndarray,
    px_map: np.ndarray,
    pz_map: np.ndarray,
    valid_map: np.ndarray,
    m_pts: dict[str, tuple[float, float]],
    hair_rgb: tuple[float, float, float],
    roi_x0: int,
    roi_y0: int,
) -> None:
    """Paint an ultra-subtle dark upper-lash-line margin on 2K upper-eyelid UV for male avatars."""
    eye_dist = max(0.04, abs(m_pts["eye_r"][0] - m_pts["eye_l"][0])) if ("eye_l" in m_pts and "eye_r" in m_pts) else 0.06
    lash_col = np.array([max(0.03, c * 0.32) for c in hair_rgb], dtype=np.float32).reshape(1, 1, 3)
    lash_mask_2k = np.zeros(px_map.shape, dtype=np.float32)

    for side in ("l", "r"):
        p_in = m_pts.get(f"eye_{side}_in")
        p_top = m_pts.get(f"eye_{side}_top")
        p_out = m_pts.get(f"eye_{side}_out")
        if p_in is None or p_top is None or p_out is None:
            continue
        pts = (p_in, p_top, p_out)
        # Upper lid arc distance in 3D (x, z)
        min_d = np.full(px_map.shape, 1e9, dtype=np.float32)
        for i in range(2):
            ax, az = pts[i]
            bx, bz = pts[i + 1]
            dx, dz = bx - ax, bz - az
            l2 = max(1e-8, dx * dx + dz * dz)
            t = np.clip(((px_map - ax) * dx + (pz_map - az) * dz) / l2, 0.0, 1.0)
            cx, cz = ax + t * dx, az + t * dz
            d = np.hypot(px_map - cx, (pz_map - cz) * 1.4)
            min_d = np.minimum(min_d, d)
        # Restrict strictly to upper lid band just at/above the eye opening
        band = valid_map.astype(np.float32) * np.clip(1.0 - min_d / (0.048 * eye_dist), 0.0, 1.0) ** 1.6
        lash_mask_2k = np.maximum(lash_mask_2k, band)

    if np.any(lash_mask_2k > 0.02):
        alpha = np.clip(lash_mask_2k * 0.44, 0.0, 0.48)
        arr_roi[:] = arr_roi * (1.0 - alpha[:, :, None]) + lash_col * alpha[:, :, None]
        ry0_1k, rx0_1k = roi_y0 // 2, roi_x0 // 2
        lm_1k = lash_mask_2k[::2, ::2]
        ry1_1k = ry0_1k + lm_1k.shape[0]
        rx1_1k = rx0_1k + lm_1k.shape[1]
        orm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k, 0] *= np.clip(1.0 - 0.18 * lm_1k, 0.78, 1.0)


def _synthesize_brow_micro_normals_and_ao(
    norm_1k: np.ndarray,
    orm_1k: np.ndarray,
    fu_map: np.ndarray,
    fv_map: np.ndarray,
    in_crop: np.ndarray,
    photo_pts: dict[str, tuple[float, float]],
    roi_x0: int,
    roi_y0: int,
) -> None:
    """Synthesize directional brow-hair micro-normal + soft brow-ridge AO onto 1024px Normal/ORM."""
    if not all(k in photo_pts for k in ("brow_l_out", "brow_l_mid", "brow_l_in", "brow_r_in", "brow_r_mid", "brow_r_out", "eye_l", "eye_r")):
        return
    fu_1k = fu_map[::2, ::2]
    fv_1k = fv_map[::2, ::2]
    in_1k = in_crop[::2, ::2]
    rh1, rw1 = fu_1k.shape
    ry0_1k, rx0_1k = roi_y0 // 2, roi_x0 // 2
    ry1_1k, rx1_1k = ry0_1k + rh1, rx0_1k + rw1

    eye_dist = max(0.05, abs(photo_pts["eye_r"][0] - photo_pts["eye_l"][0]))
    r_v = 0.14 * eye_dist
    brow_h = np.zeros((rh1, rw1), dtype=np.float32)
    brow_ao = np.zeros((rh1, rw1), dtype=np.float32)

    for side_sign, keys in ((-1.0, ("brow_l_out", "brow_l_mid", "brow_l_in")), (1.0, ("brow_r_in", "brow_r_mid", "brow_r_out"))):
        pts = [photo_pts.get(k) for k in keys]
        if any(p is None for p in pts):
            continue
        dist = np.full((rh1, rw1), 1e9, dtype=np.float32)
        for i in range(2):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = max(1e-7, dx * dx + dy * dy)
            t = np.clip(((fu_1k - ax) * dx + (fv_1k - ay) * dy) / l2, 0.0, 1.0)
            cx, cy = ax + t * dx, ay + t * dy
            dist = np.minimum(dist, np.hypot(fu_1k - cx, (fv_1k - cy) * 1.45))
        w = np.clip(1.0 - dist / (1.35 * r_v), 0.0, 1.0) ** 1.4 * in_1k.astype(np.float32)
        # Directional hair strands angled ~22 deg outward & upward along brow tangent
        strand = np.sin((fu_1k * 420.0 - side_sign * fv_1k * 170.0) + 1.2 * np.sin(fv_1k * 260.0))
        brow_h += w * (0.5 + 0.5 * strand) * 0.08
        brow_ao = np.maximum(brow_ao, w)

    if np.any(brow_ao > 0.02):
        gx, gy = _scharr_grad(brow_h)
        bx = -gx * 1.8
        by = -gy * 1.8
        n_roi = norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] * 2.0 - 1.0
        mix_w = np.clip(brow_ao * 0.65, 0.0, 0.75)[:, :, None]
        n_roi[:, :, 0] += bx * mix_w[:, :, 0]
        n_roi[:, :, 1] += by * mix_w[:, :, 0]
        inv_l = 1.0 / np.sqrt(np.sum(n_roi * n_roi, axis=2, keepdims=True) + 1e-8)
        norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] = np.clip(0.5 + 0.5 * (n_roi * inv_l), 0.0, 1.0)
        orm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k, 0] *= np.clip(1.0 - 0.14 * brow_ao, 0.80, 1.0)
        # Subtle sheen on brow hairs
        orm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k, 1] = (
            orm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k, 1] * (1.0 - 0.45 * brow_ao) + 0.47 * (0.45 * brow_ao)
        )


def _projected_brow_contrast(arr_roi, px_map, pz_map, valid, m_pts) -> float:
    """Luma gap between projected brow arch and the forehead skin just above it."""
    keys = [k for k in ("brow_l_mid", "brow_r_mid", "brow_l_in", "brow_r_in", "brow_l_out", "brow_r_out") if k in m_pts]
    if len(keys) < 2:
        return 0.0
    brow_lumas = []
    fore_lumas = []
    for k in keys:
        bx, bz = m_pts[k]
        brow_m = valid & (np.hypot(px_map - bx, (pz_map - bz) * 1.35) < 0.007)
        fore_m = valid & (np.hypot(px_map - bx, pz_map - (bz + 0.016)) < 0.009) & (pz_map > bz + 0.007)
        if int(brow_m.sum()) >= 8:
            patch = arr_roi[brow_m]
            brow_lumas.append(float(np.median(0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2])))
        if int(fore_m.sum()) >= 8:
            patch = arr_roi[fore_m]
            fore_lumas.append(float(np.median(0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2])))
    if not brow_lumas or not fore_lumas:
        return 0.0
    return float(np.mean(fore_lumas) - np.mean(brow_lumas))


def paint_face_2k(
    obj,
    mat,
    assets_dir: Path,
    gender: str,
    skin_rgb: tuple[float, float, float],
    face_path: str | None = None,
    face_parse_mask_path: str | None = None,
    hair_mask_path: str | None = None,
    face_landmarks: dict | None = None,
    mesh_landmarks: dict[str, tuple[float, float]] | None = None,
    age=None,
    facial_hair: dict | None = None,
    hair_rgb: tuple[float, float, float] = (0.16, 0.12, 0.09),
    brow_metrics: dict | None = None,
    fitzpatrick_type: int | None = None,
    cavity_ao: np.ndarray | None = None,
) -> dict[str, float | int | bool]:
    """Bake 2048x2048 skin diffuse + 1024x1024 photo-micro-normal & cavity-AO ORM and wire glTF PBR."""
    mesh = obj.data
    if not mesh.uv_layers or mesh.uv_layers.active is None:
        return {}

    aux = ensure_skin_aux_maps(assets_dir)
    hw = hh = 2048
    arr = np.empty((hh, hw, 3), dtype=np.float32)

    # 1. Pure-CPU BMesh cavity AO (< 0.4s)
    t_ao0 = time.perf_counter()
    if cavity_ao is not None and cavity_ao.shape == (1024, 1024):
        cavity_ao_1k = np.clip(cavity_ao.astype(np.float32), 0.42, 1.0)
    else:
        cavity_ao_1k = bake_cpu_cavity_ao(obj, uv_size=1024)
    cavity_ao_sec = time.perf_counter() - t_ao0

    # Load pre-baked static 1024x1024 Normal & ORM maps
    norm_1k = _load_image_array(aux["normal"], 1024, 1024)
    if norm_1k is None:
        norm_1k = np.full((1024, 1024, 3), [0.5, 0.5, 1.0], dtype=np.float32)
    else:
        norm_1k = norm_1k[:, :, :3].copy()

    orm_1k = _load_image_array(aux["orm"], 1024, 1024)
    if orm_1k is None:
        orm_1k = np.full((1024, 1024, 3), [1.0, 0.54, 0.0], dtype=np.float32)
    else:
        orm_1k = orm_1k[:, :, :3].copy()
    orm_1k[:, :, 2] = 0.0

    tex_dir = _find_mpfb_textures_dir()
    lips_1k = np.zeros((1024, 1024), dtype=np.float32)
    if tex_dir is not None:
        lm_arr = _load_image_array(tex_dir / "mpfb_lips.jpg", 1024, 1024)
        if lm_arr is not None:
            lips_1k = lm_arr[:, :, 0]

    face_mask_2k = None
    fm_1k = _load_image_array(aux["face_mask"], 1024, 1024)
    if fm_1k is not None:
        face_mask_2k = _upsample_like(fm_1k[:, :, 0], (hh, hw))

    # Load face crop early so delit cheek CIE LAB drives seamless face-to-neck/ear/arm/hand calibration
    path = Path(face_path) if face_path else None
    has_basic = (
        isinstance(face_landmarks, dict)
        and all(
            isinstance(face_landmarks.get(k), (list, tuple)) and len(face_landmarks[k]) >= 2
            for k in ("left_eye", "right_eye", "chin")
        )
    )
    face_crop = None
    projection_coverage = 0.0
    fw = fh = 0
    parse_mask_crop = None
    hair_mask_crop = None
    photo_pts: dict[str, tuple[float, float]] = {}
    if path is not None and path.is_file() and has_basic:
        src = bpy.data.images.load(str(path))
        fw, fh = int(src.size[0]), int(src.size[1])
        if fw >= 16 and fh >= 16:
            ch = int(src.channels)
            fbuf = np.empty(fh * fw * ch, dtype=np.float32)
            src.pixels.foreach_get(fbuf)
            face_crop = fbuf.reshape(fh, fw, ch)[:, :, :3].copy()
            bpy.data.images.remove(src)
            if face_parse_mask_path:
                pm_path = Path(face_parse_mask_path)
                if pm_path.is_file():
                    pm_arr = _load_image_array(pm_path, fw, fh)
                    if pm_arr is not None:
                        parse_mask_crop = np.clip(pm_arr[:, :, 0], 0.0, 1.0)
            if hair_mask_path:
                hm_arr = _load_image_array(Path(hair_mask_path), fw, fh)
                if hm_arr is not None:
                    hair_mask_crop = np.clip(hm_arr[:, :, 0], 0.0, 1.0)
            rich_raw = face_landmarks.get("pts") if isinstance(face_landmarks, dict) else None
            if isinstance(rich_raw, dict):
                for k, v in rich_raw.items():
                    if isinstance(v, (list, tuple)) and len(v) >= 2:
                        photo_pts[k] = (float(v[0]), float(v[1]))
        else:
            bpy.data.images.remove(src)

    # Determine authoritative CIE LAB target & melanin profile
    input_cheek_lab = None
    if face_crop is not None:
        input_cheek_lab = _sample_delit_cheek_lab(face_crop, parse_mask_crop, photo_pts)
        # Anchor target skin tone closely to delit cheek while rejecting greenish/gray outdoor background bleed
        arg_lab = rgb_to_cie_lab(np.array(skin_rgb, dtype=np.float32).reshape(1, 3))[0]
        cheek_is_warm_skin = float(input_cheek_lab[1]) >= 1.5 and float(input_cheek_lab[2]) >= 3.0
        if cheek_is_warm_skin and cie_lab_delta_e(input_cheek_lab, arg_lab) <= 18.0:
            target_lab = (0.78 * input_cheek_lab + 0.22 * arg_lab).astype(np.float32)
        elif cheek_is_warm_skin and cie_lab_delta_e(input_cheek_lab, arg_lab) <= 28.0:
            target_lab = (0.50 * input_cheek_lab + 0.50 * arg_lab).astype(np.float32)
        else:
            target_lab = arg_lab.astype(np.float32)
            input_cheek_lab = None
        target_skin_rgb = tuple(float(x) for x in cie_lab_to_rgb(target_lab.reshape(1, 3))[0])
    else:
        target_skin_rgb = tuple(float(c) for c in skin_rgb)
        target_lab = rgb_to_cie_lab(np.array(target_skin_rgb, dtype=np.float32).reshape(1, 3))[0]

    mel_prof = compute_melanin_profile(target_skin_rgb, fitzpatrick_type=fitzpatrick_type)

    # 2. Load & CIE LAB calibrate 2048x2048 MPFB base skin atlas (face-to-neck/ear/arm/hand Delta E < 10)
    skin_tex_path = pick_skin_texture(assets_dir, gender, target_skin_rgb, age=age)
    skin_loaded = False
    if skin_tex_path is not None and skin_tex_path.is_file():
        base_rgb = _load_image_array(skin_tex_path, hw, hh)
        if base_rgb is not None:
            base_rgb = base_rgb[:, :, :3]
            if face_mask_2k is not None and np.any(face_mask_2k > 0.55):
                clean_mask = (face_mask_2k > 0.55) & (base_rgb.mean(axis=2) > 0.16)
                sample_rgb = base_rgb[clean_mask]
            else:
                sample_rgb = base_rgb[base_rgb.mean(axis=2) > 0.16]
            if sample_rgb.shape[0] < 64:
                sample_rgb = base_rgb.reshape(-1, 3)

            # Fast CIE LAB calibration via 512px LAB ratio transfer (preserves full 2K pore sharpness)
            src_lab_mean = rgb_to_cie_lab(sample_rgb[::8]).mean(axis=0)
            base_512 = base_rgb[::4, ::4]
            base_lab = rgb_to_cie_lab(base_512)
            dl = float(target_lab[0] - src_lab_mean[0])
            da = float(target_lab[1] - src_lab_mean[1])
            db = float(target_lab[2] - src_lab_mean[2])
            base_lab[:, :, 0] = np.clip(base_lab[:, :, 0] + dl, 4.0, 96.0)
            base_lab[:, :, 1] = np.clip(base_lab[:, :, 1] + 0.85 * da, -40.0, 60.0)
            base_lab[:, :, 2] = np.clip(base_lab[:, :, 2] + 0.85 * db, -40.0, 65.0)
            tinted_512 = cie_lab_to_rgb(base_lab)
            ratio_512 = np.clip(tinted_512 / np.maximum(base_512, 0.025), 0.35, 2.50)
            ratio_2k = _upsample_like(ratio_512, (hh, hw))
            base_tinted = np.clip(base_rgb * ratio_2k, 0.0, 1.0)

            # Blend subtle melanin-calibrated hemoglobin subsurface tint
            sss_1k = _load_image_array(aux["sss"], 1024, 1024)
            if sss_1k is not None:
                sss_2k = _upsample_like(sss_1k[:, :, :3], (hh, hw))
                sss_w = float(mel_prof["sss_strength"])
                warm_mult = 1.0 + sss_w * (sss_2k - 0.5)
                base_tinted = np.clip(base_tinted * warm_mult, 0.0, 1.0)
            arr[:] = base_tinted
            skin_loaded = True
    if not skin_loaded:
        arr[:, :, 0] = target_skin_rgb[0]
        arr[:, :, 1] = target_skin_rgb[1]
        arr[:, :, 2] = target_skin_rgb[2]

    # Inject melanin-scaled warm subsurface cavity scatter into MPFBSkinColor & multiply cavity_ao into ORM.R
    cavity_ao_2k = _upsample_like(cavity_ao_1k, (hh, hw))
    if face_mask_2k is not None:
        fm_face = np.clip(face_mask_2k, 0.0, 1.0)
        cavity_ao_2k = cavity_ao_2k * (1.0 - fm_face) + np.maximum(cavity_ao_2k, 0.88) * fm_face
    cav_depth = np.clip(1.0 - cavity_ao_2k, 0.0, 0.55)
    sss_t = mel_prof["sss_tint"]
    cav_mult = np.stack(
        [
            1.0 - cav_depth * (0.34 - 0.16 * (sss_t[0] - 1.0)),
            1.0 - cav_depth * (0.42 + 0.12 * (1.0 - sss_t[1])),
            1.0 - cav_depth * (0.46 + 0.14 * (1.0 - sss_t[2])),
        ],
        axis=-1,
    )
    arr[:] = np.clip(arr * cav_mult, 0.0, 1.0)
    orm_1k[:, :, 0] = np.clip(orm_1k[:, :, 0] * cavity_ao_1k, 0.42, 1.0)

    # Calibrate Fresnel roughness contrast [0.42-0.56] & matte-satin lip roughness (0.45 F / 0.48 M)
    tzone_w = np.clip((0.50 - orm_1k[:, :, 1]) / 0.12, 0.0, 1.0)
    lip_rough = 0.48 if gender == "male" else 0.45
    if face_mask_2k is not None:
        fm_s = fm_1k[:, :, 0]
    else:
        fm_s = np.zeros((1024, 1024), dtype=np.float32)
    target_rough = np.full((1024, 1024), float(mel_prof["body_rough"]), dtype=np.float32)
    target_rough = target_rough * (1.0 - fm_s) + float(mel_prof["cheek_rough"]) * fm_s
    target_rough = target_rough * (1.0 - tzone_w) + float(mel_prof["tzone_rough"]) * tzone_w
    target_rough = target_rough * (1.0 - lips_1k) + lip_rough * lips_1k
    # Preserve subtle pore roughness micro-variation from cached ORM
    rough_var = np.clip(orm_1k[:, :, 1] - _box_blur(orm_1k[:, :, 1], 4), -0.025, 0.025)
    orm_1k[:, :, 1] = np.clip(target_rough + rough_var, 0.42, 0.56)
    # Re-enforce exact lip roughness target
    if np.any(lips_1k > 0.5):
        orm_1k[:, :, 1] = orm_1k[:, :, 1] * (1.0 - lips_1k) + lip_rough * lips_1k

    brows_occluded = bool((brow_metrics or {}).get("brows_occluded", False))
    brow_contrast = 0.0
    roi_x0, roi_x1 = 1460, 2044
    roi_y0, roi_y1 = 680, 1400
    rw, rh = roi_x1 - roi_x0, roi_y1 - roi_y0

    # 3. Project delit face crop + 52-pt piecewise-affine Delaunay + micro-normals + facial hair
    if face_crop is not None:
        face = face_crop
        # Neutralize open-mouth teeth/oral pixels BEFORE color match & blending (Step 16)
        mouth_excl = _neutralize_mouth_teeth(face, photo_pts, parse_mask_crop) if photo_pts else None

        # Match photo crop CIE LAB to calibrated MPFB face atlas ROI (keeping natural skin contrast)
        roi_base = arr[roi_y0:roi_y1, roi_x0:roi_x1]
        if face_mask_2k is not None:
            fm_roi = face_mask_2k[roi_y0:roi_y1, roi_x0:roi_x1]
            clean_roi = roi_base[(fm_roi > 0.35) & (fm_roi < 0.85) & (roi_base.mean(axis=2) > 0.16)]
        else:
            clean_roi = np.empty((0, 3), dtype=np.float32)

        dst_lab = rgb_to_cie_lab(clean_roi[::2]).mean(axis=0) if clean_roi.shape[0] >= 64 else target_lab
        src_lab = input_cheek_lab if input_cheek_lab is not None else _sample_delit_cheek_lab(face, parse_mask_crop, photo_pts)

        face_lab = rgb_to_cie_lab(face)
        face_lab[:, :, 0] = np.clip(face_lab[:, :, 0] + 0.72 * (dst_lab[0] - src_lab[0]), 2.0, 97.0)
        face_lab[:, :, 1] = np.clip(face_lab[:, :, 1] + 0.78 * (dst_lab[1] - src_lab[1]), -45.0, 65.0)
        face_lab[:, :, 2] = np.clip(face_lab[:, :, 2] + 0.78 * (dst_lab[2] - src_lab[2]), -45.0, 70.0)
        face = cie_lab_to_rgb(face_lab)

        # Visible brows stay at full strength. Only occluded brows are washed out for the card fallback.
        if photo_pts:
            _suppress_photo_eyebrows(face, photo_pts, strength=0.90 if brows_occluded else 0.0)
            # Gently balance asymmetric lamp shadow across nasal bridge/walls while keeping pores crisp
            if "nose_bridge" in photo_pts and "nose_tip" in photo_pts:
                cx_n = int(round(0.5 * (photo_pts["nose_bridge"][0] + photo_pts["nose_tip"][0]) * fw))
                ry0 = max(2, int(round((photo_pts["nose_tip"][1] - 0.05) * fh)))
                ry1 = min(fh - 2, int(round((photo_pts["nose_bridge"][1] + 0.03) * fh)))
                hw_n = max(6, int(round(fw * 0.075)))
                if ry1 > ry0 + 4 and cx_n - hw_n >= 2 and cx_n + hw_n < fw - 2:
                    sl = face[ry0:ry1, cx_n - hw_n : cx_n + hw_n]
                    l_ch = 0.299 * sl[:, :, 0] + 0.587 * sl[:, :, 1] + 0.114 * sl[:, :, 2]
                    sym_l = 0.5 * (l_ch + l_ch[:, ::-1])
                    l_slow = _box_blur(l_ch, 10)
                    sym_slow = _box_blur(sym_l, 10)
                    ratio_n = np.clip(sym_slow / np.maximum(l_slow, 0.08), 0.85, 1.18)
                    wy_f = np.sin(np.linspace(0.0, math.pi, ry1 - ry0, dtype=np.float32)) ** 2
                    wx_f = np.sin(np.linspace(0.0, math.pi, 2 * hw_n, dtype=np.float32)) ** 2
                    w_feather = wy_f[:, None] * wx_f[None, :]
                    corr_n = 1.0 + 0.65 * w_feather * (ratio_n - 1.0)
                    face[ry0:ry1, cx_n - hw_n : cx_n + hw_n] = np.clip(sl * corr_n[:, :, None], 0.0, 1.0)

        # Step 23: Extract frequency-separated relief + high-freq RGB detail from delit crop
        relief_crop, high_rgb_crop = extract_photo_micro_normals_and_detail(
            face, parse_mask=parse_mask_crop, photo_pts=photo_pts, mouth_exclude_mask=mouth_excl
        )

        # Build head UV ROI buffers by rasterizing front-facing head triangles
        z1 = max(v.co.z for v in mesh.vertices)
        height = max(1e-4, z1)
        m_pts = dict(mesh_landmarks or {})
        if "eye_l" not in m_pts or "eye_r" not in m_pts or "chin" not in m_pts:
            eye_l_fb, eye_r_fb, chin_fb = _fallback_mesh_anchors(obj, height)
            m_pts.setdefault("eye_l", eye_l_fb)
            m_pts.setdefault("eye_r", eye_r_fb)
            m_pts.setdefault("chin", chin_fb)

        mesh_eye_l = m_pts["eye_l"]
        mesh_eye_r = m_pts["eye_r"]
        mesh_chin = m_pts["chin"]
        eye_z = 0.5 * (mesh_eye_l[1] + mesh_eye_r[1])
        face_cx = 0.5 * (mesh_eye_l[0] + mesh_eye_r[0])
        face_cz = 0.5 * (eye_z + mesh_chin[1])
        rx = max(0.055, 1.28 * abs(mesh_eye_r[0] - mesh_eye_l[0]))
        rz = max(0.065, 1.04 * abs(eye_z - mesh_chin[1]))
        eye_dist = max(0.04, abs(mesh_eye_r[0] - mesh_eye_l[0]))
        erx = 0.28 * eye_dist
        erz = 0.21 * eye_dist
        z_lo = max(0.70 * height, face_cz - 1.55 * rz)
        z_hi = min(0.995 * height, face_cz + 1.25 * rz)
        x_lim = 1.22 * rx

        px_map = np.zeros((rh, rw), dtype=np.float32)
        pz_map = np.zeros((rh, rw), dtype=np.float32)
        pny_map = np.zeros((rh, rw), dtype=np.float32)
        valid_map = np.zeros((rh, rw), dtype=bool)

        uv_data = mesh.uv_layers.active.data
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            if tri.normal.y > -0.10 or tri.center.z < z_lo or tri.center.z > z_hi or abs(tri.center.x - face_cx) > x_lim:
                continue
            verts = [mesh.vertices[i] for i in tri.vertices]
            uvs = [uv_data[li].uv for li in tri.loops]
            us = [uv.x * (hw - 1) for uv in uvs]
            vs = [uv.y * (hh - 1) for uv in uvs]
            min_x = max(roi_x0, int(math.floor(min(us))))
            max_x = min(roi_x1 - 1, int(math.ceil(max(us))))
            min_y = max(roi_y0, int(math.floor(min(vs))))
            max_y = min(roi_y1 - 1, int(math.ceil(max(vs))))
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
            ry = min_y - roi_y0 + py_idx
            rx_i = min_x - roi_x0 + px_idx
            px_map[ry, rx_i] = bw0 * verts[0].co.x + bw1 * verts[1].co.x + bw2 * verts[2].co.x
            pz_map[ry, rx_i] = bw0 * verts[0].co.z + bw1 * verts[1].co.z + bw2 * verts[2].co.z
            pny_map[ry, rx_i] = bw0 * verts[0].normal.y + bw1 * verts[1].normal.y + bw2 * verts[2].normal.y
            valid_map[ry, rx_i] = True

        if np.any(valid_map):
            aug_photo_pts = _augment_photo_landmarks(photo_pts) if photo_pts else {}
            m_aug = _add_boundary_anchors(m_pts)
            p_aug = _add_boundary_anchors(aug_photo_pts) if aug_photo_pts else {}
            shared_keys = [k for k in m_aug if k in p_aug]
            delaunay_tris = (
                _delaunay_triangles({k: m_aug[k] for k in shared_keys})
                if len(shared_keys) >= 12
                else []
            )
            can_piecewise = len(delaunay_tris) >= 10

            fu_map = np.full((rh, rw), -1.0, dtype=np.float32)
            fv_map = np.full((rh, rw), -1.0, dtype=np.float32)
            v_ys, v_xs = np.where(valid_map)
            vx = px_map[v_ys, v_xs]
            vz = pz_map[v_ys, v_xs]

            if can_piecewise:
                mapped = np.zeros(vx.shape[0], dtype=bool)
                for a_k, b_k, c_k in delaunay_tris:
                    mx0, mz0 = m_aug[a_k]
                    mx1, mz1 = m_aug[b_k]
                    mx2, mz2 = m_aug[c_k]
                    denom = (mz1 - mz2) * (mx0 - mx2) + (mx2 - mx1) * (mz0 - mz2)
                    if abs(denom) < 1e-10:
                        continue
                    b0 = ((mz1 - mz2) * (vx - mx2) + (mx2 - mx1) * (vz - mz2)) / denom
                    b1 = ((mz2 - mz0) * (vx - mx2) + (mx0 - mx2) * (vz - mz2)) / denom
                    b2 = 1.0 - b0 - b1
                    hit = (~mapped) & (b0 >= -0.02) & (b1 >= -0.02) & (b2 >= -0.02)
                    if not np.any(hit):
                        continue
                    pu0, pv0 = p_aug[a_k]
                    pu1, pv1 = p_aug[b_k]
                    pu2, pv2 = p_aug[c_k]
                    hy, hx = v_ys[hit], v_xs[hit]
                    fu_map[hy, hx] = b0[hit] * pu0 + b1[hit] * pu1 + b2[hit] * pu2
                    fv_map[hy, hx] = b0[hit] * pv0 + b1[hit] * pv1 + b2[hit] * pv2
                    mapped[hit] = True
            else:
                src_pts = np.array(
                    [[mesh_eye_l[0], mesh_eye_l[1], 1.0], [mesh_eye_r[0], mesh_eye_r[1], 1.0], [mesh_chin[0], mesh_chin[1], 1.0]],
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
                    fu_map[v_ys, v_xs] = vx * affine[0, 0] + vz * affine[1, 0] + affine[2, 0]
                    fv_map[v_ys, v_xs] = vx * affine[0, 1] + vz * affine[1, 1] + affine[2, 1]

            in_crop = valid_map & (fu_map >= 0.0) & (fu_map <= 1.0) & (fv_map >= 0.0) & (fv_map <= 1.0)
            if np.any(in_crop):
                base_roi = arr[roi_y0:roi_y1, roi_x0:roi_x1].copy()
                overlay_roi = base_roi.copy()
                high_roi = np.zeros_like(base_roi)
                relief_roi = np.zeros((rh, rw), dtype=np.float32)

                iy, ix = np.where(in_crop)
                fx_f = np.clip(fu_map[iy, ix] * (fw - 1), 0.0, fw - 1.001)
                fy_f = np.clip(fv_map[iy, ix] * (fh - 1), 0.0, fh - 1.001)
                x0_i = fx_f.astype(np.int32)
                y0_i = fy_f.astype(np.int32)
                x1_i = np.minimum(x0_i + 1, fw - 1)
                y1_i = np.minimum(y0_i + 1, fh - 1)
                wx = (fx_f - x0_i)[:, None]
                wy = (fy_f - y0_i)[:, None]
                w00 = (1.0 - wy) * (1.0 - wx)
                w10 = wy * (1.0 - wx)
                w01 = (1.0 - wy) * wx
                w11 = wy * wx

                overlay_roi[iy, ix] = (
                    face[y0_i, x0_i] * w00 + face[y1_i, x0_i] * w10 + face[y0_i, x1_i] * w01 + face[y1_i, x1_i] * w11
                )
                high_roi[iy, ix] = (
                    high_rgb_crop[y0_i, x0_i] * w00
                    + high_rgb_crop[y1_i, x0_i] * w10
                    + high_rgb_crop[y0_i, x1_i] * w01
                    + high_rgb_crop[y1_i, x1_i] * w11
                )
                relief_roi[iy, ix] = (
                    relief_crop[y0_i, x0_i] * w00[:, 0]
                    + relief_crop[y1_i, x0_i] * w10[:, 0]
                    + relief_crop[y0_i, x1_i] * w01[:, 0]
                    + relief_crop[y1_i, x1_i] * w11[:, 0]
                )

                oval = np.sqrt(((px_map - face_cx) / rx) ** 2 + ((pz_map - face_cz) / rz) ** 2)
                ed_l = np.sqrt(((px_map - mesh_eye_l[0]) / erx) ** 2 + ((pz_map - (mesh_eye_l[1] + 0.04 * eye_dist)) / erz) ** 2)
                ed_r = np.sqrt(((px_map - mesh_eye_r[0]) / erx) ** 2 + ((pz_map - (mesh_eye_r[1] + 0.04 * eye_dist)) / erz) ** 2)
                eye_mask = np.clip((np.minimum(ed_l, ed_r) - 0.85) / 0.35, 0.0, 1.0)
                brow_keep = np.zeros_like(eye_mask)
                for bk in ("brow_l_mid", "brow_r_mid", "brow_l_in", "brow_r_in", "brow_l_out", "brow_r_out"):
                    if bk not in m_pts:
                        continue
                    bx, bz = m_pts[bk]
                    bd = np.hypot((px_map - bx) / max(0.012, 0.22 * eye_dist), (pz_map - bz) / max(0.007, 0.12 * eye_dist))
                    brow_keep = np.maximum(brow_keep, np.clip(1.0 - bd, 0.0, 1.0))
                eye_mask = np.maximum(eye_mask, brow_keep)
                neck_fade = np.clip((pz_map - (face_cz - 1.35 * rz)) / max(1e-4, 0.42 * rz), 0.0, 1.0)
                alpha_roi = (
                    in_crop.astype(np.float32)
                    * np.clip((1.20 - oval) / 0.70, 0.0, 1.0)
                    * np.clip((-pny_map - 0.14) / 0.52, 0.0, 1.0)
                    * eye_mask
                    * (0.35 + 0.65 * neck_fade)
                )
                if face_mask_2k is not None:
                    alpha_roi *= np.clip(face_mask_2k[roi_y0:roi_y1, roi_x0:roi_x1] * 1.15, 0.0, 1.0)
                if parse_mask_crop is not None:
                    pm_sampled = (
                        parse_mask_crop[y0_i, x0_i] * w00[:, 0]
                        + parse_mask_crop[y1_i, x0_i] * w10[:, 0]
                        + parse_mask_crop[y0_i, x1_i] * w01[:, 0]
                        + parse_mask_crop[y1_i, x1_i] * w11[:, 0]
                    )
                    parse_roi = np.ones((rh, rw), dtype=np.float32)
                    parse_roi[iy, ix] = np.clip(pm_sampled, 0.0, 1.0)
                    alpha_roi *= parse_roi

                proj_mask = alpha_roi
                if hair_mask_crop is not None:
                    hair_d = _dilate_mask((hair_mask_crop > 0.15).astype(np.float32), 4)
                    hs = (
                        hair_d[y0_i, x0_i] * w00[:, 0]
                        + hair_d[y1_i, x0_i] * w10[:, 0]
                        + hair_d[y0_i, x1_i] * w01[:, 0]
                        + hair_d[y1_i, x1_i] * w11[:, 0]
                    )
                    hair_roi = np.zeros((rh, rw), dtype=np.float32)
                    hair_roi[iy, ix] = np.clip(hs, 0.0, 1.0)
                    proj_mask = proj_mask * (1.0 - hair_roi)
                if all(k in m_pts for k in ("jaw_l", "jaw_r", "chin")):
                    jl, jr, chn = m_pts["jaw_l"], m_pts["jaw_r"], m_pts["chin"]
                    span_l = float(jl[0] - chn[0])
                    span_r = float(jr[0] - chn[0])
                    t_l = np.clip((px_map - chn[0]) / span_l, 0.0, 1.0) if abs(span_l) > 1e-6 else np.zeros_like(px_map)
                    t_r = np.clip((px_map - chn[0]) / span_r, 0.0, 1.0) if abs(span_r) > 1e-6 else np.zeros_like(px_map)
                    jaw_z = np.where(px_map <= chn[0], chn[1] * (1.0 - t_l) + jl[1] * t_l, chn[1] * (1.0 - t_r) + jr[1] * t_r)
                    jaw_keep = np.clip(1.0 - (jaw_z - pz_map) / 0.008, 0.0, 1.0)
                    proj_mask = proj_mask * jaw_keep
                alpha_roi = proj_mask

                alpha_raw = alpha_roi
                alpha_roi = np.clip(_box_blur(alpha_roi, 6), 0.0, 1.0)
                if np.any(brow_keep > 0.25):
                    alpha_roi = np.maximum(alpha_roi, np.clip(alpha_raw, 0.0, 1.0) * brow_keep)
                blended_roi = _laplacian_blend(base_roi, overlay_roi, alpha_roi, levels=4)
                projection_coverage = float(np.mean(alpha_roi[valid_map])) if np.any(valid_map) else 0.0
                # Step 23: Reinject high-frequency dermal detail after Laplacian blending
                blended_roi = np.clip(blended_roi + 0.20 * alpha_roi[:, :, None] * high_roi, 0.0, 1.0)

                # Step 16: Subtle closed-lip contact line reinforcement (prevents bright lip-seam line)
                lips_roi_2k = _upsample_like(lips_1k, (hh, hw))[roi_y0:roi_y1, roi_x0:roi_x1]
                if "lip_mid" in m_pts and np.any(lips_roi_2k > 0.2):
                    lip_mid_z = m_pts["lip_mid"][1]
                    seam_band = np.exp(-(((pz_map - lip_mid_z) / 0.0022) ** 2)) * np.clip(lips_roi_2k, 0.0, 1.0)
                    blended_roi = np.clip(blended_roi * (1.0 - 0.14 * seam_band[:, :, None]), 0.0, 1.0)

                arr[roi_y0:roi_y1, roi_x0:roi_x1] = blended_roi
                brow_contrast = _projected_brow_contrast(blended_roi, px_map, pz_map, valid_map, m_pts)
                feather = 36
                y_a, y_b = max(0, roi_y0 - feather), min(arr.shape[0], roi_y1 + feather)
                x_a, x_b = max(0, roi_x0 - feather), min(arr.shape[1], roi_x1 + feather)
                yy_f, xx_f = np.mgrid[y_a:y_b, x_a:x_b]
                inside = ((yy_f >= roi_y0) & (yy_f < roi_y1) & (xx_f >= roi_x0) & (xx_f < roi_x1)).astype(np.float32)
                soft = np.clip(_box_blur(inside, feather // 2), 0.0, 1.0)
                ring = (soft > 0.02) & (soft < 0.92)
                if np.any(ring):
                    src = arr[y_a:y_b, x_a:x_b]
                    blurred = _box_blur(src, 5)
                    w_ring = (soft * 0.55)[:, :, None]
                    mixed = np.clip(src * (1.0 - w_ring) + blurred * w_ring, 0.0, 1.0)
                    src[ring] = mixed[ring]
                    arr[y_a:y_b, x_a:x_b] = src

                # Step 23: Blend UV-space Scharr gradient-from-luminance (weight=0.35) into MPFBSkinNormal
                rel_1k = relief_roi[::2, ::2]
                alpha_1k = alpha_roi[::2, ::2]
                gx_p, gy_p = _scharr_grad(rel_1k)
                photo_strength = 4.2
                pnx = -gx_p * photo_strength
                pny = -gy_p * photo_strength
                pnz = np.ones_like(rel_1k)
                pinv = 1.0 / np.sqrt(pnx * pnx + pny * pny + pnz * pnz + 1e-8)
                n_photo = np.stack([pnx * pinv, pny * pinv, pnz * pinv], axis=-1)

                ry0_1k, rx0_1k = roi_y0 // 2, roi_x0 // 2
                ry1_1k, rx1_1k = ry0_1k + rel_1k.shape[0], rx0_1k + rel_1k.shape[1]
                n_base = norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] * 2.0 - 1.0
                w_blend = (0.20 * np.clip(alpha_1k, 0.0, 1.0))[:, :, None]
                n_mix = n_base * (1.0 - w_blend) + n_photo * w_blend
                n_mix /= np.sqrt(np.sum(n_mix * n_mix, axis=2, keepdims=True) + 1e-8)
                norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] = np.clip(0.5 + 0.5 * n_mix, 0.0, 1.0)

                # Step 18: Directional brow-hair micro-normal + soft brow-ridge AO when brows unoccluded
                if not brows_occluded and aug_photo_pts:
                    _synthesize_brow_micro_normals_and_ao(
                        norm_1k, orm_1k, fu_map, fv_map, in_crop, aug_photo_pts, roi_x0, roi_y0
                    )

            # Step 18/19: Ultra-subtle dark upper-lash-line margin on 2K upper-eyelid UV for male avatars
            if gender == "male":
                _paint_male_upper_lash_margin(
                    arr[roi_y0:roi_y1, roi_x0:roi_x1],
                    orm_1k,
                    px_map,
                    pz_map,
                    valid_map,
                    m_pts,
                    hair_rgb,
                    roi_x0,
                    roi_y0,
                )

            # Step 24: 6-state male facial hair albedo + Scharr micro-normal relief + beard shadow
            if gender == "male" and facial_hair:
                lips_roi = _upsample_like(lips_1k, (hh, hw))[roi_y0:roi_y1, roi_x0:roi_x1]
                follicle_2k, fh_ao_2k = _apply_male_facial_hair(
                    arr[roi_y0:roi_y1, roi_x0:roi_x1],
                    px_map,
                    pz_map,
                    valid_map,
                    m_pts,
                    facial_hair,
                    lips_roi,
                    hair_rgb,
                )
                if np.any(follicle_2k > 0.01):
                    fh_1k = follicle_2k[::2, ::2]
                    fgx, fgy = _scharr_grad(fh_1k)
                    ry0_1k, rx0_1k = roi_y0 // 2, roi_x0 // 2
                    ry1_1k, rx1_1k = ry0_1k + fh_1k.shape[0], rx0_1k + fh_1k.shape[1]
                    n_roi = norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] * 2.0 - 1.0
                    n_roi[:, :, 0] += -fgx * 2.2
                    n_roi[:, :, 1] += -fgy * 2.2
                    n_roi /= np.sqrt(np.sum(n_roi * n_roi, axis=2, keepdims=True) + 1e-8)
                    norm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k] = np.clip(0.5 + 0.5 * n_roi, 0.0, 1.0)
                    orm_1k[ry0_1k:ry1_1k, rx0_1k:rx1_1k, 0] *= fh_ao_2k[::2, ::2]

    # Step 21: Soft feathered scalp-shadow + baby-hair hairline transition along forehead/temples/nape
    _paint_scalp_hairline_transition(obj, arr, orm_1k, hair_rgb, target_skin_rgb)

    # Keep the albedo compact, but never JPEG-compress vector/data maps. The old
    # Q86 maps softened pores and produced block artefacts in close-up lighting.
    diff_img = pack_numpy_image("MPFBSkinColor", arr, colorspace="sRGB", quality=93, file_format="JPEG")
    norm_img = pack_numpy_image("MPFBSkinNormal", norm_1k, colorspace="Non-Color", file_format="PNG")
    orm_img = pack_numpy_image("MPFBSkinORM", orm_1k, colorspace="Non-Color", file_format="PNG")

    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(mel_prof["specular_level"])
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = float(mel_prof["specular_level"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diff_img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if norm_img is not None and "Normal" in bsdf.inputs:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = norm_img
        nnode = nt.nodes.new("ShaderNodeNormalMap")
        nnode.inputs["Strength"].default_value = 0.48
        nt.links.new(ntex.outputs["Color"], nnode.inputs["Color"])
        nt.links.new(nnode.outputs["Normal"], bsdf.inputs["Normal"])

    if orm_img is not None:
        otex = nt.nodes.new("ShaderNodeTexImage")
        otex.image = orm_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(otex.outputs["Color"], sep.inputs["Color"])
        if "Roughness" in bsdf.inputs:
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        if "Metallic" in bsdf.inputs:
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        _connect_gltf_occlusion(nt, sep.outputs["Red"])

    # Compute final cheek Delta E for telemetry
    cheek_delta_e = 0.0
    if input_cheek_lab is not None and face_mask_2k is not None:
        fm_roi = face_mask_2k[roi_y0:roi_y1, roi_x0:roi_x1]
        cheek_roi = arr[roi_y0:roi_y1, roi_x0:roi_x1]
        sel = fm_roi > 0.72
        if np.any(sel):
            out_lab = rgb_to_cie_lab(cheek_roi[sel][::8]).mean(axis=0)
            cheek_delta_e = cie_lab_delta_e(out_lab, input_cheek_lab)

    return {
        "fitzpatrick_type": int(mel_prof["fitzpatrick_type"]),
        "melanin_index": round(float(mel_prof["melanin_index"]), 4),
        "cheek_delta_e": round(float(cheek_delta_e), 3),
        "cavity_ao_sec": round(float(cavity_ao_sec), 4),
        "brows_occluded": bool(brows_occluded),
        "brow_contrast": round(float(brow_contrast), 4),
        "projection_coverage": round(float(projection_coverage), 4),
    }


def _load_and_pack_existing_jpeg(path: Path, name: str, colorspace: str):
    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path))
    img.name = name
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


def _connect_gltf_occlusion(nt, occ_socket) -> None:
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


def _fallback_mesh_anchors(obj, height: float):
    head_vs = [v.co for v in obj.data.vertices if v.co.z > 0.86 * height]
    if head_vs:
        cx = sum(p.x for p in head_vs) / len(head_vs)
    else:
        xs = [v.co.x for v in obj.data.vertices]
        cx = 0.5 * (min(xs) + max(xs))
    scale = height / 1.625
    eye_l = (cx - 0.030 * scale, 0.932 * height)
    eye_r = (cx + 0.030 * scale, 0.932 * height)
    chin = (cx, 0.872 * height)
    return eye_l, eye_r, chin
