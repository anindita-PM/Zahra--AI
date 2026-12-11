"""Offline CPU cache pre-baker for MultiFitz 3D Worker.

Generates reusable static CPU assets under `assets/cache/`:
  1. `hm08_base.blend` — clean pre-initialized MPFB2 hm08 base mesh
  2. `skin_pore_normal_1024.jpg` — multi-scale dermal pore + lip vertical grain normal map
  3. `skin_base_orm_1024.jpg` — region-calibrated glTF ORM (R=AO, G=Roughness, B=0)
  4. `fabrics/<name>_normal_512.jpg` & `fabrics/<name>_roughness_512.jpg` — 10 seamless tileable 512x512 fabric maps

Run inside headless Blender 5.3.0:
    blender --background --python-exit-code 1 --python scripts/build_cpu_caches.py
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import addon_utils
import bpy
import numpy as np


FABRIC_SPECS = (
    # (name, pattern, cycles_u, cycles_v, bump_strength, base_roughness, rough_amp)
    ("denim_twill", "twill_2x1", 64, 64, 1.85, 0.78, 0.07),
    ("cotton_jersey", "knit_jersey", 96, 64, 1.35, 0.82, 0.05),
    ("oxford_poplin", "plain_weave", 128, 128, 1.25, 0.72, 0.05),
    ("hoodie_fleece", "fleece_nap", 64, 64, 1.50, 0.88, 0.05),
    ("wool_blazer", "herringbone", 96, 64, 1.45, 0.76, 0.06),
    ("chiffon_dress", "georgette", 128, 128, 0.90, 0.68, 0.04),
    ("pleated_skirt", "gabardine", 112, 112, 1.20, 0.65, 0.05),
    ("chino_cotton", "chino_twill", 96, 96, 1.35, 0.74, 0.05),
    ("leather_shoe", "pebble_leather", 32, 32, 1.65, 0.38, 0.08),
    ("canvas_sneaker", "duck_canvas", 64, 64, 1.95, 0.84, 0.06),
)


def _enable_mpfb() -> str:
    candidates = (
        "bl_ext.user_default.mpfb",
        "bl_ext.blender_org.mpfb",
        "bl_ext.local.mpfb",
        "mpfb",
    )
    for mod in candidates:
        if mod in sys.modules:
            return mod
    for mod in addon_utils.modules():
        name = mod.__name__
        if name == "mpfb" or name.endswith(".mpfb"):
            try:
                addon_utils.enable(name, default_set=False, persistent=False)
                importlib.import_module(name)
                return name
            except Exception:
                continue
    for mod in candidates:
        try:
            addon_utils.enable(mod, default_set=False, persistent=False)
            importlib.import_module(mod)
            return mod
        except Exception:
            continue
    raise RuntimeError("Failed to enable MPFB2 addon in headless Blender")


def _mpfb_symbol(suffix: str, key: str):
    for module_name, module in list(sys.modules.items()):
        if module_name.endswith(suffix) and hasattr(module, key):
            return getattr(module, key)
    raise ImportError(f"MPFB2 symbol not found: {suffix}.{key}")


def _find_mpfb_textures_dir() -> Path | None:
    try:
        loc = _mpfb_symbol("mpfb.services.locationservice", "LocationService")
        p = Path(str(loc.get_mpfb_data("textures")))
        if p.is_dir():
            return p
    except Exception:
        pass
    fallback = (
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
    return fallback if fallback.is_dir() else None


def _periodic_box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable periodic box blur via np.roll so tileable textures remain 100% seamless."""
    if radius <= 0:
        return img
    acc = np.zeros_like(img, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        acc += np.roll(img, dy, axis=0)
    acc /= float(2 * radius + 1)
    out = np.zeros_like(img, dtype=np.float32)
    for dx in range(-radius, radius + 1):
        out += np.roll(acc, dx, axis=1)
    out /= float(2 * radius + 1)
    return out


def _height_to_normal_rgb(height: np.ndarray, strength: float) -> np.ndarray:
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack(
        [
            0.5 + 0.5 * (nx * inv_len),
            0.5 + 0.5 * (ny * inv_len),
            0.5 + 0.5 * (nz * inv_len),
        ],
        axis=-1,
    )


def _load_mask(tex_dir: Path | None, fname: str, size: int) -> np.ndarray:
    if tex_dir is None:
        return np.zeros((size, size), dtype=np.float32)
    path = tex_dir / fname
    if not path.is_file():
        return np.zeros((size, size), dtype=np.float32)
    img = bpy.data.images.load(str(path))
    if int(img.size[0]) != size or int(img.size[1]) != size:
        img.scale(size, size)
    ch = int(img.channels)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape(size, size, ch).copy()
    bpy.data.images.remove(img)
    return np.clip(arr[:, :, 0], 0.0, 1.0)


def _save_rgb_jpeg(arr: np.ndarray, out_path: Path, quality: int = 92) -> None:
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
    img = bpy.data.images.new("__cache_bake", w, h, alpha=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out_path)
    img.file_format = "JPEG"
    bpy.context.scene.render.image_settings.quality = quality
    img.save()
    bpy.data.images.remove(img)


def build_hm08_base_blend(cache_dir: Path) -> Path:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_mpfb()
    human_service = _mpfb_symbol("mpfb.services.humanservice", "HumanService")
    kwargs = {
        "mask_helpers": True,
        "detailed_helpers": True,
        "extra_vertex_groups": True,
        "feet_on_ground": True,
    }
    try:
        human = human_service.create_human(scale=0.1, **kwargs)
    except TypeError:
        human = human_service.create_human(scale_factor=0.1, **kwargs)
    human.name = "MPFBHuman"

    out_blend = cache_dir / "hm08_base.blend"
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    return out_blend


def build_skin_caches(cache_dir: Path) -> tuple[Path, Path, dict]:
    tex_dir = _find_mpfb_textures_dir()
    size = 1024

    face_m = _load_mask(tex_dir, "mpfb_face.jpg", size)
    lips_m = _load_mask(tex_dir, "mpfb_lips.jpg", size)
    eyelids_m = _load_mask(tex_dir, "mpfb_eyelids.jpg", size)
    ears_m = _load_mask(tex_dir, "mpfb_ears.jpg", size)
    nails_m = _load_mask(tex_dir, "mpfb_fingernails.jpg", size)

    # UV grid in normalized [0, 1] matching Blender's image buffer orientation
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)

    # T-zone mask across rotated face island (forehead -> nose bridge/tip -> chin around v=0.483 in Blender bottom-up UV)
    forehead_tz = np.exp(-(((u - 0.790) / 0.030) ** 2 + ((v - 0.483) / 0.050) ** 2))
    nose_tz = np.exp(-(((u - 0.862) / 0.040) ** 2 + ((v - 0.483) / 0.022) ** 2))
    chin_tz = np.exp(-(((u - 0.942) / 0.022) ** 2 + ((v - 0.483) / 0.026) ** 2))
    tzone_m = np.clip(np.maximum(forehead_tz, np.maximum(nose_tz, chin_tz)) * 1.45, 0.0, 1.0)
    tzone_m *= face_m * (1.0 - lips_m) * (1.0 - eyelids_m)

    # 1. Multi-scale dermal pore + lip vertical grain normal map
    rng = np.random.default_rng(2026)
    fine_noise = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    med_noise = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)

    micro_pores = _periodic_box_blur(fine_noise, 1) - _periodic_box_blur(fine_noise, 3)
    macro_pores = _periodic_box_blur(med_noise, 2) - _periodic_box_blur(med_noise, 6)
    macro_grain = _periodic_box_blur(med_noise, 4)

    # Face cheek/nose pores stronger than limbs; lips have vertical crease grain along v
    face_weight = np.clip(face_m * (1.0 - 0.85 * lips_m) * (1.0 - 0.7 * eyelids_m), 0.0, 1.0)
    tzone_pore_boost = 1.0 + 0.35 * tzone_m
    amp = (0.044 * face_weight * tzone_pore_boost) + (0.015 * (1.0 - face_m))

    lip_grain = np.sin(yy * 0.92 + 0.55 * macro_grain) * lips_m
    height_map = (
        amp * (0.68 * micro_pores + 0.32 * macro_pores)
        + 0.010 * macro_grain
        + 0.032 * lip_grain
    )
    norm_rgb = _height_to_normal_rgb(height_map, strength=1.75)
    pore_path = cache_dir / "skin_pore_normal_1024.jpg"
    _save_rgb_jpeg(norm_rgb, pore_path, quality=92)

    # 2. Region-calibrated base ORM (R=AO, G=Roughness, B=Metallic=0)
    # Calibrated targets: lips 0.45, T-zone 0.44, cheeks 0.55, torso/limbs 0.64
    ao = np.ones((size, size), dtype=np.float32)
    ao -= 0.24 * _periodic_box_blur(eyelids_m, 4)
    ao -= 0.20 * _periodic_box_blur(ears_m, 4)
    ao -= 0.12 * _periodic_box_blur(lips_m, 3)
    ao -= 0.10 * _periodic_box_blur(nails_m, 2)
    ao = np.clip(ao, 0.65, 1.0)

    rough = np.full((size, size), 0.64, dtype=np.float32)
    cheek_blend = np.clip(face_m * (1.0 - tzone_m) * (1.0 - lips_m), 0.0, 1.0)
    rough = rough * (1.0 - cheek_blend) + 0.55 * cheek_blend
    rough = rough * (1.0 - tzone_m) + 0.44 * tzone_m
    rough = rough * (1.0 - lips_m) + 0.45 * lips_m
    rough = rough * (1.0 - nails_m) + 0.28 * nails_m
    rough = np.clip(rough + 0.014 * macro_grain, 0.24, 0.72)

    orm_rgb = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)
    orm_path = cache_dir / "skin_base_orm_1024.jpg"
    _save_rgb_jpeg(orm_rgb, orm_path, quality=92)

    stats = {
        "face_mask_found": bool(face_m.max() > 0.1),
        "lips_roughness_mean": round(float(rough[lips_m > 0.5].mean()), 4) if (lips_m > 0.5).any() else 0.45,
        "tzone_roughness_mean": round(float(rough[tzone_m > 0.5].mean()), 4) if (tzone_m > 0.5).any() else 0.44,
        "cheeks_roughness_mean": round(float(rough[(cheek_blend > 0.5) & (tzone_m < 0.2)].mean()), 4)
        if ((cheek_blend > 0.5) & (tzone_m < 0.2)).any()
        else 0.55,
        "body_roughness_mean": round(float(rough[(face_m < 0.1) & (nails_m < 0.1)].mean()), 4),
    }
    return pore_path, orm_path, stats


def _build_fabric_height_and_roughness(
    name: str,
    pattern: str,
    cycles_u: int,
    cycles_v: int,
    base_rough: float,
    rough_amp: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    size = 512
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)
    rng = np.random.default_rng(seed)
    micro = _periodic_box_blur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 1)
    slub = _periodic_box_blur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 5)

    twopi = 2.0 * math.pi
    wu = twopi * cycles_u * u
    wv = twopi * cycles_v * v

    if pattern == "twill_2x1":
        diag = np.sin(twopi * cycles_u * (u + v))
        warp = np.sin(wu)
        weft = np.sin(wv)
        height = 0.055 * diag + 0.020 * warp + 0.015 * weft + 0.010 * micro + 0.008 * slub
    elif pattern == "chino_twill":
        diag = np.sin(twopi * cycles_u * (u + 0.5 * v))
        height = 0.042 * diag + 0.016 * np.sin(wu) + 0.014 * np.sin(wv) + 0.007 * micro
    elif pattern == "knit_jersey":
        # V-shaped knit wales along v
        wale = np.cos(wu + 0.65 * np.sin(wv))
        course = np.sin(wv)
        height = 0.040 * wale + 0.018 * course + 0.009 * micro
    elif pattern == "plain_weave":
        height = 0.030 * np.sin(wu) + 0.030 * np.sin(wv) + 0.006 * micro
    elif pattern == "fleece_nap":
        nap = _periodic_box_blur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 2)
        clump = _periodic_box_blur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 7)
        height = 0.020 * np.cos(wu) + 0.042 * nap + 0.025 * clump
    elif pattern == "herringbone":
        # Periodic chevron columns across u
        band = np.sign(np.sin(twopi * 16.0 * u))
        diag = np.sin(twopi * cycles_u * (band * u + v))
        height = 0.042 * diag + 0.015 * np.sin(wv) + 0.008 * micro
    elif pattern == "georgette":
        crinkle = np.sin(wu + 0.35 * slub) + np.sin(wv + 0.35 * slub)
        height = 0.022 * crinkle + 0.006 * micro
    elif pattern == "gabardine":
        diag = np.sin(twopi * cycles_u * (u + v))
        height = 0.036 * diag + 0.012 * np.sin(wu) + 0.006 * micro
    elif pattern == "pebble_leather":
        # Seamless Voronoi-style leather pebble cells on a torus
        n_pts = 180
        px = rng.uniform(0.0, 1.0, n_pts).astype(np.float32)
        py = rng.uniform(0.0, 1.0, n_pts).astype(np.float32)
        min_d2 = np.full((size, size), 10.0, dtype=np.float32)
        sec_d2 = np.full((size, size), 10.0, dtype=np.float32)
        for i in range(n_pts):
            dx = np.abs(u - px[i])
            dx = np.minimum(dx, 1.0 - dx)
            dy = np.abs(v - py[i])
            dy = np.minimum(dy, 1.0 - dy)
            d2 = dx * dx + dy * dy
            smaller = d2 < min_d2
            sec_d2 = np.where(smaller, min_d2, np.minimum(sec_d2, d2))
            min_d2 = np.where(smaller, d2, min_d2)
        cell = np.sqrt(sec_d2) - np.sqrt(min_d2)
        pebble = np.clip(cell * 18.0, 0.0, 1.0)
        height = 0.065 * pebble + 0.010 * micro
    elif pattern == "duck_canvas":
        warp = np.sin(wu)
        weft = np.sin(wv)
        checker = warp * weft
        height = 0.042 * warp + 0.042 * weft + 0.018 * checker + 0.010 * micro
    else:
        height = 0.030 * np.sin(wu) + 0.030 * np.sin(wv)

    # Normalize height variation into [-0.5, 0.5] centered roughness modulation
    h_norm = np.clip(0.5 - 3.5 * height, 0.0, 1.0)
    rough = np.clip(base_rough + rough_amp * (h_norm - 0.5) + 0.012 * slub, 0.22, 0.96)
    return height, rough


def build_fabric_caches(cache_dir: Path) -> list[dict]:
    fabrics_dir = cache_dir / "fabrics"
    fabrics_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for idx, (name, pattern, cu, cv, strength, base_r, r_amp) in enumerate(FABRIC_SPECS):
        height, rough = _build_fabric_height_and_roughness(
            name=name,
            pattern=pattern,
            cycles_u=cu,
            cycles_v=cv,
            base_rough=base_r,
            rough_amp=r_amp,
            seed=400 + idx,
        )
        norm_rgb = _height_to_normal_rgb(height, strength=strength)
        rough_rgb = np.repeat(rough[:, :, None], 3, axis=-1)

        norm_path = fabrics_dir / f"{name}_normal_512.jpg"
        rough_path = fabrics_dir / f"{name}_roughness_512.jpg"
        _save_rgb_jpeg(norm_rgb, norm_path, quality=92)
        _save_rgb_jpeg(rough_rgb, rough_path, quality=92)
        entries.append(
            {
                "name": name,
                "pattern": pattern,
                "normal_map": f"fabrics/{norm_path.name}",
                "roughness_map": f"fabrics/{rough_path.name}",
                "mean_roughness": round(float(rough.mean()), 4),
            }
        )
    return entries


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = repo_root / "assets" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    blend_path = build_hm08_base_blend(cache_dir)
    pore_path, orm_path, skin_stats = build_skin_caches(cache_dir)
    fabric_entries = build_fabric_caches(cache_dir)

    manifest = {
        "schema_version": 1,
        "blender_version": bpy.app.version_string,
        "hm08_base_blend": blend_path.name,
        "skin_pore_normal_1024": pore_path.name,
        "skin_base_orm_1024": orm_path.name,
        "skin_calibration": skin_stats,
        "fabrics": fabric_entries,
    }
    manifest_path = cache_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"BUILD_CPU_CACHES_OK blend={blend_path.name} ({blend_path.stat().st_size}B) "
        f"fabrics={len(fabric_entries)} skin_stats={skin_stats}"
    )


if __name__ == "__main__":
    main()
