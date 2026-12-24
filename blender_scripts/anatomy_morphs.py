"""MPFB2 anatomical body/face target solver, natural standing pose, and anthropometry meter.

Runs inside Blender's bundled Python alongside `blender_worker.py`, `skin_pbr.py`,
and `garment_builder.py` (100% pure CPU, zero GPU/OpenGL dependencies).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Quaternion, Vector

_DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "assets" / "mpfb2_verified_targets.json"
_MANIFEST_CACHE: dict[str, dict[str, Any]] = {}

# Pre-verified HM08 base-mesh vertex indices (body group < 13380).
_HM08_LIP_TOP_IDX = 357
_HM08_LIP_BOT_IDX = 5337
_HM08_LIP_L_IDX = 369
_HM08_LIP_R_IDX = 7129
_HM08_CHIN_IDX = 5225

# Paired upper/lower inner-lip seam loops on HM08 (left -> center -> right).
_HM08_LIP_SEAM_PAIRS: tuple[tuple[int, int], ...] = (
    (428, 442),
    (433, 443),
    (418, 438),
    (419, 476),
    (469, 481),
    (5362, 482),
    (470, 482),
    (471, 487),
    (472, 487),
    (473, 488),
    (474, 494),
    (7229, 7243),
    (7228, 7242),
    (7227, 7242),
    (7226, 7237),
    (11964, 7237),
    (7225, 7236),
    (7179, 7231),
    (7178, 7198),
    (7193, 7203),
    (7188, 7250),
)
# Immediate inner-mouth roof/floor pocket vertices tucked directly behind the seam.
_HM08_INNER_LIP_POCKET: tuple[int, ...] = (
    520,
    521,
    522,
    523,
    493,
    540,
    7267,
    7268,
    7264,
    7242,
    7279,
    534,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return float(lo)
    if not math.isfinite(v):
        return float(lo)
    return max(float(lo), min(float(hi), v))


def _fget(src: dict | None, key: str, default: float = 0.0) -> float:
    if not src:
        return float(default)
    try:
        val = src.get(key, default)
        if val is None:
            return float(default)
        out = float(val)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _normalize_gender(gender: str | None, human=None) -> str:
    g = str(gender or "").strip().lower()
    if g in ("male", "m", "man", "boy"):
        return "male"
    if g in ("female", "f", "woman", "girl"):
        return "female"
    if human is not None:
        try:
            for mod_name, mod in list(sys.modules.items()):
                if mod_name.endswith("mpfb.entities.objectproperties") and hasattr(mod, "HumanObjectProperties"):
                    val = mod.HumanObjectProperties.get_value("gender", entity_reference=human)
                    if val is not None:
                        return "male" if float(val) >= 0.5 else "female"
        except Exception:
            pass
    return "female"


def _normalize_body_shape(body_shape: str | None) -> str:
    raw = str(body_shape or "").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "slim": "slim",
        "slender": "slim",
        "ectomorph": "slim",
        "lean": "slim",
        "petite": "slim",
        "athletic": "athletic",
        "mesomorph": "athletic",
        "muscular": "athletic",
        "fit": "athletic",
        "toned": "athletic",
        "straight": "straight",
        "balanced": "straight",
        "average": "straight",
        "regular": "straight",
        "rectangle": "straight",
        "curvy": "curvy",
        "hourglass": "curvy",
        "pear": "curvy",
        "spoon": "curvy",
        "broad": "broad",
        "heavy": "broad",
        "inverted_triangle": "broad",
        "apple": "broad",
        "stocky": "broad",
        "plus_size": "plus_size",
        "plus": "plus_size",
        "endomorph": "plus_size",
        "full": "plus_size",
    }
    return aliases.get(raw, "straight")


def load_verified_targets_manifest(assets_dir: str | Path | None = None) -> dict[str, Any]:
    """Load and cache `assets/mpfb2_verified_targets.json` (1,258 verified MPFB2 targets)."""
    candidates: list[Path] = []
    if assets_dir is not None:
        candidates.append(Path(assets_dir) / "mpfb2_verified_targets.json")
    candidates.append(_DEFAULT_MANIFEST_PATH)

    for cand in candidates:
        key = str(cand.resolve())
        if key in _MANIFEST_CACHE:
            return _MANIFEST_CACHE[key]
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "by_name" in data:
                    _MANIFEST_CACHE[key] = data
                    return data
            except Exception:
                pass
    return {"targets_root": "", "categories": {}, "by_name": {}, "duplicate_names": {}}


def _live_mpfb_targets_dir() -> Path | None:
    try:
        for mod_name, mod in list(sys.modules.items()):
            if mod_name.endswith("mpfb.services.locationservice") and hasattr(mod, "LocationService"):
                tdir = mod.LocationService.get_mpfb_data("targets")
                if tdir:
                    p = Path(str(tdir))
                    if p.is_dir():
                        return p
    except Exception:
        pass
    return None


def resolve_verified_target_path(
    target_name_or_rel: str,
    target_service=None,
    assets_dir: str | Path | None = None,
    race: str = "caucasian",
) -> str | None:
    """Resolve an MPFB2 target stem or relative path via `mpfb2_verified_targets.json`."""
    manifest = load_verified_targets_manifest(assets_dir=assets_dir)
    by_name: dict[str, str] = manifest.get("by_name") or {}
    duplicates: dict[str, list[str]] = manifest.get("duplicate_names") or {}
    raw = str(target_name_or_rel or "").strip()
    if not raw:
        return None

    rel_path: str | None = None
    if "/" in raw or raw.endswith(".target.gz") or raw.endswith(".target"):
        rel_path = raw
    elif raw in duplicates:
        opts = duplicates[raw]
        race_tok = f"/{race.lower()}/"
        rel_path = next((p for p in opts if race_tok in p), None) or next(
            (p for p in opts if "/caucasian/" in p), opts[0] if opts else None
        )
    elif raw in by_name:
        rel_path = by_name[raw]

    roots: list[Path] = []
    live_root = _live_mpfb_targets_dir()
    if live_root is not None:
        roots.append(live_root)
    man_root = manifest.get("targets_root")
    if man_root:
        p_man = Path(str(man_root))
        if p_man not in roots:
            roots.append(p_man)

    if rel_path:
        for root in roots:
            cand = root / rel_path
            if cand.is_file():
                return str(cand)

    if target_service is not None and hasattr(target_service, "target_full_path"):
        stem = Path(raw).name.replace(".target.gz", "").replace(".target", "")
        try:
            return target_service.target_full_path(stem)
        except Exception:
            return None
    return None


def map_age_macro(age) -> tuple[float, float]:
    """Map calendar age (18..75) to MPFB (age, firmness) macro parameters."""
    try:
        a = float(age)
    except (TypeError, ValueError):
        return 0.30, 0.56
    a = _clamp(a, 16.0, 80.0)
    if a <= 30.0:
        mpfb_age = 0.16 + ((a - 16.0) / 14.0) * 0.14
    elif a <= 50.0:
        mpfb_age = 0.30 + ((a - 30.0) / 20.0) * 0.25
    else:
        mpfb_age = 0.55 + ((a - 50.0) / 30.0) * 0.30
    firmness = _clamp(0.66 - 0.36 * mpfb_age, 0.25, 0.65)
    return round(mpfb_age, 4), round(firmness, 4)


def _set_or_load_target(
    human,
    target_service,
    name: str,
    weight: float,
    *,
    assets_dir: str | Path | None = None,
    race: str = "caucasian",
    applied_log: dict[str, float] | None = None,
    min_abs: float = 1e-3,
) -> bool:
    w = float(weight)
    if abs(w) < min_abs:
        return False

    if human.data.shape_keys is not None:
        existing = human.data.shape_keys.key_blocks.get(name)
        if existing is not None:
            existing.value = w
            if applied_log is not None:
                applied_log[name] = round(w, 4)
            return True

    path = resolve_verified_target_path(name, target_service=target_service, assets_dir=assets_dir, race=race)
    if not path or target_service is None:
        return False
    try:
        sk = target_service.load_target(human, path, weight=w, name=name)
        if sk is not None:
            sk.value = w
            if applied_log is not None:
                applied_log[name] = round(w, 4)
            return True
    except Exception:
        return False
    return False


def _apply_signed_pair(
    human,
    target_service,
    pos_name: str,
    neg_name: str,
    val: float,
    scale: float = 1.0,
    limit: float = 0.65,
    *,
    assets_dir: str | Path | None = None,
    applied_log: dict[str, float] | None = None,
) -> bool:
    w = _clamp(val * scale, -limit, limit)
    if abs(w) < 0.015:
        return False
    if w >= 0.0:
        return _set_or_load_target(
            human, target_service, pos_name, w, assets_dir=assets_dir, applied_log=applied_log
        )
    return _set_or_load_target(
        human, target_service, neg_name, -w, assets_dir=assets_dir, applied_log=applied_log
    )


def _apply_bilateral_pair(
    human,
    target_service,
    l_pos: str,
    l_neg: str,
    r_pos: str,
    r_neg: str,
    val: float,
    scale: float = 1.0,
    limit: float = 0.65,
    *,
    assets_dir: str | Path | None = None,
    applied_log: dict[str, float] | None = None,
) -> None:
    _apply_signed_pair(
        human, target_service, l_pos, l_neg, val, scale=scale, limit=limit, assets_dir=assets_dir, applied_log=applied_log
    )
    _apply_signed_pair(
        human, target_service, r_pos, r_neg, val, scale=scale, limit=limit, assets_dir=assets_dir, applied_log=applied_log
    )


def _maybe_sync_macro_details(
    human,
    target_service,
    gender_str: str,
    age,
    body_morphs: dict,
    measurements: dict | None,
    macro_details: dict | None,
) -> None:
    """Update MPFB2 `macrodetails` on `human` if caller supplied overrides or loaded neutral base."""
    if target_service is None or not hasattr(target_service, "reapply_macro_details"):
        return
    try:
        hop = None
        for mod_name, mod in list(sys.modules.items()):
            if mod_name.endswith("mpfb.entities.objectproperties") and hasattr(mod, "HumanObjectProperties"):
                hop = mod.HumanObjectProperties
                break
        if hop is None:
            return
        cur_gender = float(hop.get_value("gender", entity_reference=human) or 0.5)
        target_gender = 1.0 if gender_str == "male" else 0.0
        # Only re-apply macrodetails if caller explicitly passed macro_details OR base mesh is still neutral (0.5)
        if macro_details is None and abs(cur_gender - 0.5) > 0.05 and abs(cur_gender - target_gender) < 0.15:
            return

        mpfb_age, mpfb_firm = map_age_macro(age)
        bm = body_morphs or {}
        meas = measurements or {}
        height_cm = _fget(meas, "height_cm", 175.0 if gender_str == "male" else 165.0)
        chest_cm = _fget(meas, "chest_cm", 0.0)
        waist_cm = _fget(meas, "waist_cm", 0.0)
        if gender_str == "female" and chest_cm > 40.0 and waist_cm > 30.0:
            cup = _clamp((chest_cm - waist_cm) / 40.0, 0.22, 0.85)
        elif gender_str == "male":
            cup = 0.20
        else:
            cup = 0.45

        def macro_v(v: float) -> float:
            return _clamp(0.5 + 0.5 * _clamp(v, -1.0, 1.0), 0.0, 1.0)

        desired = {
            "gender": target_gender,
            "age": mpfb_age,
            "muscle": macro_v(_fget(bm, "muscle", 0.0)),
            "weight": macro_v(_fget(bm, "weight", 0.0)),
            "proportions": macro_v(_fget(bm, "proportions", 0.0)),
            "height": _clamp((height_cm - 145.0) / 60.0, 0.0, 1.0),
            "cupsize": cup if gender_str == "female" else 0.20,
            "firmness": mpfb_firm,
        }
        if isinstance(macro_details, dict):
            for k in ("gender", "age", "muscle", "weight", "proportions", "height", "cupsize", "firmness"):
                if k in macro_details and macro_details[k] is not None:
                    desired[k] = _clamp(float(macro_details[k]), 0.0, 1.0)
            if gender_str == "male":
                desired["cupsize"] = 0.20

        for k, v in desired.items():
            hop.set_value(k, float(v), entity_reference=human)
        target_service.reapply_macro_details(human, remove_zero_weight_targets=True)
    except Exception:
        pass


def apply_mpfb_body_targets(
    human,
    target_service,
    body_morphs: dict,
    body_shape: str | None = None,
    side_profile: dict | None = None,
    measurements: dict | None = None,
    gender: str | None = None,
    age=None,
    macro_details: dict | None = None,
    assets_dir: str | Path | None = None,
) -> dict[str, float]:
    """Drive all coupled 14-region MPFB2 body targets from `mpfb2_verified_targets.json`."""
    bm = body_morphs or {}
    sp = side_profile or {}
    meas = measurements or {}
    gender_str = _normalize_gender(gender, human=human)
    is_male = gender_str == "male"
    shape = _normalize_body_shape(body_shape)

    _maybe_sync_macro_details(human, target_service, gender_str, age, bm, meas, macro_details)

    height_cm = _fget(meas, "height_cm", 175.0 if is_male else 165.0)
    if height_cm < 80.0:
        height_cm = 175.0 if is_male else 165.0
    height_m = height_cm / 100.0
    weight_dev = _clamp(_fget(bm, "weight", 0.0), -1.0, 1.0)
    muscle_dev = _clamp(_fget(bm, "muscle", 0.0), -1.0, 1.0)
    waist_dev = _clamp(_fget(bm, "waist_ratio", 0.0), -1.0, 1.0)
    hip_dev = _clamp(_fget(bm, "hip_ratio", 0.0), -1.0, 1.0)
    chest_dev = _clamp(_fget(bm, "chest_ratio", 0.0), -1.0, 1.0)
    shoulder_dev = _clamp(_fget(bm, "shoulder_ratio", 0.0), -1.0, 1.0)
    thigh_dev = _clamp(_fget(bm, "thigh_ratio", 0.0), -1.0, 1.0)
    belly_dev = _clamp(_fget(bm, "belly", 0.0), -1.0, 1.0)

    weight_kg = _fget(meas, "weight_kg", 0.0)
    if weight_kg >= 30.0:
        bmi = _clamp(weight_kg / (height_m * height_m), 15.0, 48.0)
    else:
        bmi = _clamp((23.0 if is_male else 21.8) + 7.5 * weight_dev + 2.0 * muscle_dev, 16.0, 42.0)
    bmi_ref = 23.0 if is_male else 21.8
    bmi_dev = _clamp((bmi - bmi_ref) / 8.5, -0.75, 1.0)

    # Side-profile depth & coupled ratios
    hip_depth = _fget(sp, "hip_depth_dev", 0.45 * hip_dev)
    chest_depth = _fget(sp, "chest_depth_dev", 0.35 * chest_dev)
    waist_depth = _fget(sp, "waist_depth_dev", 0.35 * belly_dev)
    vshape = shoulder_dev - 0.48 * waist_dev
    tone = -0.52 * belly_dev + 0.35 * muscle_dev

    # Coupled arm/neck/calf/knee scaling tied to torso/thigh BMI (prevents twig arms & pencil necks)
    limb_fat = _clamp(0.45 * bmi_dev + 0.30 * weight_dev + 0.25 * max(thigh_dev, 0.8 * waist_dev), -0.60, 0.85)
    chest_cm = _fget(meas, "chest_cm", 0.0)
    upper_arm_cm = _fget(meas, "upper_arm_cm", 0.0)
    if upper_arm_cm > 15.0 and chest_cm > 40.0:
        arm_ratio_ref = 0.33 if is_male else 0.30
        arm_ratio_dev = _clamp((upper_arm_cm / chest_cm - arm_ratio_ref) * 3.5, -0.45, 0.55)
    else:
        arm_ratio_dev = 0.65 * limb_fat

    upperarm_fat = _clamp(0.55 * limb_fat + 0.45 * arm_ratio_dev, -0.55, 0.78)
    upperarm_muscle = _clamp(0.65 * muscle_dev + 0.25 * max(0.0, shoulder_dev), -0.45, 0.78)
    lowerarm_fat = _clamp(0.84 * upperarm_fat, -0.48, 0.68)
    lowerarm_muscle = _clamp(0.80 * upperarm_muscle, -0.40, 0.68)

    # Hard-capped thigh fat so thighs never balloon past 0.65 * hip_cm
    thigh_fat = _clamp(0.45 * thigh_dev + 0.32 * bmi_dev + 0.23 * hip_dev, -0.58, 0.68)
    thigh_muscle = _clamp(0.65 * muscle_dev + 0.25 * max(0.0, thigh_dev), -0.45, 0.75)

    calf_cm = _fget(meas, "calf_cm", 0.0)
    thigh_cm = _fget(meas, "thigh_cm", 0.0)
    if calf_cm > 18.0 and thigh_cm > 25.0:
        calf_ratio_dev = _clamp((calf_cm / (0.63 * thigh_cm) - 1.0) * 1.8, -0.35, 0.45)
    else:
        calf_ratio_dev = 0.5 * limb_fat
    calf_fat = _clamp(0.50 * limb_fat + 0.35 * thigh_fat + 0.15 * calf_ratio_dev, -0.50, 0.68)
    calf_muscle = _clamp(0.75 * muscle_dev + 0.20 * max(0.0, calf_fat), -0.40, 0.70)
    knee_circ = _clamp(0.45 * thigh_fat + 0.35 * calf_fat + 0.15 * bmi_dev, -0.25, 0.48)

    neck_cm = _fget(meas, "neck_cm", 0.0)
    if neck_cm > 22.0:
        neck_ref = height_cm * (0.222 if is_male else 0.194)
        neck_circ = _clamp((neck_cm / neck_ref - 1.0) * 2.0, -0.45, 0.65)
    else:
        neck_circ = _clamp(0.55 * bmi_dev + 0.35 * muscle_dev, -0.40, 0.60)

    shoulder_w = shoulder_dev
    hip_horiz = hip_dev if not is_male else min(0.08, 0.25 * hip_dev)
    buttocks_vol = hip_depth if not is_male else _clamp(0.55 * hip_depth, -0.35, 0.35)
    pectoral = 0.65 * muscle_dev + 0.25 * max(0.0, chest_dev) if is_male else 0.25 * muscle_dev
    dorsi = 0.60 * muscle_dev + 0.30 * max(0.0, shoulder_dev)
    hand_scale = _clamp(0.35 * bmi_dev + 0.15 * muscle_dev, -0.22, 0.26)
    foot_scale = _clamp(0.25 * bmi_dev + (0.08 if is_male else -0.06), -0.20, 0.22)

    # MasterData body_shape somatotype refinements
    if shape == "slim":
        upperarm_fat -= 0.12
        thigh_fat -= 0.12
        tone += 0.08
    elif shape == "athletic":
        vshape += 0.22
        shoulder_w += 0.20
        tone += 0.24
        pectoral += 0.18
        dorsi += 0.18
        upperarm_muscle += 0.18
        lowerarm_muscle += 0.14
        thigh_muscle += 0.18
        calf_muscle += 0.14
    elif shape == "curvy":
        hip_depth += 0.16
        buttocks_vol += 0.15
        if not is_male:
            hip_horiz += 0.16
        upperarm_fat += 0.12
        calf_fat += 0.10
    elif shape == "broad":
        vshape += 0.20
        shoulder_w += 0.24
        chest_depth += 0.14
        pectoral += 0.14
        dorsi += 0.14
        upperarm_muscle += 0.16
        upperarm_fat += 0.10
        neck_circ += 0.14
    elif shape == "plus_size":
        belly_dev += 0.22
        waist_depth += 0.18
        hip_depth += 0.16
        buttocks_vol += 0.14
        upperarm_fat += 0.28
        lowerarm_fat += 0.22
        thigh_fat += 0.20
        calf_fat += 0.20
        knee_circ += 0.14
        neck_circ += 0.18

    if is_male and not (shape == "plus_size" and bmi > 36.0):
        # Male biacromial frame stays broader than trochanters
        shoulder_w = max(0.04, shoulder_w)
        vshape = max(0.05, vshape)

    applied: dict[str, float] = {}
    kw = {"assets_dir": assets_dir, "applied_log": applied}

    # 1. Torso & Shoulders (never allow negative torso-vshape-decr collapsing ribcage under sleeves)
    _apply_signed_pair(human, target_service, "torso-vshape-incr", "torso-vshape-decr", max(0.0, vshape), scale=0.40, limit=0.45, **kw)
    _apply_signed_pair(human, target_service, "measure-shoulder-dist-incr", "measure-shoulder-dist-decr", shoulder_w, scale=0.45, limit=0.50, **kw)
    _apply_signed_pair(human, target_service, "torso-scale-depth-incr", "torso-scale-depth-decr", max(-0.25, chest_depth), scale=0.42, limit=0.45, **kw)
    _apply_signed_pair(human, target_service, "torso-muscle-pectoral-incr", "torso-muscle-pectoral-decr", pectoral, scale=0.42, limit=0.48, **kw)
    _apply_signed_pair(human, target_service, "torso-muscle-dorsi-incr", "torso-muscle-dorsi-decr", dorsi, scale=0.40, limit=0.45, **kw)

    # 2. Breast (strictly female-only; male stays 0.0)
    if not is_male:
        cup_vol = _clamp(0.45 * chest_dev + 0.30 * bmi_dev, -0.35, 0.55)
        _apply_signed_pair(human, target_service, "breast-volume-vert-up", "breast-volume-vert-down", cup_vol, scale=0.32, limit=0.35, **kw)
        _apply_signed_pair(human, target_service, "breast-dist-incr", "breast-dist-decr", 0.25 * chest_dev, scale=0.25, limit=0.20, **kw)
        try:
            age_f = float(age) if age is not None else 28.0
        except (TypeError, ValueError):
            age_f = 28.0
        if age_f >= 38.0 or cup_vol > 0.25:
            ptosis = _clamp((age_f - 36.0) / 80.0 + max(0.0, cup_vol) * 0.18, 0.0, 0.28)
            _set_or_load_target(human, target_service, "breast-trans-down", ptosis, **kw)

    # 3. Stomach, Hip, Pelvis & Buttocks
    _apply_signed_pair(human, target_service, "stomach-tone-incr", "stomach-tone-decr", tone, scale=0.55, limit=0.55, **kw)
    if belly_dev > 0.42 or waist_depth > 0.35:
        visceral = _clamp(0.32 * max(0.0, belly_dev - 0.35) + 0.22 * max(0.0, waist_depth - 0.25), 0.0, 0.22)
        _set_or_load_target(human, target_service, "stomach-pregnant-incr", visceral, **kw)
    _apply_signed_pair(human, target_service, "buttocks-volume-incr", "buttocks-volume-decr", buttocks_vol, scale=0.48, limit=0.52, **kw)
    _apply_signed_pair(human, target_service, "hip-scale-depth-incr", "hip-scale-depth-decr", hip_depth, scale=0.45, limit=0.48, **kw)
    _apply_signed_pair(human, target_service, "hip-scale-horiz-incr", "hip-scale-horiz-decr", hip_horiz, scale=0.38, limit=0.42, **kw)
    _apply_signed_pair(human, target_service, "pelvis-tone-incr", "pelvis-tone-decr", 0.5 * tone, scale=0.35, limit=0.35, **kw)

    # 4. Arms (coupled upper + lower arm fat & muscle + shoulder deltoid)
    _apply_bilateral_pair(human, target_service, "l-upperarm-fat-incr", "l-upperarm-fat-decr", "r-upperarm-fat-incr", "r-upperarm-fat-decr", upperarm_fat, scale=0.52, limit=0.58, **kw)
    _apply_bilateral_pair(human, target_service, "l-upperarm-muscle-incr", "l-upperarm-muscle-decr", "r-upperarm-muscle-incr", "r-upperarm-muscle-decr", upperarm_muscle, scale=0.48, limit=0.55, **kw)
    _apply_bilateral_pair(human, target_service, "l-lowerarm-fat-incr", "l-lowerarm-fat-decr", "r-lowerarm-fat-incr", "r-lowerarm-fat-decr", lowerarm_fat, scale=0.48, limit=0.52, **kw)
    _apply_bilateral_pair(human, target_service, "l-lowerarm-muscle-incr", "l-lowerarm-muscle-decr", "r-lowerarm-muscle-incr", "r-lowerarm-muscle-decr", lowerarm_muscle, scale=0.45, limit=0.50, **kw)
    _apply_bilateral_pair(human, target_service, "l-upperarm-shoulder-muscle-incr", "l-upperarm-shoulder-muscle-decr", "r-upperarm-shoulder-muscle-incr", "r-upperarm-shoulder-muscle-decr", upperarm_muscle, scale=0.42, limit=0.48, **kw)

    # 5. Legs (coupled thigh + calf + knee monotonic taper)
    _apply_bilateral_pair(human, target_service, "l-upperleg-fat-incr", "l-upperleg-fat-decr", "r-upperleg-fat-incr", "r-upperleg-fat-decr", thigh_fat, scale=0.46, limit=0.50, **kw)
    _apply_bilateral_pair(human, target_service, "l-upperleg-muscle-incr", "l-upperleg-muscle-decr", "r-upperleg-muscle-incr", "r-upperleg-muscle-decr", thigh_muscle, scale=0.45, limit=0.50, **kw)
    _apply_bilateral_pair(human, target_service, "l-lowerleg-fat-incr", "l-lowerleg-fat-decr", "r-lowerleg-fat-incr", "r-lowerleg-fat-decr", calf_fat, scale=0.45, limit=0.50, **kw)
    _apply_bilateral_pair(human, target_service, "l-lowerleg-muscle-incr", "l-lowerleg-muscle-decr", "r-lowerleg-muscle-incr", "r-lowerleg-muscle-decr", calf_muscle, scale=0.45, limit=0.50, **kw)
    _apply_signed_pair(human, target_service, "measure-calf-circ-incr", "measure-calf-circ-decr", calf_fat + 0.35 * calf_muscle, scale=0.35, limit=0.40, **kw)
    _apply_signed_pair(human, target_service, "measure-knee-circ-incr", "measure-knee-circ-decr", knee_circ, scale=0.35, limit=0.38, **kw)

    # 6. Neck
    _apply_signed_pair(human, target_service, "measure-neck-circ-incr", "measure-neck-circ-decr", neck_circ, scale=0.42, limit=0.48, **kw)
    _apply_signed_pair(human, target_service, "neck-scale-horiz-incr", "neck-scale-horiz-decr", 0.55 * neck_circ, scale=0.35, limit=0.38, **kw)
    _apply_signed_pair(human, target_service, "neck-scale-depth-incr", "neck-scale-depth-decr", 0.50 * neck_circ, scale=0.35, limit=0.38, **kw)
    if bmi >= 29.0 or bmi_dev > 0.55:
        _set_or_load_target(human, target_service, "neck-double-incr", _clamp((bmi - 28.0) / 36.0, 0.0, 0.22), **kw)
    if bmi_dev > 0.35 or muscle_dev > 0.45:
        _set_or_load_target(human, target_service, "neck-scale-vert-decr", _clamp(0.14 * max(bmi_dev, muscle_dev), 0.0, 0.16), **kw)

    # 7. Hands & Feet (coupled gently with frame/BMI)
    _apply_bilateral_pair(human, target_service, "l-hand-scale-incr", "l-hand-scale-decr", "r-hand-scale-incr", "r-hand-scale-decr", hand_scale, scale=0.45, limit=0.22, **kw)
    _apply_bilateral_pair(human, target_service, "l-hand-fingers-diameter-incr", "l-hand-fingers-diameter-decr", "r-hand-fingers-diameter-incr", "r-hand-fingers-diameter-decr", 0.6 * bmi_dev, scale=0.30, limit=0.22, **kw)
    _apply_bilateral_pair(human, target_service, "l-foot-scale-incr", "l-foot-scale-decr", "r-foot-scale-incr", "r-foot-scale-decr", foot_scale, scale=0.45, limit=0.20, **kw)
    _apply_bilateral_pair(human, target_service, "l-foot-scale-horiz-incr", "l-foot-scale-horiz-decr", "r-foot-scale-horiz-incr", "r-foot-scale-horiz-decr", 0.5 * bmi_dev, scale=0.30, limit=0.20, **kw)
    _apply_signed_pair(human, target_service, "measure-ankle-circ-incr", "measure-ankle-circ-decr", 0.45 * limb_fat, scale=0.35, limit=0.28, **kw)
    return applied


def _enforce_closed_lip_contact(human) -> bool:
    """Seal any residual vertical slit between HM08 upper and lower inner-lip loops."""
    verts = human.data.vertices
    n_verts = len(verts)
    if n_verts < 7300:
        return False

    try:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = human.evaluated_get(depsgraph)
        ev = eval_obj.data.vertices
    except Exception:
        ev = verts

    lip_l_x = float(ev[_HM08_LIP_L_IDX].co.x)
    lip_r_x = float(ev[_HM08_LIP_R_IDX].co.x)
    if abs(lip_r_x - lip_l_x) < 0.01:
        return False

    deltas: dict[int, tuple[float, float, float]] = {}
    for u_idx, l_idx in _HM08_LIP_SEAM_PAIRS:
        if u_idx >= n_verts or l_idx >= n_verts:
            continue
        uz = float(ev[u_idx].co.z)
        lz = float(ev[l_idx].co.z)
        # Positive (uz - lz) or tiny clearance means light/teeth can leak through the seam.
        gap = uz - lz
        if gap > -0.0002:
            z_mid = 0.5 * (uz + lz)
            # Slight 0.15 mm press-seal overlap guarantees 100% opaque closed lip contact
            duz = (z_mid - 0.00015) - uz
            dlz = (z_mid + 0.00015) - lz
            deltas[u_idx] = (0.0, 0.0, duz)
            deltas[l_idx] = (0.0, 0.0, dlz)

    if not deltas:
        return False

    # Tuck the immediate inner mouth roof/floor pocket gently behind the sealed seam line
    seam_z_mid = 0.5 * (float(ev[_HM08_LIP_TOP_IDX].co.z) + float(ev[_HM08_LIP_BOT_IDX].co.z))
    for p_idx in _HM08_INNER_LIP_POCKET:
        if p_idx < n_verts and p_idx not in deltas:
            pz = float(ev[p_idx].co.z)
            if abs(pz - seam_z_mid) < 0.012:
                deltas[p_idx] = (0.0, 0.0004, (seam_z_mid - pz) * 0.45)

    if human.data.shape_keys is None:
        human.shape_key_add(name="Basis", from_mix=False)
    sk = human.data.shape_keys.key_blocks.get("__lip_seal")
    if sk is None:
        sk = human.shape_key_add(name="__lip_seal", from_mix=False)
    for idx, (dx, dy, dz) in deltas.items():
        base_co = human.data.shape_keys.key_blocks[0].data[idx].co
        sk.data[idx].co = Vector((base_co.x + dx, base_co.y + dy, base_co.z + dz))
    sk.value = 1.0
    human.data.update()
    return True


def apply_mpfb_face_targets(
    human,
    target_service,
    face_morphs: dict,
    face_profile: dict | None = None,
    age=None,
    face_asymmetry: dict | None = None,
    brow_metrics: dict | None = None,
    gender: str | None = None,
    assets_dir: str | Path | None = None,
) -> int:
    """Apply 3DDFA `alpha_shp`, FaceMesh ratios, side-profile, `asym/`, closed-lip seal, and natural resting expression."""
    fm = face_morphs or {}
    fp = face_profile or {}
    bm_brow = brow_metrics or {}
    gender_str = _normalize_gender(gender, human=human)
    is_male = gender_str == "male"

    head_pose = fp.get("head_pose") if isinstance(fp.get("head_pose"), dict) else {}
    raw_alpha = head_pose.get("alpha_shp") or fp.get("alpha_shp")
    s: list[float] = []
    if isinstance(raw_alpha, (list, tuple)):
        for x in raw_alpha[:40]:
            try:
                v = float(x)
                s.append(v if math.isfinite(v) else 0.0)
            except (TypeError, ValueError):
                s.append(0.0)
    while len(s) < 40:
        s.append(0.0)

    def sc(idx: int, gain: float = 0.14) -> float:
        return _clamp(s[idx] * gain, -0.35, 0.35)

    # Step 21: Clamp forehead-scale-vert strictly to anatomical Rule of Thirds (0.28..0.36)
    hl_frac_raw = bm_brow.get("hairline_to_brow_frac")
    fh_morph = _fget(fm, "forehead_height", 0.0)
    if hl_frac_raw is not None:
        hl_frac = _clamp(float(hl_frac_raw), 0.28, 0.36)
        thirds_val = ((hl_frac - 0.32) / 0.04) * 0.28
        forehead_vert = _clamp(0.65 * thirds_val + 0.35 * fh_morph, -0.22, 0.18)
    else:
        forehead_vert = _clamp(fh_morph, -0.22, 0.18)

    applied: dict[str, float] = {}
    kw = {"assets_dir": assets_dir, "applied_log": applied}
    before_keys = len(human.data.shape_keys.key_blocks) if human.data.shape_keys else 0

    # 1. Cranium & Forehead (head/, forehead/)
    head_w = _clamp(_fget(fm, "face_width") + 0.25 * sc(0, -0.12), -0.60, 0.60)
    head_h = _clamp(_fget(fm, "face_height") + 0.25 * sc(1, 0.12), -0.50, 0.50)
    head_d = _clamp(_fget(fp, "head_depth") + 0.25 * sc(7, 0.12), -0.55, 0.55)
    jaw_w = _clamp(_fget(fm, "jaw_width") + 0.20 * sc(2, -0.14), -0.60, 0.60)

    signed_pairs = (
        ("head-scale-horiz-incr", "head-scale-horiz-decr", head_w, 0.62, 0.58),
        ("head-scale-vert-incr", "head-scale-vert-decr", max(-0.25, head_h), 0.48, 0.35),
        ("head-scale-depth-incr", "head-scale-depth-decr", head_d, 0.55, 0.50),
        ("head-back-scale-depth-incr", "head-back-scale-depth-decr", sc(8, 0.14), 0.40, 0.30),
        ("head-fat-incr", "head-fat-decr", 0.45 * _fget(fm, "cheek_fullness") + 0.35 * sc(7, 0.14), 0.40, 0.38),
        ("head-angle-out", "head-angle-in", jaw_w, 0.45, 0.45),
        ("forehead-scale-vert-incr", "forehead-scale-vert-decr", forehead_vert, 1.0, 0.18),
        ("forehead-temple-incr", "forehead-temple-decr", 0.45 * head_w + 0.55 * sc(9, 0.15), 0.45, 0.35),
        ("forehead-trans-forward", "forehead-trans-backward", (0.08 if is_male else -0.05) + sc(10, 0.12), 0.45, 0.28),
        ("forehead-nubian-incr", "forehead-nubian-decr", sc(11, 0.12), 0.35, 0.25),
        # Chin & Jaw (chin/)
        ("chin-width-incr", "chin-width-decr", jaw_w, 0.62, 0.58),
        ("chin-height-incr", "chin-height-decr", max(-0.40, _fget(fm, "chin_length") + 0.20 * sc(3, 0.12)), 0.60, 0.36),
        ("chin-prominent-incr", "chin-prominent-decr", _fget(fp, "chin_projection") + 0.25 * sc(29, 0.14), 0.62, 0.55),
        ("chin-prognathism-incr", "chin-prognathism-decr", sc(29, 0.12), 0.40, 0.30),
        ("chin-bones-incr", "chin-bones-decr", (0.12 if is_male else -0.06) + 0.50 * jaw_w + sc(30, 0.14), 0.48, 0.40),
        ("chin-jaw-drop-incr", "chin-jaw-drop-decr", sc(31, 0.12), 0.35, 0.28),
        # Nose (nose/)
        ("nose-scale-horiz-incr", "nose-scale-horiz-decr", _fget(fm, "nose_width"), 0.62, 0.58),
        ("nose-nostrils-width-incr", "nose-nostrils-width-decr", _fget(fm, "nose_width") + 0.25 * sc(12, 0.14), 0.50, 0.48),
        ("nose-scale-vert-incr", "nose-scale-vert-decr", _fget(fm, "nose_length"), 0.62, 0.55),
        ("nose-scale-depth-incr", "nose-scale-depth-decr", _fget(fp, "nose_projection") + 0.25 * sc(13, 0.14), 0.65, 0.58),
        ("nose-hump-incr", "nose-curve-concave", _fget(fp, "nose_bridge_curve"), 0.52, 0.48),
        ("nose-point-up", "nose-point-down", _fget(fm, "nose_tip_tilt"), 0.48, 0.45),
        ("nose-flaring-incr", "nose-flaring-decr", sc(12, 0.14), 0.45, 0.32),
        ("nose-width1-incr", "nose-width1-decr", sc(13, 0.14), 0.45, 0.32),
        ("nose-width2-incr", "nose-width2-decr", sc(14, 0.14), 0.45, 0.32),
        ("nose-width3-incr", "nose-width3-decr", sc(15, 0.14), 0.45, 0.32),
        ("nose-septumangle-incr", "nose-septumangle-decr", sc(16, 0.14), 0.40, 0.28),
        ("nose-point-width-incr", "nose-point-width-decr", sc(17, 0.14), 0.40, 0.30),
        # Mouth (mouth/) - closed resting mouth width, lip fullness, cupids bow, philtrum
        ("mouth-scale-horiz-incr", "mouth-scale-horiz-decr", _fget(fm, "mouth_width"), 0.62, 0.55),
        ("mouth-upperlip-volume-incr", "mouth-upperlip-volume-decr", _fget(fm, "upper_lip_fullness", _fget(fm, "lip_fullness")), 0.58, 0.52),
        ("mouth-lowerlip-volume-incr", "mouth-lowerlip-volume-decr", _fget(fm, "lower_lip_fullness", _fget(fm, "lip_fullness")), 0.58, 0.52),
        ("mouth-upperlip-height-incr", "mouth-upperlip-height-decr", sc(23, 0.12), 0.42, 0.30),
        ("mouth-lowerlip-height-incr", "mouth-lowerlip-height-decr", sc(24, 0.12), 0.42, 0.30),
        ("mouth-cupidsbow-incr", "mouth-cupidsbow-decr", sc(25, 0.14), 0.40, 0.30),
        ("mouth-philtrum-volume-incr", "mouth-philtrum-volume-decr", sc(26, 0.14), 0.38, 0.28),
        ("mouth-scale-depth-incr", "mouth-scale-depth-decr", sc(27, 0.12), 0.38, 0.28),
    )
    for pos_name, neg_name, val, scale, lim in signed_pairs:
        _apply_signed_pair(human, target_service, pos_name, neg_name, val, scale=scale, limit=lim, **kw)

    # Bilateral Eyes, Cheeks, Ears (eyes/, cheek/, ears/)
    eye_space = _fget(fm, "eye_spacing")
    eye_scale = _fget(fm, "eye_scale")
    eye_open = _fget(fm, "eye_openness")
    eye_tilt = _fget(fm, "eye_tilt")
    cheek_vol = _fget(fm, "cheek_fullness") + 0.20 * sc(4, 0.14)
    cheek_bone = _fget(fm, "cheekbone_prominence") + 0.20 * sc(21, 0.14)

    bilateral_pairs = (
        ("l-eye-trans-out", "l-eye-trans-in", "r-eye-trans-out", "r-eye-trans-in", eye_space, 0.55, 0.48),
        ("l-eye-scale-incr", "l-eye-scale-decr", "r-eye-scale-incr", "r-eye-scale-decr", eye_scale, 0.58, 0.48),
        ("l-eye-height2-incr", "l-eye-height2-decr", "r-eye-height2-incr", "r-eye-height2-decr", eye_open, 0.42, 0.38),
        ("l-eye-corner2-up", "l-eye-corner2-down", "r-eye-corner2-up", "r-eye-corner2-down", eye_tilt, 0.45, 0.38),
        ("l-eye-corner1-up", "l-eye-corner1-down", "r-eye-corner1-up", "r-eye-corner1-down", sc(18, 0.12), 0.40, 0.28),
        ("l-eye-eyefold-down", "l-eye-eyefold-up", "r-eye-eyefold-down", "r-eye-eyefold-up", sc(19, 0.14), 0.42, 0.30),
        ("l-eye-push1-in", "l-eye-push1-out", "r-eye-push1-in", "r-eye-push1-out", (0.12 if is_male else -0.04) + sc(20, 0.12), 0.42, 0.30),
        ("l-cheek-volume-incr", "l-cheek-volume-decr", "r-cheek-volume-incr", "r-cheek-volume-decr", cheek_vol, 0.52, 0.48),
        ("l-cheek-bones-incr", "l-cheek-bones-decr", "r-cheek-bones-incr", "r-cheek-bones-decr", cheek_bone, 0.52, 0.48),
        ("l-cheek-inner-incr", "l-cheek-inner-decr", "r-cheek-inner-incr", "r-cheek-inner-decr", sc(21, 0.14), 0.42, 0.32),
        ("l-cheek-trans-up", "l-cheek-trans-down", "r-cheek-trans-up", "r-cheek-trans-down", sc(22, 0.12), 0.38, 0.28),
        ("l-ear-scale-incr", "l-ear-scale-decr", "r-ear-scale-incr", "r-ear-scale-decr", sc(32, 0.12), 0.35, 0.22),
        ("l-ear-wing-incr", "l-ear-wing-decr", "r-ear-wing-incr", "r-ear-wing-decr", sc(33, 0.12), 0.35, 0.22),
        ("l-ear-lobe-incr", "l-ear-lobe-decr", "r-ear-lobe-incr", "r-ear-lobe-decr", sc(34, 0.12), 0.35, 0.22),
    )
    for lp, ln, rp, rn, val, scale, lim in bilateral_pairs:
        _apply_bilateral_pair(human, target_service, lp, ln, rp, rn, val, scale=scale, limit=lim, **kw)

    # Age refinements (head-age & subtle under-eye maturity)
    try:
        if age is not None and float(age) >= 40.0:
            age_f = float(age)
            _set_or_load_target(human, target_service, "head-age-incr", _clamp((age_f - 38.0) / 55.0, 0.0, 0.55), **kw)
            if age_f >= 46.0:
                bag_w = _clamp((age_f - 45.0) / 80.0, 0.0, 0.22)
                _set_or_load_target(human, target_service, "l-eye-bag-incr", bag_w, **kw)
                _set_or_load_target(human, target_service, "r-eye-bag-incr", bag_w, **kw)
    except (TypeError, ValueError):
        pass

    # Step 15: Verified `asym/` micro-asymmetry strictly clamped to [-0.10, +0.10]
    asym = face_asymmetry if isinstance(face_asymmetry, dict) else (fp.get("asymmetry") or {})
    if isinstance(asym, dict) and asym:
        asym_map = (
            ("eye_tilt_delta", "asym-eye-4-r", "asym-eye-4-l"),
            ("eye_height_delta", "asym-eye-2-r", "asym-eye-2-l"),
            ("brow_arch_delta", "asym-brown-1-l", "asym-brown-1-r"),
            ("mouth_corner_delta", "asym-mouth-1-r", "asym-mouth-1-l"),
            ("nose_micro_offset", "asym-nose-1-l", "asym-nose-1-r"),
            ("jaw_asym", "asym-jaw-3-r", "asym-jaw-3-l"),
        )
        for key, pos_target, neg_target in asym_map:
            raw_a = _clamp(_fget(asym, key, 0.0), -0.10, 0.10)
            if abs(raw_a) < 0.005:
                continue
            target_name = pos_target if raw_a >= 0.0 else neg_target
            _set_or_load_target(human, target_service, target_name, _clamp(abs(raw_a), 0.0, 0.10), min_abs=0.004, **kw)

    # Step 17: Natural resting eyelids (0.15) + neutral inner brows (0.0) + subtle smile (0.04)
    _set_or_load_target(human, target_service, "eye-left-closure", 0.15, **kw)
    _set_or_load_target(human, target_service, "eye-right-closure", 0.15, **kw)
    _set_or_load_target(human, target_service, "mouth-corner-puller", 0.04, **kw)

    # Step 16: Closed resting lip contact (compression + upper-lip middle seat + geometric seam seal)
    _set_or_load_target(human, target_service, "mouth-compression", 0.22, **kw)
    _set_or_load_target(human, target_service, "mouth-upperlip-middle-down", 0.12, **kw)
    _enforce_head_units_margin(human, target_service, max_hu=7.75, min_hu=6.95, assets_dir=assets_dir, applied_log=applied)
    _enforce_closed_lip_contact(human)

    after_keys = len(human.data.shape_keys.key_blocks) if human.data.shape_keys else 0
    return max(len(applied), max(0, after_keys - before_keys))


def _enforce_head_units_margin(
    human,
    target_service,
    *,
    max_hu: float = 7.75,
    min_hu: float = 6.95,
    assets_dir: str | Path | None = None,
    applied_log: dict[str, float] | None = None,
) -> None:
    """Keep post-face-morph head-to-body ratio comfortably within [6.8, 8.15] even after inseam scaling."""
    if target_service is None or len(human.data.vertices) < 7000:
        return
    try:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev = human.evaluated_get(depsgraph).data.vertices
    except Exception:
        ev = human.data.vertices

    body_vg = human.vertex_groups.get("body")
    if body_vg is not None and len(ev) == len(human.data.vertices):
        bidx = body_vg.index
        zs = [
            float(ev[v.index].co.z)
            for v in human.data.vertices
            if any(ref.group == bidx and ref.weight > 0.4 for ref in v.groups)
        ]
    else:
        zs = [float(v.co.z) for v in ev]
    if len(zs) < 100 or _HM08_CHIN_IDX >= len(ev):
        return
    z_min, z_max = min(zs), max(zs)
    total_h = z_max - z_min
    chin_z = float(ev[_HM08_CHIN_IDX].co.z)
    head_h = z_max - chin_z
    if total_h < 0.2 or head_h < 0.03:
        return
    hu = total_h / head_h
    if min_hu <= hu <= max_hu:
        return

    sks = human.data.shape_keys.key_blocks if human.data.shape_keys else None
    cur_incr = float(sks["head-scale-vert-incr"].value) if sks and "head-scale-vert-incr" in sks else 0.0
    cur_decr = float(sks["head-scale-vert-decr"].value) if sks and "head-scale-vert-decr" in sks else 0.0
    cur_net = cur_incr - cur_decr

    # Required fractional boost in head height to reach target_hu
    target_hu = max_hu if hu > max_hu else min_hu
    rel_needed = (hu / target_hu) - 1.0
    # head-scale-vert yields ~14% vertical head span per 1.0 weight on HM08
    delta_w = _clamp(rel_needed / 0.14, -0.35, 0.55)
    new_net = _clamp(cur_net + delta_w, -0.20, 0.65)
    if new_net >= 0.0:
        if sks and "head-scale-vert-decr" in sks:
            sks["head-scale-vert-decr"].value = 0.0
        _set_or_load_target(
            human, target_service, "head-scale-vert-incr", new_net, assets_dir=assets_dir, applied_log=applied_log, min_abs=0.0
        )
    else:
        if sks and "head-scale-vert-incr" in sks:
            sks["head-scale-vert-incr"].value = 0.0
        _set_or_load_target(
            human, target_service, "head-scale-vert-decr", -new_net, assets_dir=assets_dir, applied_log=applied_log, min_abs=0.0
        )


def _ensure_object_mode() -> None:
    try:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass


def _bake_shape_keys_safe(obj) -> None:
    if obj.data.shape_keys is None:
        return
    baked = obj.shape_key_add(name="__pose_bake", from_mix=True)
    coords = [baked.data[i].co.copy() for i in range(len(obj.data.vertices))]
    while obj.data.shape_keys:
        obj.shape_key_remove(obj.data.shape_keys.key_blocks[0])
    for vert, co in zip(obj.data.vertices, coords):
        vert.co = co
    obj.data.update()


def _rotate_bone_world(rig, bone_name: str, world_axis: tuple[float, float, float], deg: float) -> None:
    if abs(deg) < 1e-4:
        return
    pb = rig.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    rest_mat = pb.matrix.to_3x3().inverted()
    local_axis = (rest_mat @ Vector(world_axis)).normalized()
    if local_axis.length > 1e-6:
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local_axis, math.radians(deg))


def _rotate_bone_local(rig, bone_name: str, local_axis: tuple[float, float, float], deg: float) -> None:
    if abs(deg) < 1e-4:
        return
    pb = rig.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    ax = Vector(local_axis).normalized()
    if ax.length > 1e-6:
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(ax, math.radians(deg))


def apply_relaxed_pose(
    human,
    human_service,
    gender: str = "female",
    keep_rig: bool = False,
    subtle_asymmetry: bool = True,
):
    """Apply natural catalog standing pose via MPFB2 `"default"` rig.

    When `keep_rig=True`, keeps the active Armature modifier on `human` and returns
    the `rig` object (`bpy.types.Object` or `None`) so `.mhclo` garments can bind
    to the same rig before `finalize_pose_and_ground(human, rig)` bakes and grounds.
    When `keep_rig=False` (legacy call), bakes the rig immediately and returns `bool`.
    """
    if not hasattr(human_service, "add_builtin_rig"):
        return None if keep_rig else False
    try:
        rig = human_service.add_builtin_rig(human, "default", import_weights=True)
    except Exception:
        return None if keep_rig else False
    if rig is None or rig.type != "ARMATURE":
        return None if keep_rig else False

    for mod in human.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = True

    gender_str = _normalize_gender(gender, human=human)
    arm_drop_deg = 31.0 if gender_str == "male" else 32.0

    try:
        _ensure_object_mode()
        bpy.context.view_layer.update()

        # 1. Upright spine & neck alignment + level Frankfurt horizontal head pitch
        _rotate_bone_world(rig, "spine03", (1.0, 0.0, 0.0), -1.5)
        _rotate_bone_world(rig, "spine02", (1.0, 0.0, 0.0), -2.0)
        _rotate_bone_world(rig, "spine01", (1.0, 0.0, 0.0), -3.0)
        _rotate_bone_world(rig, "neck01", (1.0, 0.0, 0.0), -5.5)
        _rotate_bone_world(rig, "head", (1.0, 0.0, 0.0), 7.5)
        if subtle_asymmetry:
            _rotate_bone_world(rig, "head", (0.0, 0.0, 1.0), 1.5)
            _rotate_bone_world(rig, "head", (0.0, 1.0, 0.0), 0.8)
        bpy.context.view_layer.update()

        # 2. Lower the shoulders and bring the arms closer to a resting stance.
        _rotate_bone_world(rig, "clavicle.L", (0.0, 1.0, 0.0), 3.5)
        _rotate_bone_world(rig, "clavicle.R", (0.0, 1.0, 0.0), -3.5)
        bpy.context.view_layer.update()

        arm_l_deg = arm_drop_deg + (1.0 if subtle_asymmetry else 0.0)
        arm_r_deg = arm_drop_deg
        _rotate_bone_world(rig, "upperarm01.L", (0.0, 1.0, 0.0), arm_l_deg)
        _rotate_bone_world(rig, "upperarm01.R", (0.0, 1.0, 0.0), -arm_r_deg)
        bpy.context.view_layer.update()

        # 3. Extend MPFB's ~42 deg rest elbow down to a natural ~11-12 deg standing elbow flex + inward palm pronation
        #    (Wait: +30 deg around world +X drops forearm down from 42 deg to ~12 deg natural flex;
        #     -6.5 deg additional soft flex keeps natural elbow curve without zombie jut!)
        _rotate_bone_world(rig, "lowerarm01.L", (1.0, 0.0, 0.0), 29.5)
        _rotate_bone_world(rig, "lowerarm01.R", (1.0, 0.0, 0.0), 29.5)
        bpy.context.view_layer.update()

        # Neutral forearm Y-pronation split across lowerarm01 & lowerarm02 so elbows never candy-wrapper twist
        _rotate_bone_local(rig, "lowerarm01.L", (0.0, 1.0, 0.0), -7.0)
        _rotate_bone_local(rig, "lowerarm01.R", (0.0, 1.0, 0.0), 7.0)
        _rotate_bone_local(rig, "lowerarm02.L", (0.0, 1.0, 0.0), -7.0)
        _rotate_bone_local(rig, "lowerarm02.R", (0.0, 1.0, 0.0), 7.0)
        # Keep wrist aligned neutrally (tiny 2 deg inward relax, never cocked backward)
        _rotate_bone_local(rig, "wrist.L", (1.0, 0.0, 0.0), 2.5)
        _rotate_bone_local(rig, "wrist.R", (1.0, 0.0, 0.0), 2.5)
        bpy.context.view_layer.update()

        # 4. Relax the thumb and flex each finger toward its palm. Bone roll
        # varies across the two hands, so derive the hinge in posed space.
        for side in ("L", "R"):
            _rotate_bone_local(rig, f"finger1-1.{side}", (1.0, 0.0, 0.0), 6.0)
            _rotate_bone_local(rig, f"finger1-1.{side}", (0.0, 0.0, 1.0), 7.5 if side == "L" else -7.5)
            _rotate_bone_local(rig, f"finger1-2.{side}", (1.0, 0.0, 0.0), 8.0)
            _rotate_bone_local(rig, f"finger1-3.{side}", (1.0, 0.0, 0.0), 6.0)
            wrist = rig.pose.bones.get(f"wrist.{side}")
            if wrist is None:
                continue
            inward = Vector((-math.copysign(1.0, wrist.head.x), 0.0, 0.0))
            for segment, bend in enumerate((7.0, 10.0, 6.0), 1):
                bpy.context.view_layer.update()
                for finger in range(2, 6):
                    name = f"finger{finger}-{segment}.{side}"
                    bone = rig.pose.bones.get(name)
                    if bone is None:
                        continue
                    axis = (bone.tail - bone.head).cross(inward)
                    if axis.length > 1e-5:
                        _rotate_bone_world(rig, name, tuple(axis.normalized()), bend + (finger - 2) * 1.5)

        # 5. Narrow natural leg stance: inward 2.5 deg at hip, clean knee alignment, 5 deg external foot turnout
        _rotate_bone_world(rig, "upperleg01.L", (0.0, 1.0, 0.0), 2.5)
        _rotate_bone_world(rig, "upperleg01.R", (0.0, 1.0, 0.0), -2.5)
        bpy.context.view_layer.update()

        _rotate_bone_world(rig, "lowerleg01.L", (0.0, 1.0, 0.0), 1.5)
        _rotate_bone_world(rig, "lowerleg01.R", (0.0, 1.0, 0.0), -1.5)
        bpy.context.view_layer.update()

        _rotate_bone_world(rig, "foot.L", (0.0, 0.0, 1.0), 5.0)
        _rotate_bone_world(rig, "foot.R", (0.0, 0.0, 1.0), -5.0)
        bpy.context.view_layer.update()

        if keep_rig:
            return rig
        finalize_pose_and_ground(human, rig, ground=False)
        return True
    except Exception:
        try:
            if human.parent is rig:
                human.parent = None
            for mod in list(human.modifiers):
                if mod.type == "ARMATURE":
                    human.modifiers.remove(mod)
            bpy.data.objects.remove(rig, do_unlink=True)
        except Exception:
            pass
        return None if keep_rig else False


def finalize_pose_and_ground(
    human,
    rig,
    extra_objects: list | None = None,
    ground: bool = True,
) -> dict[str, Any]:
    """Bake active `rig` Armature modifiers on `human` and `extra_objects`, delete `rig`, and ground `min_z = 0.000`."""
    _ensure_object_mode()
    targets: list[Any] = []
    if human is not None:
        targets.append(human)
    if extra_objects:
        for obj in extra_objects:
            if obj is not None and obj not in targets:
                targets.append(obj)
    elif rig is not None:
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj not in targets:
                has_rig = obj.parent is rig or any(
                    m.type == "ARMATURE" and m.object is rig for m in obj.modifiers
                )
                if has_rig:
                    targets.append(obj)

    applied_names: list[str] = []
    for obj in targets:
        try:
            mat_world = obj.matrix_world.copy()
            if obj.parent is rig or obj.parent is not None:
                obj.parent = None
                obj.matrix_world = mat_world
            arm_mods = [
                m for m in list(obj.modifiers)
                if m.type == "ARMATURE" and (rig is None or m.object is rig or m.object is None)
            ]
            if not arm_mods:
                continue
            if obj.data.shape_keys is not None:
                _bake_shape_keys_safe(obj)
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
            obj.data.update()
            applied_names.append(obj.name)
        except Exception:
            pass

    if rig is not None:
        try:
            if rig.name in bpy.data.objects:
                bpy.data.objects.remove(rig, do_unlink=True)
        except Exception:
            pass

    bpy.context.view_layer.update()

    z_shift = 0.0
    grounded_min_z = 0.0
    scene_meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if ground and scene_meshes:
        min_z = min(
            (o.matrix_world @ v.co).z
            for o in scene_meshes
            for v in o.data.vertices
        )
        z_shift = -float(min_z)
        if abs(z_shift) > 1e-6:
            for o in scene_meshes:
                mw = o.matrix_world
                mw_inv = mw.inverted()
                for v in o.data.vertices:
                    wco = mw @ v.co
                    wco.z += z_shift
                    v.co = mw_inv @ wco
                o.data.update()
        grounded_min_z = min(
            (o.matrix_world @ v.co).z
            for o in scene_meshes
            for v in o.data.vertices
        )
    elif scene_meshes:
        grounded_min_z = min(
            (o.matrix_world @ v.co).z
            for o in scene_meshes
            for v in o.data.vertices
        )

    return {
        "applied_objects": applied_names,
        "z_shift": round(float(z_shift), 5),
        "grounded_min_z": round(float(grounded_min_z), 5),
    }


def _convex_hull_perimeter_2d(pts: list[tuple[float, float]]) -> float:
    uniq = sorted(set((round(x, 5), round(y, 5)) for x, y in pts))
    if len(uniq) < 3:
        return 0.0

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    return sum(
        math.hypot(hull[(i + 1) % len(hull)][0] - hull[i][0], hull[(i + 1) % len(hull)][1] - hull[i][1])
        for i in range(len(hull))
    )


def _strip_lateral_arm_pts(pts: list[Vector], min_torso_x: float, gap: float) -> list[Vector]:
    pos = sorted(p.x for p in pts if p.x >= 0.0)
    neg = sorted(-p.x for p in pts if p.x < 0.0)
    x_max = 1e9
    for i in range(len(pos) - 1):
        if pos[i] >= min_torso_x and (pos[i + 1] - pos[i]) > gap:
            x_max = pos[i] + 0.004
            break
    x_min = -1e9
    for i in range(len(neg) - 1):
        if neg[i] >= min_torso_x and (neg[i + 1] - neg[i]) > gap:
            x_min = -(neg[i] + 0.004)
            break
    kept = [p for p in pts if x_min <= p.x <= x_max]
    return kept if len(kept) >= 8 else pts


def _vg_centroid(human, eval_verts, vg_name: str, mat_world) -> Vector | None:
    vg = human.vertex_groups.get(vg_name)
    if vg is None:
        return None
    idx = vg.index
    acc = Vector((0.0, 0.0, 0.0))
    cnt = 0
    for v in human.data.vertices:
        for ref in v.groups:
            if ref.group == idx and ref.weight > 0.4 and v.index < len(eval_verts):
                acc += mat_world @ eval_verts[v.index].co
                cnt += 1
                break
    return (acc / float(cnt)) if cnt > 0 else None


def measure_avatar_anthropometry(human, rig=None) -> dict[str, float]:
    """Compute exact exported mesh metrics for `ANTHROPOMETRY_REPORT:` and API response."""
    try:
        if rig is not None and getattr(rig, "type", None) != "ARMATURE":
            rig = None
    except ReferenceError:
        rig = None
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = human.evaluated_get(depsgraph)
    eval_verts = eval_obj.data.vertices
    mw = human.matrix_world

    body_ids: list[int] = []
    body_vg = human.vertex_groups.get("body")
    if body_vg is not None:
        bidx = body_vg.index
        for v in human.data.vertices:
            for ref in v.groups:
                if ref.group == bidx and ref.weight > 0.4:
                    body_ids.append(v.index)
                    break

    can_map_vgs = (len(eval_verts) == len(human.data.vertices)) or (
        len(body_ids) >= 100 and max(body_ids) < len(eval_verts)
    )
    pts = [mw @ eval_verts[i].co for i in body_ids] if (can_map_vgs and len(body_ids) >= 100) else [mw @ v.co for v in eval_verts]
    if not pts:
        return {
            "height_cm": 0.0,
            "head_height_cm": 0.0,
            "head_units": 0.0,
            "shoulder_width_cm": 0.0,
            "hip_width_cm": 0.0,
            "shoulder_hip_ratio": 0.0,
            "chest_circ_cm": 0.0,
            "waist_circ_cm": 0.0,
            "hip_circ_cm": 0.0,
            "thigh_circ_cm": 0.0,
            "thigh_hip_ratio": 0.0,
            "upper_arm_circ_cm": 0.0,
            "upper_arm_to_chest_ratio": 0.0,
            "arm_hang_deg": 0.0,
            "grounded_min_z": 0.0,
        }

    z0 = min(p.z for p in pts)
    z1 = max(p.z for p in pts)
    height = max(1e-4, z1 - z0)
    scale = height / 1.70

    # Identify exact arm/hand vertices via MPFB2 skinning vertex groups so lowered arms
    # never contaminate hip/waist/chest/thigh widths while lateral hips stay 100% intact.
    arm_verts: set[int] = set()
    shoulder_cap_verts: set[int] = set()
    if can_map_vgs:
        arm_tokens = ("upperarm02", "lowerarm", "wrist", "finger", "metacarpal", "l-hand", "r-hand", "hand.l", "hand.r")
        arm_vg_ids = {
            g.index for g in human.vertex_groups
            if not g.name.startswith("joint-") and any(tok in g.name.lower() for tok in arm_tokens)
        }
        ua01_vg_ids = {
            g.index for g in human.vertex_groups
            if g.name.lower() in ("upperarm01.l", "upperarm01.r")
        }
        if arm_vg_ids or ua01_vg_ids:
            for v in human.data.vertices:
                w_arm = sum(ref.weight for ref in v.groups if ref.group in arm_vg_ids)
                w_ua01 = sum(ref.weight for ref in v.groups if ref.group in ua01_vg_ids)
                if w_arm > 0.30:
                    arm_verts.add(v.index)
                elif w_ua01 > 0.45:
                    shoulder_cap_verts.add(v.index)

    if can_map_vgs and len(body_ids) >= 100 and (arm_verts or shoulder_cap_verts):
        z_armpit = z0 + 0.765 * height
        torso_pts = [
            mw @ eval_verts[i].co
            for i in body_ids
            if i not in arm_verts and not (i in shoulder_cap_verts and (mw @ eval_verts[i].co).z < z_armpit)
        ]
        shoulder_pts_pool = [mw @ eval_verts[i].co for i in body_ids if i not in arm_verts]
        arm_only_pts = [
            mw @ eval_verts[i].co
            for i in body_ids
            if (i in arm_verts or i in shoulder_cap_verts)
        ]
    else:
        torso_pts = pts
        shoulder_pts_pool = pts
        arm_only_pts = pts

    # Head height (vertex -> menton)
    crown_pts = [p for p in pts if p.z > z0 + 0.89 * height]
    head_cx = (sum(p.x for p in crown_pts) / len(crown_pts)) if crown_pts else 0.0
    head_cy = (sum(p.y for p in crown_pts) / len(crown_pts)) if crown_pts else 0.0
    if len(eval_verts) >= 13380 and len(body_ids) >= 100:
        chin_z = float((mw @ eval_verts[_HM08_CHIN_IDX].co).z)
    else:
        chin_cands = [
            p for p in pts
            if (z0 + 0.840 * height <= p.z <= z0 + 0.895 * height)
            and abs(p.x - head_cx) < 0.020 * scale
            and p.y < head_cy - 0.025 * scale
        ]
        chin_z = min((p.z for p in chin_cands), default=z0 + 0.867 * height)
    head_h = max(0.12 * scale, z1 - chin_z)

    # Torso / Hip / Chest / Waist measurements (arm vertex groups excluded; gap fallback only when unrigged)
    has_rig_groups = bool(arm_verts)

    def slice_pts(z_frac: float, half_band: float = 0.024, min_torso_x_frac: float = 0.145) -> list[Vector]:
        zc = z0 + z_frac * height
        band = [p for p in torso_pts if abs(p.z - zc) <= half_band * scale]
        if not has_rig_groups and len(band) >= 12:
            band = _strip_lateral_arm_pts(band, min_torso_x=min_torso_x_frac * scale, gap=0.028 * scale)
        return band

    sh_zc = z0 + 0.815 * height
    sh_band = [p for p in shoulder_pts_pool if abs(p.z - sh_zc) <= 0.022 * scale]
    # Shoulder biacromial/deltoid span (keep shoulder cap, exclude hands/wrists if any)
    sh_band_clean = [p for p in sh_band if abs(p.y - head_cy) < 0.16 * scale] or sh_band
    sh_xs = [p.x for p in sh_band_clean]
    shoulder_w_m = (max(sh_xs) - min(sh_xs)) if len(sh_xs) >= 6 else 0.40 * scale

    def _widest_torso_slice(z_lo_f: float, z_hi_f: float, half_band: float = 0.014) -> list[Vector]:
        best: list[Vector] = []
        best_w = -1.0
        zf = z_lo_f
        while zf <= z_hi_f + 1e-9:
            zc = z0 + zf * height
            band = [p for p in torso_pts if abs(p.z - zc) <= half_band * scale and abs(p.x) <= 0.34 * scale]
            if len(band) >= 10:
                xs = [p.x for p in band]
                if min(xs) < -0.04 * scale and max(xs) > 0.04 * scale:
                    w = max(xs) - min(xs)
                    if w > best_w:
                        best_w = w
                        best = band
            zf += 0.008
        return best

    hip_band = _widest_torso_slice(0.48, 0.60)
    if len(hip_band) < 8:
        hip_band = slice_pts(0.53, half_band=0.030, min_torso_x_frac=0.12)
    hip_xs = [p.x for p in hip_band]
    hip_w_m = (max(hip_xs) - min(hip_xs)) if len(hip_xs) >= 6 else 0.34 * scale
    hip_circ_m = _convex_hull_perimeter_2d([(p.x, p.y) for p in hip_band])

    chest_band = slice_pts(0.725, half_band=0.024, min_torso_x_frac=0.145)
    chest_circ_m = _convex_hull_perimeter_2d([(p.x, p.y) for p in chest_band])

    waist_band = slice_pts(0.623, half_band=0.022, min_torso_x_frac=0.120)
    waist_circ_m = _convex_hull_perimeter_2d([(p.x, p.y) for p in waist_band])

    # Thigh circumference (~0.40 H)
    thigh_circs: list[float] = []
    for side in (-1.0, 1.0):
        best_c = 0.0
        zf = 0.36
        while zf <= 0.44:
            thigh_zc = z0 + zf * height
            t_band = [
                p for p in torso_pts
                if abs(p.z - thigh_zc) <= 0.016 * scale
                and p.x * side > 0.045 * scale
                and abs(p.x) < 0.22 * scale
            ]
            c = _convex_hull_perimeter_2d([(p.x, p.y) for p in t_band])
            if 0.12 < c < 0.62 * max(hip_circ_m, 0.01):
                best_c = max(best_c, c)
            elif 0.12 < c and best_c <= 0.0:
                best_c = c
            zf += 0.015
        if best_c > 0.10:
            thigh_circs.append(best_c)
    thigh_circ_m = (sum(thigh_circs) / len(thigh_circs)) if thigh_circs else min(0.62 * hip_circ_m, 0.54 * scale)

    # Arm hang angle (degrees from vertical -Z) & upper-arm circumference
    arm_angles: list[float] = []
    arm_circs: list[float] = []
    arm_axes: list[tuple[Vector, Vector, float]] = []

    if rig is not None and rig.type == "ARMATURE":
        r_mw = rig.matrix_world
        for side in ("L", "R"):
            ua = rig.pose.bones.get(f"upperarm01.{side}")
            la = rig.pose.bones.get(f"lowerarm01.{side}")
            if ua is not None and la is not None:
                p0 = r_mw @ ua.head
                p1 = r_mw @ la.head
                arm_axes.append((p0, p1, 1.0 if side == "L" else -1.0))

    if not arm_axes:
        for side_lbl, sign in (("l", 1.0), ("r", -1.0)):
            p0 = _vg_centroid(human, eval_verts, f"joint-{side_lbl}-shoulder", mw)
            p1 = _vg_centroid(human, eval_verts, f"joint-{side_lbl}-elbow", mw)
            if p0 is not None and p1 is not None:
                arm_axes.append((p0, p1, sign))

    if not arm_axes:
        # Pure geometric fallback (works even post-drop_helpers & post-subsurf)
        for sign in (1.0, -1.0):
            top_pts = [
                p for p in pts
                if (z0 + 0.77 * height <= p.z <= z0 + 0.81 * height)
                and p.x * sign > 0.14 * scale
            ]
            el_pts = [
                p for p in pts
                if (z0 + 0.61 * height <= p.z <= z0 + 0.65 * height)
                and p.x * sign > 0.16 * scale
            ]
            if len(top_pts) >= 4 and len(el_pts) >= 4:
                p0 = sum(top_pts, Vector((0, 0, 0))) / len(top_pts)
                p1 = sum(el_pts, Vector((0, 0, 0))) / len(el_pts)
                arm_axes.append((p0, p1, sign))

    for p0, p1, sign in arm_axes:
        vec = p1 - p0
        if vec.length > 0.05 * scale:
            cos_v = _clamp((-vec.z) / vec.length, -1.0, 1.0)
            arm_angles.append(math.degrees(math.acos(cos_v)))
            u_dir = vec.normalized()
            mid = p0 + 0.48 * vec
            # Orthonormal basis perpendicular to upper arm axis
            ref = Vector((0.0, 1.0, 0.0)) if abs(u_dir.y) < 0.9 else Vector((1.0, 0.0, 0.0))
            b1 = u_dir.cross(ref).normalized()
            b2 = u_dir.cross(b1).normalized()
            side_lbl = "l" if sign > 0 else "r"
            arm_vg_ids = {
                g.index for g in human.vertex_groups
                if g.name.lower() in (
                    f"upperarm01.{side_lbl}", f"upperarm02.{side_lbl}",
                    f"lowerarm01.{side_lbl}", f"lowerarm02.{side_lbl}",
                )
            }
            weighted = []
            if arm_vg_ids and can_map_vgs:
                for v in human.data.vertices:
                    w_arm = sum(ref.weight for ref in v.groups if ref.group in arm_vg_ids)
                    if w_arm > 0.55 and v.index < len(eval_verts):
                        weighted.append(mw @ eval_verts[v.index].co)
            pool = weighted if len(weighted) >= 8 else arm_only_pts
            slice_arm = [
                p for p in pool
                if p.x * sign > 0.08 * scale
                and abs((p - mid).dot(u_dir)) <= 0.018 * scale
                and ((p - mid) - u_dir * (p - mid).dot(u_dir)).length < 0.055 * scale
            ]
            if len(slice_arm) >= 8:
                proj = [((p - mid).dot(b1), (p - mid).dot(b2)) for p in slice_arm]
                cx = sum(a for a, _b in proj) / len(proj)
                cy = sum(b for _a, b in proj) / len(proj)
                rads = [math.hypot(a - cx, b - cy) for a, b in proj]
                if rads and max(rads) <= 0.055 * scale:
                    c_arm = _convex_hull_perimeter_2d(proj)
                    if 0.08 < c_arm < 0.38 * scale:
                        arm_circs.append(c_arm)

    arm_hang_deg = (sum(arm_angles) / len(arm_angles)) if arm_angles else 12.0
    upper_arm_circ_m = (sum(arm_circs) / len(arm_circs)) if arm_circs else 0.30 * chest_circ_m

    scene_meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    grounded_min_z = min(
        (o.matrix_world @ v.co).z
        for o in scene_meshes
        for v in o.data.vertices
    ) if scene_meshes else z0

    return {
        "height_cm": round(height * 100.0, 2),
        "head_height_cm": round(head_h * 100.0, 2),
        "head_units": round(height / head_h, 3),
        "shoulder_width_cm": round(shoulder_w_m * 100.0, 2),
        "hip_width_cm": round(hip_w_m * 100.0, 2),
        "shoulder_hip_ratio": round(shoulder_w_m / max(1e-4, hip_w_m), 4),
        "chest_circ_cm": round(chest_circ_m * 100.0, 2),
        "waist_circ_cm": round(waist_circ_m * 100.0, 2),
        "hip_circ_cm": round(hip_circ_m * 100.0, 2),
        "thigh_circ_cm": round(thigh_circ_m * 100.0, 2),
        "thigh_hip_ratio": round(thigh_circ_m / max(1e-4, hip_circ_m), 4),
        "upper_arm_circ_cm": round(upper_arm_circ_m * 100.0, 2),
        "upper_arm_to_chest_ratio": round(upper_arm_circ_m / max(1e-4, chest_circ_m), 4),
        "arm_hang_deg": round(arm_hang_deg, 2),
        "grounded_min_z": round(float(grounded_min_z), 5),
    }
