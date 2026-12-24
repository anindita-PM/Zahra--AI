import asyncio
import gc
import json
import math
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware

from app.anthropometry import compute_coupled_proportions
from app.auth import verify_internal_token
from app.blender_runner import (
    MAX_CONCURRENT_BLENDER_JOBS,
    check_blender_version,
    run_blender_job,
)
from app.config import settings
from app.s3_client import download_glb_from_s3, upload_glb_to_s3
from app.schemas import AvatarGenerateResponse, BodyScanAnalyzeResponse
from app.showcase_generator import ShowcaseGenerationError, generate_showcase_image
from app.vision_analyzer import (
    _default_detected_outfit,
    analyze_user_photo,
    estimate_measurements_from_scan,
    extract_flat_lay_outfit,
    extract_garment_photo_png,
)

app = FastAPI(title="MultiFitz 3D Avatar Worker", version="2.0.0")

# The worker is commonly opened from Swagger, a local frontend, or a different
# localhost hostname. Permit browser preflight requests and the internal-token
# header; authentication remains enforced by ``verify_internal_token``.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8090", "http://localhost:8090"],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

_FACE_MORPH_KEYS = (
    "face_width",
    "face_height",
    "jaw_width",
    "chin_length",
    "nose_width",
    "nose_length",
    "nose_tip_tilt",
    "eye_spacing",
    "eye_scale",
    "eye_openness",
    "eye_tilt",
    "mouth_width",
    "upper_lip_fullness",
    "lower_lip_fullness",
    "lip_fullness",
    "cheek_fullness",
    "cheekbone_prominence",
    "forehead_height",
)

_DEFAULT_COLORS = {
    "skin": "#d4ab98",
    "hair": "#2b1d0e",
    "eye": "#3e2a22",
    "top": "#e3e4eb",
    "bottom": "#315b81",
    "footwear": "#adb0b1",
}

_BOTTOM_ALIASES = {"wide_leg": "wide", "baggy": "wide"}
_VALID_CUTS = {"skinny", "slim", "straight", "bootcut", "relaxed", "wide"}
_PLACEHOLDER_VALUES = {"", "string", "none", "null", "undefined"}


def _realistic_base_model(gender: str) -> Path:
    suffix = "male" if str(gender).lower() == "male" else "female"
    base = _ASSETS_DIR / "human_bases" / f"{suffix}_highpoly_rigged.glb"
    if not base.is_file():
        raise FileNotFoundError(f"Realistic base model missing: {base}")
    return base


def _canonical_cut(cut: str) -> str:
    key = (cut or "straight").strip().lower()
    key = _BOTTOM_ALIASES.get(key, key)
    return key if key in _VALID_CUTS else "straight"


def _clean_optional_text(value: Optional[str]) -> str:
    text = (value or "").strip()
    return "" if text.lower() in _PLACEHOLDER_VALUES else text


def _is_hex_color(value: Optional[str]) -> bool:
    text = _clean_optional_text(value).lstrip("#")
    if len(text) != 6:
        return False
    try:
        int(text, 16)
    except ValueError:
        return False
    return True


def _positive_optional(value: Optional[float]) -> Optional[float]:
    """Treat form placeholders such as ``0`` as an omitted measurement."""
    return value if value is not None and value > 0 else None


def _profile_measurement_cm(value: Optional[float], unit: Optional[str] = "cm") -> Optional[float]:
    """Normalize a positive profile measurement to centimetres.

    Fit profiles are stored in either centimetres or inches, while the Blender
    pipeline deliberately uses centimetres only.
    """
    number = _positive_optional(value)
    if number is None:
        return None
    if str(unit or "cm").strip().lower() in {"in", "inch", "inches"}:
        return round(number * 2.54, 2)
    return number


def _profile_weight_kg(value: Optional[float], unit: Optional[str] = "kg") -> Optional[float]:
    number = _positive_optional(value)
    if number is None:
        return None
    if str(unit or "kg").strip().lower() in {"lb", "lbs", "pound", "pounds"}:
        return round(number * 0.45359237, 2)
    return number


def _clamp_unit(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mild_body_morphs(gender_key: str, measurements: dict) -> dict:
    # ponytail: linear cm deltas from gender midpoints, clamped to [-1, 1].
    # Photo jobs use vision morphs. Upgrade path: share the vision fitter.
    female = gender_key != "male"
    ref = {
        "height_cm": 168.0 if female else 178.0,
        "waist_cm": 74.0 if female else 84.0,
        "hip_cm": 98.0 if female else 98.0,
        "chest_cm": 90.0 if female else 100.0,
        "thigh_cm": 57.0 if female else 58.0,
    }
    scales = {
        "height_cm": 25.0,
        "waist_cm": 30.0,
        "hip_cm": 30.0,
        "chest_cm": 30.0,
        "thigh_cm": 20.0,
    }

    def delta(key: str) -> float:
        return _clamp_unit((float(measurements[key]) - ref[key]) / scales[key])

    waist_ratio = delta("waist_cm")
    hip_ratio = delta("hip_cm")
    chest_ratio = delta("chest_cm")
    thigh_ratio = delta("thigh_cm")
    return {
        "weight": _clamp_unit(
            (waist_ratio + hip_ratio + chest_ratio + thigh_ratio) / 4.0
        ),
        "muscle": _clamp_unit((chest_ratio - waist_ratio) * 0.5),
        "proportions": delta("height_cm"),
        "waist_ratio": waist_ratio,
        "hip_ratio": hip_ratio,
        "chest_ratio": chest_ratio,
        "shoulder_ratio": _clamp_unit(chest_ratio * 0.6),
        "belly": _clamp_unit(waist_ratio - hip_ratio * 0.5),
        "thigh_ratio": thigh_ratio,
    }


def _zero_face_morphs() -> dict:
    return {key: 0.0 for key in _FACE_MORPH_KEYS}


def _default_assets(gender_key: str, cut: str) -> dict:
    return {
        # The former female fallback is a smooth inverted-bob shell. The layered
        # strand-card asset gives uncertain photo jobs a softer, natural outline.
        "hair_id": (
            "short_crop" if gender_key == "male" else "layered_shoulder_waves_2c"
        ),
        "top_id": "tshirt_fitted",
        "bottom_cut": _canonical_cut(cut),
        "footwear_id": "sneakers",
    }


def _colors_from(raw) -> dict:
    colors = dict(_DEFAULT_COLORS)
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, str) and value:
                colors[key] = value
    return colors


def _face_morphs_from(raw) -> dict:
    morphs = _zero_face_morphs()
    if isinstance(raw, dict):
        for key in morphs:
            number = _as_float(raw.get(key))
            if number is not None and math.isfinite(number):
                morphs[key] = max(-0.25, min(0.25, number))
    return morphs


def _body_morphs_from(raw, gender_key: str, measurements: dict) -> dict:
    if not isinstance(raw, dict) or not raw:
        return _mild_body_morphs(gender_key, measurements)
    morphs = {}
    for key, value in raw.items():
        number = _as_float(value)
        if number is not None:
            morphs[str(key)] = number
    return morphs or _mild_body_morphs(gender_key, measurements)


def _measurements_from(form: dict, fused) -> dict:
    out = {key: float(value) for key, value in form.items() if value is not None}
    if isinstance(fused, dict):
        for key, raw_val in fused.items():
            number = _as_float(raw_val)
            if number is not None:
                out[str(key)] = number
    return out


def _assets_from(gender_key: str, cut: str, raw) -> dict:
    selected = _default_assets(gender_key, cut)
    if isinstance(raw, dict):
        for key in ("hair_id", "top_id", "footwear_id", "eyebrow_id"):
            value = raw.get(key)
            if isinstance(value, str) and value:
                selected[key] = value
    selected["bottom_cut"] = _canonical_cut(cut)
    selected["footwear_id"] = selected.get("footwear_id") or "sneakers"
    selected.setdefault(
        "eyebrow_id", "eyebrow008" if gender_key == "male" else "eyebrow001"
    )
    return selected


_IDEAL_EASE_CM = {
    "skinny": (0.8, 1.2),
    "slim": (2.0, 3.0),
    "straight": (3.2, 4.8),
    "bootcut": (2.8, 4.2),
    "relaxed": (5.0, 7.0),
    "wide": (6.5, 9.0),
}


def _is_shorts_category(
    category: str | None, category_name: str | None = None, length: str | None = None
) -> bool:
    for raw in (category, category_name, length):
        token = str(raw or "").lower().strip()
        if token and ("short" in token or "bermuda" in token):
            return True
    return False


def _compute_fit_metrics(
    cut: str, measurements: dict, product_fit: dict, category: str = ""
) -> dict:
    canonical_cut = _canonical_cut(cut)
    is_shorts = _is_shorts_category(category)
    ideal_waist_ease, ideal_hip_ease = (
        (3.5, 4.5) if is_shorts else _IDEAL_EASE_CM.get(canonical_cut, (2.5, 4.0))
    )

    body_waist = float(measurements.get("waist_cm") or 78.0)
    body_hip = float(measurements.get("hip_cm") or 96.0)
    body_inseam = float(measurements.get("inseam_cm") or 76.0)

    prod_waist = _as_float(product_fit.get("product_waist_cm"))
    prod_hip = _as_float(product_fit.get("product_hip_cm"))
    prod_inseam = _as_float(product_fit.get("product_inseam_cm"))
    stretch_pct = max(
        0.0,
        min(
            40.0, float(_as_float(product_fit.get("fabric_stretch_percentage")) or 2.0)
        ),
    )

    waist_ease = round((prod_waist - body_waist) if prod_waist else ideal_waist_ease, 2)
    hip_ease = round((prod_hip - body_hip) if prod_hip else ideal_hip_ease, 2)
    inseam_diff = round((prod_inseam - body_inseam) if prod_inseam else 0.0, 2)

    # Elastane stretch accommodates negative ease up to ~(stretch_pct * 0.35) cm
    stretch_capacity_cm = stretch_pct * 0.35 + 1.2
    neg_ease = max(0.0, -min(waist_ease, hip_ease))
    if neg_ease > 0.0:
        strain_pct = round(min(100.0, (neg_ease / stretch_capacity_cm) * 55.0), 1)
    else:
        avg_ease = (waist_ease + hip_ease) * 0.5
        strain_pct = round(max(2.0, 18.0 - avg_ease * 2.2), 1)

    waist_dev = abs(waist_ease - ideal_waist_ease)
    hip_dev = abs(hip_ease - ideal_hip_ease)
    if waist_ease < 0.0 and neg_ease <= stretch_capacity_cm:
        waist_dev *= 0.55
    if hip_ease < 0.0 and neg_ease <= stretch_capacity_cm:
        hip_dev *= 0.55
    inseam_dev = max(0.0, abs(inseam_diff) - 2.0)

    fit_score = int(
        round(
            max(
                45.0,
                min(99.0, 98.0 - waist_dev * 2.8 - hip_dev * 2.0 - inseam_dev * 1.5),
            )
        )
    )
    comfort_score = int(
        round(
            max(
                45.0,
                min(
                    99.0,
                    97.0
                    - max(0.0, strain_pct - 25.0) * 0.65
                    - max(0.0, waist_ease - 9.0) * 1.5,
                ),
            )
        )
    )

    if strain_pct >= 55.0:
        tension_rating = "High"
    elif strain_pct >= 30.0:
        tension_rating = "Optimal"
    elif waist_ease >= 5.0:
        tension_rating = "Low"
    else:
        tension_rating = "Optimal"

    if is_shorts:
        if waist_ease < -1.0:
            drape_desc = f"Snug tailored shorts fit ({waist_ease:+.1f} cm waist ease, {stretch_pct:.0f}% stretch recovery)"
        elif waist_ease > 4.5:
            drape_desc = f"Relaxed shorts drape ({waist_ease:+.1f} cm waist ease, {hip_ease:+.1f} cm hip ease)"
        else:
            drape_desc = f"Tailored shorts fit ({waist_ease:+.1f} cm waist ease, {hip_ease:+.1f} cm hip ease)"
    elif waist_ease < -1.0:
        drape_desc = f"Snug contoured {canonical_cut} fit ({waist_ease:+.1f} cm waist ease, {stretch_pct:.0f}% stretch recovery)"
    elif waist_ease > 4.5:
        drape_desc = f"Roomy {canonical_cut} drape ({waist_ease:+.1f} cm waist ease, {hip_ease:+.1f} cm hip ease)"
    else:
        drape_desc = f"Tailored {canonical_cut} fit ({waist_ease:+.1f} cm waist ease, {hip_ease:+.1f} cm hip ease)"

    return {
        "cut": canonical_cut,
        "category": category or "default",
        "size_label": product_fit.get("size_label"),
        "fit_score": fit_score,
        "comfort_score": comfort_score,
        "waist_ease_cm": waist_ease,
        "hip_ease_cm": hip_ease,
        "inseam_diff_cm": inseam_diff,
        "fabric_stretch_percentage": stretch_pct,
        "strain_pct": strain_pct,
        "tension_rating": tension_rating,
        "drape_description": drape_desc,
    }


@app.get("/health")
def health():
    ok, version = check_blender_version()
    return {
        "status": "ok" if ok else "error",
        "blender": version,
        "max_concurrent_jobs": MAX_CONCURRENT_BLENDER_JOBS,
        "s3_enabled": bool(settings.aws_s3_bucket),
    }


@app.post(
    "/v1/body-scan/analyze",
    response_model=BodyScanAnalyzeResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def analyze_body_scan(
    gender: str = Form("female"),
    height_cm: float = Form(170.0),
    weight_kg: Optional[float] = Form(None),
    age: Optional[int] = Form(None),
    body_shape: Optional[str] = Form(None),
    front_photo: Optional[UploadFile] = File(None),
    side_photo: Optional[UploadFile] = File(None),
):
    front_bytes = await front_photo.read() if front_photo is not None else None
    side_bytes = await side_photo.read() if side_photo is not None else None
    result = estimate_measurements_from_scan(
        front_bytes=front_bytes,
        side_bytes=side_bytes,
        height_cm=height_cm,
        weight_kg=weight_kg,
        gender=gender,
        age=age,
        body_shape=body_shape,
    )
    return BodyScanAnalyzeResponse(**result)


@app.post(
    "/v1/avatar/generate",
    response_model=AvatarGenerateResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def generate_avatar(
    gender: str = Form("female"),
    cut: str = Form("straight"),
    height_cm: Optional[float] = Form(None),
    # Native fit-profile aliases. The canonical values passed to Blender stay
    # in centimetres; centimetre fields take precedence when both are sent.
    height: Optional[float] = Form(None),
    height_unit: Optional[str] = Form(None),
    waist_cm: Optional[float] = Form(None),
    hip_cm: Optional[float] = Form(None),
    chest_cm: Optional[float] = Form(None),
    thigh_cm: Optional[float] = Form(None),
    inseam_cm: Optional[float] = Form(None),
    weight_kg: Optional[float] = Form(None),
    weight: Optional[float] = Form(None),
    weight_unit: Optional[str] = Form(None),
    waist_inches: Optional[float] = Form(None),
    hip_inches: Optional[float] = Form(None),
    thigh_inches: Optional[float] = Form(None),
    inseam_inches: Optional[float] = Form(None),
    clothing_mode: Literal["auto", "preserve_user", "tryon_catalog"] = Form("auto"),
    skin_tone_hex: Optional[str] = Form(None),
    product_color: Optional[str] = Form(None),
    wear_style: str = Form("casual"),
    rise: str = Form("mid_rise"),
    length: str = Form("full_length"),
    preferred_look: str = Form("perfect_fit"),
    wash_type: Optional[str] = Form(None),
    product_waist_cm: Optional[float] = Form(None),
    product_hip_cm: Optional[float] = Form(None),
    product_inseam_cm: Optional[float] = Form(None),
    product_length_cm: Optional[float] = Form(None),
    fabric_stretch_percentage: Optional[float] = Form(None),
    size_label: Optional[str] = Form(None),
    age: Optional[int] = Form(None),
    body_shape: Optional[str] = Form(None),
    preferred_fit: Optional[str] = Form(None),
    preferred_rise: Optional[str] = Form(None),
    preferred_length: Optional[str] = Form(None),
    stretch_preference: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    garment_category: Optional[str] = Form(None),
    category_id: Optional[str] = Form(None),
    category_name: Optional[str] = Form(None),
    photo: Optional[UploadFile] = File(None),
    face_photo: Optional[UploadFile] = File(None),
    side_photo: Optional[UploadFile] = File(None),
    back_photo: Optional[UploadFile] = File(None),
    garment_photo: Optional[UploadFile] = File(None),
    showcase_mode: Literal["none", "openai"] = Form("none"),
):
    gender_key = "male" if gender.lower() == "male" else "female"
    # The Laravel fit-profile response uses ``height`` + ``height_unit`` and
    # body circumferences in inches. Accept it directly, without hard-coding
    # values for a particular user. Explicit API ``*_cm`` values win.
    profile_height_cm = _profile_measurement_cm(height, height_unit)
    height_cm = _positive_optional(height_cm) or profile_height_cm or 170.0
    waist_cm = _positive_optional(waist_cm) or _profile_measurement_cm(waist_inches, "in")
    hip_cm = _positive_optional(hip_cm) or _profile_measurement_cm(hip_inches, "in")
    thigh_cm = _positive_optional(thigh_cm) or _profile_measurement_cm(thigh_inches, "in")
    inseam_cm = _positive_optional(inseam_cm) or _profile_measurement_cm(inseam_inches, "in")
    weight_kg = _positive_optional(weight_kg) or _profile_weight_kg(weight, weight_unit)
    if preferred_fit and preferred_fit.strip() and cut == "straight":
        cut = preferred_fit.strip()
    if preferred_rise and preferred_rise.strip() and rise == "mid_rise":
        rise = preferred_rise.strip()
    if preferred_length and preferred_length.strip() and length == "full_length":
        length = preferred_length.strip()
    cut = _canonical_cut(cut)
    # Accept the compact values emitted by the client as well as the internal
    # vocabulary consumed by the Blender garment builder.
    rise = {
        "low": "low_rise",
        "mid": "mid_rise",
        "medium": "mid_rise",
        "high": "high_rise",
    }.get(str(rise).strip().lower(), str(rise).strip().lower())
    length = {
        "full": "full_length",
        "full_length": "full_length",
        "extra": "extra_long",
    }.get(str(length).strip().lower(), str(length).strip().lower())
    # Strip documentation placeholders before they influence clothing mode,
    # filenames, fit descriptions, or downstream asset selection.
    size_label = _clean_optional_text(size_label) or None
    product_color = _clean_optional_text(product_color) or None
    wash_type = _clean_optional_text(wash_type) or None
    stretch_preference = _clean_optional_text(stretch_preference) or None
    category_name = _clean_optional_text(category_name) or None
    category_id = _clean_optional_text(category_id) or None
    waist_cm = _positive_optional(waist_cm)
    hip_cm = _positive_optional(hip_cm)
    chest_cm = _positive_optional(chest_cm)
    thigh_cm = _positive_optional(thigh_cm)
    inseam_cm = _positive_optional(inseam_cm)
    product_waist_cm = _positive_optional(product_waist_cm)
    product_hip_cm = _positive_optional(product_hip_cm)
    product_inseam_cm = _positive_optional(product_inseam_cm)
    product_length_cm = _positive_optional(product_length_cm)
    age = int(age) if age is not None and age > 0 else None
    # Prefer a valid explicit garment category, but let a Swagger placeholder
    # fall through to the valid legacy ``category`` field.
    resolved_category = (
        _clean_optional_text(garment_category).lower()
        or _clean_optional_text(category).lower()
    )
    if _is_shorts_category(resolved_category, category_name, length):
        resolved_category = resolved_category or "shorts"
    photo_bytes = await photo.read() if photo is not None else None
    face_photo_bytes = await face_photo.read() if face_photo is not None else None
    side_photo_bytes = await side_photo.read() if side_photo is not None else None
    back_photo_bytes = await back_photo.read() if back_photo is not None else None
    garment_photo_bytes = (
        await garment_photo.read() if garment_photo is not None else None
    )

    effective_clothing_mode = clothing_mode
    if effective_clothing_mode == "auto":
        has_catalog_params = bool(
            garment_photo_bytes
            or product_waist_cm is not None
            or product_hip_cm is not None
            or product_inseam_cm is not None
            or product_length_cm is not None
            or fabric_stretch_percentage is not None
            or (size_label and size_label.strip())
            or (product_color and product_color.strip())
            or (wash_type and wash_type.strip())
        )
        effective_clothing_mode = (
            "tryon_catalog" if has_catalog_params else "preserve_user"
        )

    job_id = uuid.uuid4().hex[:12]
    filename = f"avatar_{gender_key}_{(resolved_category + '_') if resolved_category and resolved_category != 'default' else ''}{cut.lower()}_{job_id}.glb"
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = settings.output_dir / filename

    raw_measurements: dict[str, float] = {
        "height_cm": height_cm,
    }
    if waist_cm is not None:
        raw_measurements["waist_cm"] = waist_cm
    if hip_cm is not None:
        raw_measurements["hip_cm"] = hip_cm
    if chest_cm is not None:
        raw_measurements["chest_cm"] = chest_cm
    if thigh_cm is not None:
        raw_measurements["thigh_cm"] = thigh_cm
    if inseam_cm is not None:
        raw_measurements["inseam_cm"] = inseam_cm
    if weight_kg is not None:
        raw_measurements["weight_kg"] = weight_kg

    measurements = {
        "waist_cm": 78.0 if waist_cm is None else waist_cm,
        "hip_cm": 96.0 if hip_cm is None else hip_cm,
        "chest_cm": 92.0 if chest_cm is None else chest_cm,
        **raw_measurements,
        "thigh_cm": thigh_cm or (56.0 if gender_key == "male" else 57.0),
        "inseam_cm": inseam_cm or round(height_cm * 0.45, 1),
    }

    work_dir = Path(tempfile.mkdtemp(prefix=f"mf_avatar_{job_id}_"))
    generation_mode = "mpfb2_360"
    try:
        if photo_bytes or face_photo_bytes:
            analysis = analyze_user_photo(
                photo_bytes,
                side_photo_bytes,
                gender_key,
                raw_measurements,
                back_photo_bytes=back_photo_bytes,
                face_photo_bytes=face_photo_bytes,
                weight_kg=weight_kg,
                age=age,
                body_shape=body_shape,
            )
            colors = _colors_from(analysis.get("colors"))
            measurements = _measurements_from(
                measurements, analysis.get("measurements")
            )
            body_morphs = _body_morphs_from(
                analysis.get("body_morphs"), gender_key, measurements
            )
            face_morphs = _face_morphs_from(analysis.get("face_morphs"))
            selected_assets = _assets_from(
                gender_key, cut, analysis.get("selected_assets")
            )
            face_png = analysis.get("face_crop_png")
            face_parse_mask_png = analysis.get("face_parse_mask_png")
            face_hair_mask_png = analysis.get("face_hair_mask_png")
            face_landmarks = analysis.get("face_landmarks")
            face_profile = analysis.get("face_profile")
            side_profile = analysis.get("side_profile")
            brow_metrics = analysis.get("brow_metrics")
            facial_hair = analysis.get("facial_hair")
            face_asymmetry = analysis.get("face_asymmetry")
            detected_outfit = (
                analysis.get("detected_outfit") or _default_detected_outfit()
            )
            pose_quality = analysis.get("pose_quality") or {
                "front_yaw_deg": 0.0,
                "arm_pose": "relaxed",
                "occlusion_flags": [],
            }
            fitzpatrick_type = analysis.get("fitzpatrick_type")
            anthropometry_report = analysis.get("anthropometry_report")
            resolved_body_shape = analysis.get("body_shape") or (
                (body_shape or "").lower().strip() or None
            )
            top_png = analysis.get("top_crop_png")
            bottom_png = analysis.get("bottom_crop_png")
            side_top_png = analysis.get("side_top_crop_png")
            side_bottom_png = analysis.get("side_bottom_crop_png")
            back_top_png = analysis.get("back_top_crop_png")
            back_bottom_png = analysis.get("back_bottom_crop_png")
        else:
            coupled = compute_coupled_proportions(
                gender=gender_key,
                height_cm=height_cm,
                weight_kg=weight_kg,
                age=age,
                body_shape=body_shape,
                observations=raw_measurements,
                supplied_keys=list(raw_measurements.keys()),
            )
            colors = _colors_from(None)
            measurements = _measurements_from(measurements, coupled.measurement_dict())
            body_morphs = _mild_body_morphs(gender_key, measurements)
            face_morphs = _zero_face_morphs()
            selected_assets = _default_assets(gender_key, cut)
            face_png = None
            face_parse_mask_png = None
            face_hair_mask_png = None
            face_landmarks = None
            face_profile = None
            side_profile = None
            brow_metrics = None
            facial_hair = None
            face_asymmetry = None
            detected_outfit = _default_detected_outfit()
            pose_quality = {
                "front_yaw_deg": 0.0,
                "arm_pose": "relaxed",
                "occlusion_flags": [],
            }
            fitzpatrick_type = None
            anthropometry_report = {
                **coupled.to_dict(),
                "shoulder_hip_ratio": coupled.shr,
            }
            resolved_body_shape = coupled.body_shape
            top_png = None
            bottom_png = None
            side_top_png = None
            side_bottom_png = None
            back_top_png = None
            back_bottom_png = None

        # Swagger UI displays "string" for free-text fields. Never let that
        # placeholder replace a sampled skin colour or select a fake category.
        if _is_hex_color(skin_tone_hex):
            colors["skin"] = skin_tone_hex

        garment_from_upload = False
        catalog_outfit = None
        if garment_photo_bytes:
            if effective_clothing_mode == "tryon_catalog":
                catalog_outfit = extract_flat_lay_outfit(garment_photo_bytes)
            if catalog_outfit:
                top_png = catalog_outfit["top_png"]
                bottom_png = catalog_outfit["bottom_png"]
                colors["top"] = catalog_outfit["top_hex"]
                colors["bottom"] = catalog_outfit["bottom_hex"]
                outfit_colors = dict(detected_outfit.get("colors") or {})
                outfit_colors.update(top_hex=colors["top"], bottom_hex=colors["bottom"])
                patterns = dict(detected_outfit.get("patterns") or {})
                patterns.update(top="solid", bottom="denim_twill")
                detected_outfit.update(
                    top_archetype=catalog_outfit["top_archetype"],
                    outerwear_archetype="none",
                    fullbody_archetype="none",
                    bottom_archetype=f"jeans_{_canonical_cut(cut)}",
                    sleeve_length=catalog_outfit["sleeve_length"],
                    neckline_type="crew",
                    has_zipper=False,
                    has_placket=False,
                    colors=outfit_colors,
                    patterns=patterns,
                )
                side_top_png = back_top_png = None
                garment_from_upload = True
            else:
                g_png, g_hex = extract_garment_photo_png(garment_photo_bytes)
                if g_png:
                    bottom_png = g_png
                    garment_from_upload = True
                    if g_hex:
                        colors["bottom"] = g_hex
            if garment_from_upload:
                side_bottom_png = back_bottom_png = None
        if _is_hex_color(product_color) and not garment_from_upload:
            colors["bottom"] = product_color

        face_quality = pose_quality.get("face_reference_quality") or {}
        if not face_quality.get("usable"):
            face_morphs = _zero_face_morphs()
            face_asymmetry = face_profile = brow_metrics = facial_hair = None
            face_landmarks = None

        allow_face_texture = bool(
            face_quality.get("usable") and face_parse_mask_png and (
                settings.enable_face_photo_projection or settings.enable_highpoly_face_decal
            )
        )

        def _write_tex(name: str, data: Optional[bytes]) -> Optional[str]:
            if isinstance(data, (bytes, bytearray)) and data:
                p = work_dir / name
                p.write_bytes(data)
                return str(p)
            return None

        top_tex_path = _write_tex("top_crop.png", top_png)
        bottom_tex_path = _write_tex("bottom_crop.png", bottom_png)
        side_top_tex_path = _write_tex("side_top_crop.png", side_top_png)
        side_bottom_tex_path = _write_tex("side_bottom_crop.png", side_bottom_png)
        back_top_tex_path = _write_tex("back_top_crop.png", back_top_png)
        back_bottom_tex_path = _write_tex("back_bottom_crop.png", back_bottom_png)
        face_crop_path = _write_tex("face_crop.png", face_png) if allow_face_texture else None
        face_parse_mask_path = _write_tex("face_parse_mask.png", face_parse_mask_png) if allow_face_texture else None
        face_hair_mask_path = _write_tex("face_hair_mask.png", face_hair_mask_png) if allow_face_texture else None
        if garment_from_upload:
            garment_source = "garment_photo"
        elif top_tex_path or bottom_tex_path:
            garment_source = "user_photo"
        else:
            garment_source = "procedural"

        product_fit = {
            "product_waist_cm": product_waist_cm,
            "product_hip_cm": product_hip_cm,
            "product_inseam_cm": product_inseam_cm,
            "product_length_cm": product_length_cm,
            "fabric_stretch_percentage": fabric_stretch_percentage,
            "size_label": size_label,
        }
        # Ease is product size minus the measurements the client sent. Coupled
        # anthropometry may nudge inseam/hip afterward and must not change this.
        fit_metrics = _compute_fit_metrics(
            cut,
            {
                "waist_cm": waist_cm,
                "hip_cm": hip_cm,
                "inseam_cm": (
                    inseam_cm
                    if inseam_cm is not None
                    else measurements.get("inseam_cm")
                ),
            },
            product_fit,
            category=resolved_category,
        )

        first_len = next(
            (t.strip() for t in length.lower().split(",") if t.strip()), "full_length"
        )
        if first_len not in ("extra_long", "full_length", "shorts"):
            first_len = first_len.replace("_length", "")
        if first_len == "full":
            first_len = "full_length"

        payload = {
            "output_path": str(output_path),
            "assets_dir": str(_ASSETS_DIR),
            "gender": gender_key,
            "category": resolved_category,
            "category_id": category_id,
            "category_name": category_name,
            "age": age,
            "weight_kg": measurements.get("weight_kg", weight_kg),
            "body_shape": (body_shape or "").lower().strip() or resolved_body_shape,
            "clothing_mode": effective_clothing_mode,
            "measurements": measurements,
            "body_morphs": body_morphs,
            "face_morphs": face_morphs,
            "face_asymmetry": face_asymmetry,
            "selected_assets": selected_assets,
            "detected_outfit": detected_outfit,
            "pose_quality": pose_quality,
            "fitzpatrick_type": fitzpatrick_type,
            "anthropometry_report": anthropometry_report,
            "colors": colors,
            "fit_options": {
                "cut": _canonical_cut(cut),
                "rise": rise.lower(),
                "length": first_len,
                "wear_style": wear_style.lower(),
                "preferred_look": preferred_look.lower(),
                "wash_type": (wash_type or "").lower().strip(),
                "stretch_preference": (stretch_preference or "").lower().strip(),
                "product_color": (product_color or "").strip(),
                "category": resolved_category,
                "category_id": category_id,
                "category_name": (category_name or "").strip(),
            },
            "product_fit": product_fit,
            "face_crop_path": face_crop_path,
            "enable_face_photo_projection": settings.enable_face_photo_projection,
            "face_parse_mask_path": face_parse_mask_path,
            "face_hair_mask_path": face_hair_mask_path,
            "face_landmarks": face_landmarks,
            "face_profile": face_profile,
            "side_profile": side_profile,
            "brow_metrics": brow_metrics,
            "facial_hair": facial_hair,
            "top_tex_path": top_tex_path,
            "bottom_tex_path": bottom_tex_path,
            # The garment material's second atlas panel is the rear panel. A
            # real back crop therefore takes precedence; the side crop remains
            # a useful fallback when only two views are supplied.
            "side_top_tex_path": back_top_tex_path or side_top_tex_path,
            "side_bottom_tex_path": back_bottom_tex_path or side_bottom_tex_path,
            "garment_source": garment_source,
            "catalog_top_uploaded": bool(catalog_outfit),
        }

        gc.collect()
        gc.collect()
        t0 = time.perf_counter()
        # The dressed male GLB supports height and inseam adjustments. Use a
        # complete body when the job needs changes to its shape or outfit.
        needs_mpfb_body = gender_key == "male" and bool(
            effective_clothing_mode == "tryon_catalog"
            or photo_bytes or side_photo_bytes or back_photo_bytes
            or _clean_optional_text(body_shape)
            or any(value is not None for value in (waist_cm, hip_cm, chest_cm, thigh_cm, weight_kg))
        )
        if settings.use_realistic_base_mode and not needs_mpfb_body:
            payload["realistic_base_path"] = str(_realistic_base_model(gender_key))
            payload["enable_highpoly_face_decal"] = settings.enable_highpoly_face_decal
            generation_mode = "realistic_360"
        code, stdout, stderr = await run_blender_job(payload)
        elapsed = round(time.perf_counter() - t0, 3)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if code != 0 or not output_path.exists():
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Blender worker failed",
                "exit_code": code,
                "stderr": stderr[-1000:],
            },
        )

    if stdout:
        for line in stdout.splitlines():
            if line.startswith("ANTHROPOMETRY_REPORT:"):
                try:
                    blender_report = json.loads(line.split(":", 1)[1].strip())
                    if isinstance(blender_report, dict):
                        anthropometry_report = {
                            **(anthropometry_report or {}),
                            **blender_report,
                        }
                except Exception:
                    pass

    size_bytes = output_path.stat().st_size
    s3_url = upload_glb_to_s3(output_path, filename)
    if s3_url and not settings.aws_s3_keep_local:
        output_path.unlink(missing_ok=True)

    showcase = None
    if showcase_mode == "openai":
        showcase_filename = f"avatar_showcase_{job_id}.jpg"
        showcase_path = settings.output_dir / showcase_filename
        references = [
            (
                photo.filename if photo and photo.filename else "front.jpg",
                photo_bytes or b"",
                (photo.content_type if photo else "image/jpeg") or "image/jpeg",
            ),
            (
                (
                    side_photo.filename
                    if side_photo and side_photo.filename
                    else "side.jpg"
                ),
                side_photo_bytes or b"",
                (side_photo.content_type if side_photo else "image/jpeg")
                or "image/jpeg",
            ),
            (
                (
                    back_photo.filename
                    if back_photo and back_photo.filename
                    else "back.jpg"
                ),
                back_photo_bytes or b"",
                (back_photo.content_type if back_photo else "image/jpeg")
                or "image/jpeg",
            ),
        ]
        try:
            showcase = await asyncio.to_thread(
                generate_showcase_image,
                showcase_path,
                references,
                {
                    "detected_outfit": detected_outfit,
                    "fit_options": payload["fit_options"],
                },
            )
            showcase.update(
                {
                    "status": "ready",
                    "filename": showcase_filename,
                    "download_url": f"/v1/avatar/showcase/{showcase_filename}",
                    "reference_views": [
                        name for name, data, _kind in references if data
                    ],
                }
            )
        except ShowcaseGenerationError as exc:
            showcase = {
                "status": "unavailable",
                "label": "AI-generated studio preview — not measurement-grade",
                "reason": str(exc),
            }

    return AvatarGenerateResponse(
        job_id=job_id,
        gender=gender_key,
        cut=cut.lower(),
        category=resolved_category or None,
        elapsed_sec=elapsed,
        glb_filename=filename,
        glb_path=s3_url or str(output_path),
        download_url=f"/v1/avatar/download/{filename}",
        s3_url=s3_url,
        size_bytes=size_bytes,
        mode=generation_mode,
        clothing_mode=effective_clothing_mode,
        colors_applied=colors,
        measurements_applied=measurements,
        fit_metrics=fit_metrics,
        detected_outfit=detected_outfit,
        anthropometry_report=anthropometry_report,
        showcase=showcase,
    )


@app.get(
    "/v1/avatar/download/{filename}", dependencies=[Depends(verify_internal_token)]
)
def download_avatar(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="File not found")
    target = (settings.output_dir / filename).resolve()
    if target.parent != settings.output_dir.resolve():
        raise HTTPException(status_code=404, detail="File not found")
    if target.is_file():
        return FileResponse(target, media_type="model/gltf-binary", filename=filename)
    glb_bytes = download_glb_from_s3(filename)
    if glb_bytes is not None:
        return Response(
            content=glb_bytes,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    raise HTTPException(status_code=404, detail="File not found")


@app.get(
    "/v1/avatar/showcase/{filename}", dependencies=[Depends(verify_internal_token)]
)
def download_showcase(filename: str):
    if (
        Path(filename).name != filename
        or not filename.startswith("avatar_showcase_")
        or not filename.endswith(".jpg")
    ):
        raise HTTPException(status_code=404, detail="Showcase not found")
    target = (settings.output_dir / filename).resolve()
    if target.parent != settings.output_dir.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Showcase not found")
    return FileResponse(target, media_type="image/jpeg", filename=filename)
