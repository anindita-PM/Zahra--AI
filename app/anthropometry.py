"""ISO 7250 / ANSUR II / CAESAR coupled 14-region human anthropometry solver.

Pure Python (no GPU, no Blender, no heavy runtime dependencies) engine that
produces anatomically consistent body targets across all 14 body regions for
all 6 MasterData ``body_shape`` priors and both ``male`` / ``female`` sexes,
enforcing strict physiological ratio bounds even under missing ``weight_kg``
or noisy/clothing-inflated silhouette observations.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple, Union

BODY_SHAPES: Tuple[str, ...] = (
    "slim",
    "athletic",
    "straight",
    "curvy",
    "broad",
    "plus_size",
)

_BODY_SHAPE_ALIASES: Dict[str, str] = {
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
    "plus-size": "plus_size",
    "plus": "plus_size",
    "endomorph": "plus_size",
    "full": "plus_size",
}

# Section 3.2.C MasterData somatotype priors: (shr, whr, muscle, fat, bmi_prior)
BODY_SHAPE_PRIORS: Dict[str, Dict[str, Dict[str, float]]] = {
    "male": {
        "slim": {"shr": 1.18, "whr": 0.82, "muscle": 0.35, "fat": 0.15, "bmi_prior": 20.0},
        "athletic": {"shr": 1.32, "whr": 0.83, "muscle": 0.72, "fat": 0.18, "bmi_prior": 23.8},
        "straight": {"shr": 1.20, "whr": 0.86, "muscle": 0.42, "fat": 0.28, "bmi_prior": 22.6},
        "curvy": {"shr": 1.18, "whr": 0.89, "muscle": 0.45, "fat": 0.46, "bmi_prior": 25.0},
        "broad": {"shr": 1.34, "whr": 0.91, "muscle": 0.65, "fat": 0.44, "bmi_prior": 27.5},
        "plus_size": {"shr": 1.14, "whr": 0.99, "muscle": 0.42, "fat": 0.78, "bmi_prior": 33.0},
    },
    "female": {
        "slim": {"shr": 0.98, "whr": 0.74, "muscle": 0.25, "fat": 0.16, "bmi_prior": 19.2},
        "athletic": {"shr": 1.08, "whr": 0.75, "muscle": 0.58, "fat": 0.20, "bmi_prior": 21.8},
        "straight": {"shr": 1.00, "whr": 0.80, "muscle": 0.32, "fat": 0.26, "bmi_prior": 21.5},
        "curvy": {"shr": 0.93, "whr": 0.71, "muscle": 0.35, "fat": 0.48, "bmi_prior": 24.0},
        "broad": {"shr": 1.12, "whr": 0.82, "muscle": 0.48, "fat": 0.42, "bmi_prior": 25.8},
        "plus_size": {"shr": 0.95, "whr": 0.86, "muscle": 0.32, "fat": 0.76, "bmi_prior": 32.0},
    },
}

CIRCUMFERENCE_KEYS: Tuple[str, ...] = (
    "neck_cm",
    "chest_cm",
    "waist_cm",
    "hip_cm",
    "thigh_cm",
    "knee_cm",
    "calf_cm",
    "ankle_cm",
    "upper_arm_cm",
    "forearm_cm",
)

REGION_KEYS: Tuple[str, ...] = (
    "height_cm",
    "weight_kg",
    "head_height_cm",
    "head_width_cm",
    "neck_cm",
    "neck_width_cm",
    "shoulder_cm",
    "shoulder_bideltoid_cm",
    "chest_cm",
    "waist_cm",
    "hip_cm",
    "hip_width_cm",
    "thigh_cm",
    "knee_cm",
    "calf_cm",
    "ankle_cm",
    "upper_arm_cm",
    "forearm_cm",
    "inseam_cm",
    "foot_length_cm",
)

_CM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "height_cm": (120.0, 230.0),
    "weight_kg": (30.0, 250.0),
    "head_height_cm": (18.0, 30.0),
    "head_width_cm": (11.5, 21.0),
    "neck_cm": (24.0, 62.0),
    "shoulder_cm": (28.0, 68.0),
    "chest_cm": (55.0, 180.0),
    "waist_cm": (45.0, 180.0),
    "hip_cm": (55.0, 190.0),
    "thigh_cm": (30.0, 110.0),
    "knee_cm": (24.0, 75.0),
    "calf_cm": (22.0, 70.0),
    "ankle_cm": (14.0, 42.0),
    "upper_arm_cm": (16.0, 68.0),
    "forearm_cm": (13.0, 56.0),
    "inseam_cm": (50.0, 110.0),
}


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    return max(lo, min(hi, float(value)))


def _finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def normalize_gender(gender: Optional[str]) -> str:
    text = str(gender or "").strip().lower()
    if text in ("male", "m", "man", "boy"):
        return "male"
    return "female"


def normalize_body_shape(body_shape: Optional[str]) -> str:
    if not body_shape:
        return "straight"
    key = str(body_shape).strip().lower().replace(" ", "_")
    return _BODY_SHAPE_ALIASES.get(key, "straight")


def _ellipse_circumference_factor(depth_to_width: float) -> float:
    """Return circumference / width for an ellipse with depth = d * width."""
    d = _clamp(depth_to_width, 0.45, 0.98)
    # Ramanujan's first approximation on semi-axes a=0.5, b=0.5*d
    a = 0.5
    b = 0.5 * d
    return math.pi * (3.0 * (a + b) - math.sqrt(max(1e-9, (3.0 * a + b) * (a + 3.0 * b))))


def _width_from_circumference(circ_cm: float, depth_to_width: float) -> float:
    return circ_cm / max(1.0, _ellipse_circumference_factor(depth_to_width))


def infer_body_shape(
    gender: str,
    bmi: float,
    shr: Optional[float] = None,
    whr: Optional[float] = None,
) -> str:
    """Infer closest MasterData ``body_shape`` when not explicitly provided."""
    g = normalize_gender(gender)
    b = _clamp(bmi, 14.0, 50.0)
    if b >= 29.5:
        return "plus_size"
    if b < 19.2:
        return "slim"
    if g == "male":
        if whr is not None and whr >= 0.92 and b >= 26.0:
            return "broad"
        if shr is not None and shr >= 1.27 and (whr is None or whr < 0.87):
            return "athletic"
        if b >= 26.5:
            return "broad"
        if shr is not None and shr >= 1.25 and b >= 22.0:
            return "athletic"
        return "straight"
    # female
    if whr is not None and whr <= 0.745 and b >= 21.5:
        return "curvy"
    if shr is not None and shr >= 1.07 and b >= 24.5:
        return "broad"
    if shr is not None and shr >= 1.04 and (whr is None or whr <= 0.78):
        return "athletic"
    if b >= 26.2:
        return "broad"
    return "straight"


def estimate_weight_kg(
    gender: str,
    height_cm: float,
    body_shape: Optional[str] = None,
    observations: Optional[Mapping[str, float]] = None,
) -> float:
    """Estimate physiologically plausible weight_kg when omitted by caller."""
    g = normalize_gender(gender)
    h = _clamp(_finite_float(height_cm, 170.0) or 170.0, 120.0, 230.0)
    shape = normalize_body_shape(body_shape)
    prior_bmi = BODY_SHAPE_PRIORS[g][shape]["bmi_prior"]

    # Adjust inferred BMI smoothly if valid girth observations are supplied.
    if observations:
        ref_h_scale = (h / 170.0) ** 0.58
        ref_waist = (81.5 if g == "male" else 71.0) * ref_h_scale
        ref_hip = (95.5 if g == "male" else 96.0) * ref_h_scale
        ref_chest = (96.5 if g == "male" else 88.5) * ref_h_scale
        ratios = []
        for k, ref in (("waist_cm", ref_waist), ("hip_cm", ref_hip), ("chest_cm", ref_chest)):
            val = _finite_float(observations.get(k))
            if val is not None and 35.0 <= val <= 185.0:
                ratios.append(_clamp(val / max(1.0, ref), 0.72, 1.55))
        if ratios:
            avg_ratio = sum(ratios) / len(ratios)
            obs_bmi = _clamp(22.0 * (avg_ratio ** 1.85), 16.5, 42.0)
            if body_shape:
                # Keep requested body_shape influential while respecting observation scale
                prior_bmi = 0.65 * prior_bmi + 0.35 * obs_bmi
            else:
                prior_bmi = obs_bmi

    height_m = h / 100.0
    return round(_clamp(prior_bmi * (height_m ** 2), 34.0, 220.0), 1)


@dataclass
class CoupledProportions:
    """Complete 14-region coupled anthropometry result (ISO 7250 / ANSUR II)."""

    gender: str
    body_shape: str
    height_cm: float
    weight_kg: float
    bmi: float
    age: int

    # 14 coupled body regions (cm)
    head_height_cm: float
    head_width_cm: float
    neck_cm: float
    neck_width_cm: float
    shoulder_cm: float
    shoulder_bideltoid_cm: float
    chest_cm: float
    waist_cm: float
    hip_cm: float
    hip_width_cm: float
    thigh_cm: float
    knee_cm: float
    calf_cm: float
    ankle_cm: float
    upper_arm_cm: float
    forearm_cm: float
    inseam_cm: float
    foot_length_cm: float

    # Coupled proportions & physiological ratios
    head_units: float
    shr: float
    whr: float
    thigh_hip_ratio: float
    upper_arm_to_chest_ratio: float
    forearm_to_upper_arm_ratio: float
    neck_to_head_width_ratio: float

    # Depth-to-width ratios (front vs side)
    chest_depth_ratio: float
    waist_depth_ratio: float
    hip_depth_ratio: float

    # Somatotype targets for MPFB2 macrodetails & morph mapping
    muscle_score: float
    fat_score: float

    # Vertical landmark anchors (cm from floor z = 0)
    landmarks_cm: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def measurement_dict(self) -> Dict[str, float]:
        """Return clean numeric measurement map compatible with scan/avatar APIs."""
        return {
            "height_cm": self.height_cm,
            "weight_kg": self.weight_kg,
            "chest_cm": self.chest_cm,
            "waist_cm": self.waist_cm,
            "hip_cm": self.hip_cm,
            "thigh_cm": self.thigh_cm,
            "knee_cm": self.knee_cm,
            "calf_cm": self.calf_cm,
            "ankle_cm": self.ankle_cm,
            "upper_arm_cm": self.upper_arm_cm,
            "forearm_cm": self.forearm_cm,
            "shoulder_cm": self.shoulder_cm,
            "neck_cm": self.neck_cm,
            "head_height_cm": self.head_height_cm,
            "inseam_cm": self.inseam_cm,
        }

    # Mapping-like convenience accessors so callers can use props.waist_cm OR props["waist_cm"]
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(self))

    def items(self) -> Iterable[Tuple[str, Any]]:
        return ((f.name, getattr(self, f.name)) for f in fields(self))

    def values(self) -> Iterable[Any]:
        return (getattr(self, f.name) for f in fields(self))

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


def _clean_observations(
    observations: Optional[Mapping[str, float]],
    declothing_offsets_cm: Optional[Mapping[str, float]],
) -> Dict[str, float]:
    if not observations:
        return {}
    cleaned: Dict[str, float] = {}
    offsets = declothing_offsets_cm or {}
    for k, raw in observations.items():
        val = _finite_float(raw)
        if val is None or val <= 0.0:
            continue
        off = _finite_float(offsets.get(k), 0.0) or 0.0
        # Also handle shorthand offset keys e.g. "waist" for "waist_cm"
        if off == 0.0 and k.endswith("_cm"):
            off = _finite_float(offsets.get(k[:-3]), 0.0) or 0.0
        val = val - max(0.0, off)
        if k in _CM_BOUNDS:
            lo, hi = _CM_BOUNDS[k]
            if val < lo * 0.5 or val > hi * 1.6:
                continue
            cleaned[k] = _clamp(val, lo, hi)
        else:
            cleaned[k] = val
    return cleaned


def _obs_weight(
    key: str,
    fusion_weights: Optional[Union[float, Mapping[str, float]]],
    supplied: set[str],
) -> float:
    if key in supplied:
        return 0.92
    if fusion_weights is None:
        return 0.30
    if isinstance(fusion_weights, Mapping):
        w = _finite_float(fusion_weights.get(key))
        if w is None and key.endswith("_cm"):
            w = _finite_float(fusion_weights.get(key[:-3]))
        if w is None:
            w = _finite_float(fusion_weights.get("default"), 0.25)
        return _clamp(w if w is not None else 0.25, 0.0, 1.0)
    w_scalar = _finite_float(fusion_weights, 0.25)
    return _clamp(w_scalar if w_scalar is not None else 0.25, 0.0, 1.0)


def compute_coupled_proportions(
    gender: str = "female",
    height_cm: float = 170.0,
    weight_kg: Optional[float] = None,
    age: Optional[int] = None,
    body_shape: Optional[str] = None,
    observations: Optional[Mapping[str, float]] = None,
    fusion_weights: Optional[Union[float, Mapping[str, float]]] = None,
    *,
    supplied_keys: Optional[Iterable[str]] = None,
    declothing_offsets_cm: Optional[Mapping[str, float]] = None,
) -> CoupledProportions:
    """Compute coupled ISO 7250 / ANSUR II / CAESAR 14-region human proportions.

    Args:
        gender: ``"male"`` or ``"female"``.
        height_cm: Standing stature in cm (clamped to ``[120, 230]``).
        weight_kg: Optional body weight in kg; inferred physiologically if omitted.
        age: Optional age in years (default 30).
        body_shape: One of ``slim``, ``athletic``, ``straight``, ``curvy``,
            ``broad``, ``plus_size`` (inferred from BMI/observations if ``None``).
        observations: Optional measured/silhouette values (e.g., ``waist_cm``,
            ``hip_cm``, ``chest_cm``, ``shoulder_cm``, ``thigh_cm``, ``inseam_cm``,
            ``depth_ratio`` / ``waist_depth_ratio`` / ``hip_depth_ratio``).
        fusion_weights: Scalar ``[0, 1]`` or per-region mapping controlling how
            strongly ``observations`` pull each region vs. coupled priors.
        supplied_keys: Measurement keys explicitly entered by the user (high weight,
            still subject to hard physiological bounds).
        declothing_offsets_cm: Optional garment air-gap ease (cm) to subtract from
            ``observations`` prior to fusion.
    """
    g = normalize_gender(gender)
    male = g == "male"
    h_raw = _finite_float(height_cm, 170.0)
    if h_raw is None or h_raw <= 0.0:
        h_raw = 170.0
    h = _clamp(h_raw, 120.0, 230.0)

    age_val = _finite_float(age, 30.0)
    age_int = int(round(_clamp(age_val if age_val is not None else 30.0, 16.0, 95.0)))

    supplied = set(supplied_keys or ())
    obs = _clean_observations(observations, declothing_offsets_cm)

    # Resolve body_shape and weight_kg coherently
    w_in = _finite_float(weight_kg)
    if w_in is not None and w_in > 0.0:
        w_kg = _clamp(w_in, 30.0, 250.0)
        bmi_initial = w_kg / ((h / 100.0) ** 2)
        if body_shape:
            shape = normalize_body_shape(body_shape)
        else:
            obs_whr = None
            if "waist_cm" in obs and "hip_cm" in obs and obs["hip_cm"] > 1.0:
                raw_obs_whr = obs["waist_cm"] / obs["hip_cm"]
                obs_whr = _clamp(raw_obs_whr, 0.76 if male else 0.65, 1.02 if male else 0.92)
            shape = infer_body_shape(g, bmi_initial, whr=obs_whr)
            obs_depth_r = _finite_float(obs.get("depth_ratio"))
            if obs_depth_r is not None and obs_depth_r <= 0.62 and shape == "broad" and bmi_initial < 27.5:
                shape = "straight"
    else:
        shape = normalize_body_shape(body_shape) if body_shape else "straight"
        if body_shape is None and obs:
            # Infer rough shape from observations before estimating weight
            ref_h = (h / 170.0) ** 0.58
            r_hip = obs.get("hip_cm", (95.5 if male else 96.0) * ref_h)
            r_waist = obs.get("waist_cm", (81.5 if male else 71.0) * ref_h)
            est_bmi = _clamp(22.0 * ((r_hip / ((95.5 if male else 96.0) * ref_h)) ** 1.85), 16.5, 42.0)
            shape = infer_body_shape(g, est_bmi, whr=r_waist / max(1.0, r_hip))
        w_kg = estimate_weight_kg(g, h, shape if body_shape or obs else None, obs)

    bmi_raw = w_kg / ((h / 100.0) ** 2)
    bmi = _clamp(bmi_raw, 15.0, 50.0)
    prior = BODY_SHAPE_PRIORS[g][shape]

    # 1. Sub-linear head height & cranial breadth (Section 3.2.A)
    # Taller adults naturally have higher head-units (7.0-7.8 target, [6.8, 8.2] hard bound).
    head_base = (22.8 if male else 22.3) + 0.090 * (h - 168.0)
    head_height_cm = _clamp(head_base, h / 7.80, h / 7.00)
    head_width_cm = head_height_cm * (0.675 if male else 0.655)
    head_units = h / head_height_cm

    # 2. Somatotype fat & muscle modulation from BMI + body_shape + age
    age_over_30 = max(0.0, age_int - 30.0) / 40.0  # 0 at <=30, ~0.5 at 50
    age_muscle_decay = max(0.0, age_int - 40.0) / 50.0 * 0.08
    bmi_norm = _clamp((bmi - 18.5) / 17.5, 0.0, 1.35)
    fat_score = _clamp(0.45 * prior["fat"] + 0.55 * _clamp((bmi - 17.0) / 21.0, 0.05, 1.0), 0.06, 1.0)
    muscle_score = _clamp(
        prior["muscle"] + (0.06 if bmi >= 23.0 and shape in ("athletic", "broad") else 0.0) - age_muscle_decay,
        0.10,
        1.0,
    )

    # 3. Torso priors (chest, waist, hip) scaled sub-isometrically with height & sqrt(BMI)
    h_girth_scale = (h / 170.0) ** 0.58
    bmi_ratio = _clamp(bmi / 22.0, 0.65, 2.20)
    mass_scale = math.sqrt(bmi_ratio)

    if male:
        base_hip = 92.5 * h_girth_scale * (0.98 + 0.04 * fat_score) * (mass_scale ** 0.88)
        base_chest = 96.5 * h_girth_scale * (0.97 + 0.11 * muscle_score + 0.03 * fat_score) * (mass_scale ** 0.94)
    else:
        base_hip = 96.0 * h_girth_scale * (0.96 + 0.09 * fat_score) * (mass_scale ** 0.94)
        base_chest = 88.5 * h_girth_scale * (0.96 + 0.08 * fat_score + 0.05 * muscle_score) * (mass_scale ** 0.92)

    # Target WHR blends somatotype prior with BMI & mild age visceral shift
    bmi_whr_shift = (0.08 if male else 0.055) * _clamp((bmi - prior["bmi_prior"]) / 10.0, -0.8, 1.2)
    age_whr_shift = (0.025 if male else 0.018) * age_over_30
    target_whr = prior["whr"] + bmi_whr_shift + age_whr_shift
    target_whr = _clamp(target_whr, 0.78 if male else 0.66, 1.04 if male else 0.94)
    base_waist = base_hip * target_whr

    # 4. Depth ratios (front vs side profile, clamped to Section 3.2.B)
    obs_depth = _finite_float(obs.get("depth_ratio"))
    base_chest_d = (0.71 if male else 0.70) + 0.04 * fat_score + 0.02 * muscle_score
    base_waist_d = (0.74 if male else 0.71) + 0.08 * fat_score
    base_hip_d = (0.71 if male else 0.66) + 0.05 * fat_score

    chest_depth_ratio = _clamp(
        _finite_float(obs.get("chest_depth_ratio"), obs_depth) or base_chest_d,
        0.62,
        0.84,
    )
    waist_depth_ratio = _clamp(
        _finite_float(obs.get("waist_depth_ratio"), obs_depth) or base_waist_d,
        0.66,
        0.86,
    )
    hip_depth_ratio = _clamp(
        _finite_float(obs.get("hip_depth_ratio"), obs_depth) or base_hip_d,
        0.62,
        0.84,
    )
    if obs_depth is not None:
        w_d = _obs_weight("depth_ratio", fusion_weights, supplied)
        chest_depth_ratio = _clamp((1.0 - w_d) * base_chest_d + w_d * chest_depth_ratio, 0.62, 0.84)
        waist_depth_ratio = _clamp((1.0 - w_d) * base_waist_d + w_d * waist_depth_ratio, 0.66, 0.86)
        hip_depth_ratio = _clamp((1.0 - w_d) * base_hip_d + w_d * hip_depth_ratio, 0.62, 0.84)

    # 5. Fuse torso observations safely (outlier-guarded)
    def fuse_region(key: str, prior_val: float, max_rel_dev: float = 0.28) -> float:
        if key not in obs:
            return prior_val
        w = _obs_weight(key, fusion_weights, supplied)
        if w <= 0.0:
            return prior_val
        raw_val = obs[key]
        if key not in supplied:
            raw_val = _clamp(raw_val, prior_val * (1.0 - max_rel_dev), prior_val * (1.0 + max_rel_dev))
        return (1.0 - w) * prior_val + w * raw_val

    chest_cm = fuse_region("chest_cm", base_chest)
    hip_cm = fuse_region("hip_cm", base_hip)
    waist_cm = fuse_region("waist_cm", base_waist)

    # Enforce physiological WHR bounds post-fusion
    whr_lo = 0.78 if male else 0.66
    whr_hi = 1.05 if male else 0.94
    waist_cm = _clamp(waist_cm, hip_cm * whr_lo, hip_cm * whr_hi)
    whr = waist_cm / max(1.0, hip_cm)

    # Coupling factor reflecting how much fused torso differs from straight baseline
    torso_tissue_factor = (
        0.40 * (chest_cm / max(1.0, base_chest))
        + 0.35 * (hip_cm / max(1.0, base_hip))
        + 0.25 * (waist_cm / max(1.0, base_waist))
    )
    torso_tissue_factor = _clamp(torso_tissue_factor, 0.82, 1.24)

    # 6. Shoulders & SHR (Section 3.2.B #4 & Section 3.2.C)
    hip_width_cm = _width_from_circumference(hip_cm, hip_depth_ratio)
    # High BMI slightly softens extreme shoulder-to-hip ratio unless broad/athletic
    bmi_shr_adj = -0.03 * _clamp((bmi - 26.0) / 12.0, 0.0, 1.0)
    target_shr = prior["shr"] + bmi_shr_adj
    if male:
        min_male_shr = 1.12 if (shape == "plus_size" and bmi > 36.0) else 1.16
        target_shr = _clamp(target_shr, min_male_shr, 1.40)
    else:
        min_male_shr = 0.88
        target_shr = _clamp(target_shr, 0.90, 1.14)

    base_shoulder = target_shr * hip_width_cm
    shoulder_cm = fuse_region("shoulder_cm", base_shoulder, max_rel_dev=0.18)

    # Hard SHR enforcement after observation fusion
    shr = shoulder_cm / max(1.0, hip_width_cm)
    if male:
        shr_lo = 1.12 if (shape == "plus_size" and bmi > 36.0) else 1.16
        shr_hi = 1.42
    else:
        shr_lo = 0.88
        shr_hi = 1.16
    shr = _clamp(shr, shr_lo, shr_hi)
    shoulder_cm = shr * hip_width_cm

    # Ensure male chest accommodates broad shoulders coherently
    if male and chest_cm < shoulder_cm * 2.02:
        chest_cm = max(chest_cm, shoulder_cm * 2.02)

    # 7. Neck (coupled to BMI + muscle + chest, Section 3.2.B #3)
    neck_frac_base = (0.218 if male else 0.186) + (0.018 if male else 0.014) * bmi_norm + (0.012 if male else 0.006) * muscle_score
    base_neck = h * neck_frac_base * (0.65 + 0.35 * torso_tissue_factor)
    neck_cm = fuse_region("neck_cm", base_neck, max_rel_dev=0.15)
    # Hard neck bounds: sex stature fraction AND neck_width / head_width in [0.68, 0.96]
    neck_stature_lo = (0.205 if male else 0.175) * h
    neck_stature_hi = (0.255 if male else 0.215) * h
    neck_ellipse_k = _ellipse_circumference_factor(0.95)
    neck_head_lo = 0.68 * head_width_cm * neck_ellipse_k
    neck_head_hi = 0.96 * head_width_cm * neck_ellipse_k
    neck_lo = max(neck_stature_lo, neck_head_lo)
    neck_hi = min(neck_stature_hi, neck_head_hi)
    if neck_lo > neck_hi:
        # Stature bounds always govern if extreme height edge occurs; clamp softly toward head band
        neck_cm = _clamp(neck_cm, neck_stature_lo, neck_stature_hi)
    else:
        neck_cm = _clamp(neck_cm, neck_lo, neck_hi)
    neck_width_cm = _width_from_circumference(neck_cm, 0.95)

    # 8. Upper Arms & Forearms (coupled to chest + BMI + muscle, Section 3.2.B #8 & #9)
    if male:
        arm_ratio_prior = 0.305 + 0.032 * muscle_score + 0.025 * fat_score
        arm_ratio_lo, arm_ratio_hi = 0.28, 0.38
    else:
        arm_ratio_prior = 0.285 + 0.015 * muscle_score + 0.035 * fat_score
        arm_ratio_lo, arm_ratio_hi = 0.26, 0.36
    base_upper_arm = chest_cm * _clamp(arm_ratio_prior, arm_ratio_lo, arm_ratio_hi)
    upper_arm_cm = fuse_region("upper_arm_cm", base_upper_arm, max_rel_dev=0.18)
    # Hard arm coupling bounds: never twig arms, never balloon arms
    upper_arm_cm = _clamp(upper_arm_cm, chest_cm * arm_ratio_lo, chest_cm * arm_ratio_hi)
    upper_arm_cm = _clamp(upper_arm_cm, chest_cm * 0.25, chest_cm * 0.42)

    forearm_ratio_target = (0.84 if male else 0.81) + 0.02 * (muscle_score - fat_score)
    forearm_ratio_target = _clamp(forearm_ratio_target, 0.77, 0.88)
    base_forearm = upper_arm_cm * forearm_ratio_target
    forearm_cm = fuse_region("forearm_cm", base_forearm, max_rel_dev=0.15)
    forearm_cm = _clamp(forearm_cm, upper_arm_cm * 0.76, upper_arm_cm * 0.89)

    shoulder_bideltoid_cm = shoulder_cm * (1.13 if male else 1.10) + (upper_arm_cm / math.pi) * 0.35

    # 9. Thighs, Knees, Calves & Ankles (coupled to hip + BMI + monotonic taper)
    if male:
        thigh_hip_prior = 0.565 + 0.025 * muscle_score + 0.022 * fat_score
        thigh_hip_lo, thigh_hip_hi = 0.52, 0.63
    else:
        thigh_hip_prior = 0.580 + 0.015 * muscle_score + 0.035 * fat_score
        thigh_hip_lo, thigh_hip_hi = 0.53, 0.64
    base_thigh = hip_cm * _clamp(thigh_hip_prior, thigh_hip_lo, thigh_hip_hi)
    thigh_cm = fuse_region("thigh_cm", base_thigh, max_rel_dev=0.18)
    # HARD CAP: thigh_cm <= 0.65 * hip_cm (eliminates balloon thighs permanently)
    thigh_cm = _clamp(thigh_cm, hip_cm * 0.48, hip_cm * 0.65)

    # Ankle: stature-anchored + mild BMI scaling
    ankle_frac = (0.130 if male else 0.122) * (0.94 + 0.10 * _clamp((bmi - 17.0) / 18.0, 0.0, 1.0))
    base_ankle = h * ankle_frac * (0.75 + 0.25 * torso_tissue_factor)
    ankle_cm = fuse_region("ankle_cm", base_ankle, max_rel_dev=0.14)
    ankle_cm = _clamp(ankle_cm, h * 0.108, min(h * 0.158, thigh_cm * 0.52))

    # Calf: coupled to thigh & BMI & muscle
    calf_ratio = (0.635 if male else 0.625) + 0.025 * muscle_score - 0.015 * fat_score
    base_calf = thigh_cm * _clamp(calf_ratio, 0.57, 0.70)
    calf_cm = fuse_region("calf_cm", base_calf, max_rel_dev=0.16)
    # Ensure calf stays cleanly between ankle and thigh
    calf_lo = max(ankle_cm * 1.18, thigh_cm * 0.54)
    calf_hi = min(thigh_cm * 0.75, thigh_cm - 3.0)
    if calf_lo > calf_hi:
        calf_cm = 0.5 * (calf_lo + calf_hi)
    else:
        calf_cm = _clamp(calf_cm, calf_lo, calf_hi)

    # Knee: smooth transition between thigh and calf; strictly thigh > knee > calf*0.95 > ankle
    base_knee = thigh_cm * (0.685 if male else 0.675) + 0.04 * (calf_cm - base_calf)
    knee_cm = fuse_region("knee_cm", base_knee, max_rel_dev=0.14)
    knee_lo = max(calf_cm * 0.97, ankle_cm * 1.25)
    knee_hi = thigh_cm * 0.88
    if knee_lo >= knee_hi:
        # Re-adjust calf slightly downward if very high calf pushed knee_lo above thigh*0.88
        calf_cm = min(calf_cm, (thigh_cm * 0.86) / 0.97)
        knee_lo = max(calf_cm * 0.97, ankle_cm * 1.25)
    knee_cm = _clamp(knee_cm, knee_lo, knee_hi)

    # 10. Inseam & Foot length (Section 3.2.A)
    inseam_frac = 0.470 if male else 0.464
    # Subtle soft-tissue drop at higher BMI
    inseam_frac -= 0.008 * _clamp((bmi - 24.0) / 14.0, 0.0, 1.0)
    if "inseam_frac" in obs:
        w_in_f = _obs_weight("inseam_cm", fusion_weights, supplied)
        obs_ifrac = _clamp(obs["inseam_frac"], 0.42, 0.50)
        inseam_frac = (1.0 - w_in_f) * inseam_frac + w_in_f * obs_ifrac
    base_inseam = h * inseam_frac
    inseam_cm = fuse_region("inseam_cm", base_inseam, max_rel_dev=0.10)
    inseam_cm = _clamp(inseam_cm, h * 0.42, h * 0.50)

    foot_length_cm = h * (0.152 if male else 0.148)

    # 11. Vertical anatomical landmarks (cm from floor z=0)
    bust_frac = 0.730 if male else (0.722 - 0.007 * _clamp((bmi - 22.0) / 14.0, 0.0, 1.0) - 0.006 * age_over_30)
    landmarks_cm = {
        "floor_cm": 0.0,
        "ankle_cm": round(h * (0.045 if male else 0.042), 2),
        "calf_cm": round(h * (0.212 if male else 0.208), 2),
        "knee_cm": round(h * (0.285 if male else 0.280), 2),
        "crotch_cm": round(inseam_cm, 2),
        "hip_cm": round(h * (0.518 if male else 0.515), 2),
        "iliac_crest_cm": round(h * (0.588 if male else 0.592), 2),
        "waist_cm": round(h * (0.620 if male else 0.626), 2),
        "chest_cm": round(h * bust_frac, 2),
        "acromion_cm": round(h * (0.816 if male else 0.812), 2),
        "neck_base_cm": round(h * (0.818 if male else 0.820), 2),
        "chin_cm": round(h - head_height_cm, 2),
        "eye_line_cm": round(h - 0.50 * head_height_cm, 2),
        "crown_cm": round(h, 2),
        "elbow_cm": round(h * (0.630 if male else 0.632), 2),
        "wrist_cm": round(h * (0.484 if male else 0.486), 2),
        "fingertip_cm": round(h * (0.376 if male else 0.378), 2),
    }

    # Final rounded outputs (preserving strict monotonic & ratio invariants after rounding)
    def _ceil1(v: float) -> float:
        return math.ceil(v * 10.0 - 1e-9) / 10.0

    def _floor1(v: float) -> float:
        return math.floor(v * 10.0 + 1e-9) / 10.0

    h_out = round(h, 1)
    w_out = round(w_kg, 1)
    bmi_out = round(w_out / ((h_out / 100.0) ** 2), 2)
    head_h_out = round(_clamp(head_height_cm, h_out / 7.80, h_out / 7.00), 2)
    head_w_out = round(head_h_out * (0.675 if male else 0.655), 2)

    hip_out = round(hip_cm, 1)
    waist_lo_r = _ceil1(hip_out * whr_lo)
    waist_hi_r = _floor1(hip_out * whr_hi)
    waist_out = round(_clamp(waist_cm, waist_lo_r, max(waist_lo_r, waist_hi_r)), 1)
    chest_out = round(chest_cm, 1)

    hip_w_out = round(_width_from_circumference(hip_out, hip_depth_ratio), 2)
    sh_lo_r = _ceil1(hip_w_out * shr_lo)
    sh_hi_r = _floor1(hip_w_out * shr_hi)
    shoulder_out = round(_clamp(shoulder_cm, sh_lo_r, max(sh_lo_r, sh_hi_r)), 1)
    if male and chest_out < round(shoulder_out * 2.02, 1):
        chest_out = round(shoulder_out * 2.02, 1)

    thigh_lo_r = _ceil1(hip_out * 0.48)
    thigh_hi_r = _floor1(hip_out * 0.65)
    thigh_out = round(_clamp(thigh_cm, thigh_lo_r, max(thigh_lo_r, thigh_hi_r)), 1)

    ankle_hi_r = _floor1(thigh_out * 0.52)
    ankle_out = round(_clamp(ankle_cm, _ceil1(h_out * 0.105), max(_ceil1(h_out * 0.105), ankle_hi_r)), 1)

    calf_lo_r = max(_ceil1(ankle_out * 1.15), _ceil1(thigh_out * 0.52))
    calf_hi_r = min(_floor1(thigh_out * 0.76), round(thigh_out - 2.5, 1))
    calf_out = round(_clamp(calf_cm, calf_lo_r, max(calf_lo_r, calf_hi_r)), 1)

    knee_lo_r = max(_ceil1(calf_out * 0.96), _ceil1(ankle_out * 1.20))
    knee_hi_r = round(thigh_out - 0.5, 1)
    if knee_lo_r > knee_hi_r:
        calf_out = _floor1(knee_hi_r / 0.97)
        knee_lo_r = max(_ceil1(calf_out * 0.96), _ceil1(ankle_out * 1.20))
    knee_out = round(_clamp(knee_cm, knee_lo_r, max(knee_lo_r, knee_hi_r)), 1)

    arm_lo_r = _ceil1(chest_out * (0.28 if male else 0.26))
    arm_hi_r = _floor1(chest_out * (0.38 if male else 0.36))
    upper_arm_out = round(_clamp(upper_arm_cm, arm_lo_r, max(arm_lo_r, arm_hi_r)), 1)

    fa_lo_r = _ceil1(upper_arm_out * 0.76)
    fa_hi_r = _floor1(upper_arm_out * 0.89)
    forearm_out = round(_clamp(forearm_cm, fa_lo_r, max(fa_lo_r, fa_hi_r)), 1)

    neck_lo_r = _ceil1((0.205 if male else 0.175) * h_out)
    neck_hi_r = _floor1((0.255 if male else 0.215) * h_out)
    neck_out = round(_clamp(neck_cm, neck_lo_r, max(neck_lo_r, neck_hi_r)), 1)
    neck_w_out = round(_width_from_circumference(neck_out, 0.95), 2)
    inseam_out = round(inseam_cm, 1)
    foot_out = round(foot_length_cm, 1)
    bideltoid_out = round(shoulder_out * (1.13 if male else 1.10) + (upper_arm_out / math.pi) * 0.35, 1)

    return CoupledProportions(
        gender=g,
        body_shape=shape,
        height_cm=h_out,
        weight_kg=w_out,
        bmi=bmi_out,
        age=age_int,
        head_height_cm=head_h_out,
        head_width_cm=head_w_out,
        neck_cm=neck_out,
        neck_width_cm=neck_w_out,
        shoulder_cm=shoulder_out,
        shoulder_bideltoid_cm=bideltoid_out,
        chest_cm=chest_out,
        waist_cm=waist_out,
        hip_cm=hip_out,
        hip_width_cm=hip_w_out,
        thigh_cm=thigh_out,
        knee_cm=knee_out,
        calf_cm=calf_out,
        ankle_cm=ankle_out,
        upper_arm_cm=upper_arm_out,
        forearm_cm=forearm_out,
        inseam_cm=inseam_out,
        foot_length_cm=foot_out,
        head_units=round(h_out / head_h_out, 2),
        shr=round(shoulder_out / max(1.0, hip_w_out), 3),
        whr=round(waist_out / max(1.0, hip_out), 3),
        thigh_hip_ratio=round(thigh_out / max(1.0, hip_out), 3),
        upper_arm_to_chest_ratio=round(upper_arm_out / max(1.0, chest_out), 3),
        forearm_to_upper_arm_ratio=round(forearm_out / max(1.0, upper_arm_out), 3),
        neck_to_head_width_ratio=round(neck_w_out / max(1.0, head_w_out), 3),
        chest_depth_ratio=round(chest_depth_ratio, 3),
        waist_depth_ratio=round(waist_depth_ratio, 3),
        hip_depth_ratio=round(hip_depth_ratio, 3),
        muscle_score=round(muscle_score, 3),
        fat_score=round(fat_score, 3),
        landmarks_cm=landmarks_cm,
    )
