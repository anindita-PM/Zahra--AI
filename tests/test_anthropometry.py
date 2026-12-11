"""Comprehensive unit tests for ISO 7250 / ANSUR II coupled anthropometry solver."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.anthropometry import (  # noqa: E402
    BODY_SHAPES,
    CoupledProportions,
    compute_coupled_proportions,
    estimate_weight_kg,
    infer_body_shape,
    normalize_body_shape,
)


def _assert_physiological_bounds(p: CoupledProportions) -> None:
    d = p.to_dict()
    for k, v in d.items():
        if isinstance(v, (int, float)):
            assert math.isfinite(v), f"{k} is not finite: {v}"
            assert v > 0.0, f"{k} must be positive: {v}"
    for lk, lv in p.landmarks_cm.items():
        assert math.isfinite(lv), f"landmark {lk} not finite: {lv}"
        assert lv >= 0.0, f"landmark {lk} negative: {lv}"

    # 1. Head-to-body ratio (sub-linear head height)
    assert 6.8 <= p.head_units <= 8.2, f"head_units out of [6.8, 8.2]: {p.head_units}"
    assert 7.0 <= p.head_units <= 7.85, f"head_units outside target band: {p.head_units}"

    # 2. Thigh-to-hip hard cap (zero balloon thighs)
    assert p.thigh_cm <= 0.65 * p.hip_cm + 1e-6, f"balloon thigh: {p.thigh_cm} vs 0.65*{p.hip_cm}"
    assert p.thigh_hip_ratio <= 0.65, f"thigh_hip_ratio > 0.65: {p.thigh_hip_ratio}"

    # 3. Coupled upper-arm & forearm scaling (zero twig arms)
    assert 0.25 <= p.upper_arm_to_chest_ratio <= 0.42, f"arm/chest out of range: {p.upper_arm_to_chest_ratio}"
    assert 0.25 * p.chest_cm - 0.1 <= p.upper_arm_cm <= 0.42 * p.chest_cm + 0.1
    assert 0.76 <= p.forearm_to_upper_arm_ratio <= 0.89, f"forearm/arm out of range: {p.forearm_to_upper_arm_ratio}"

    # 4. Male SHR bound (>= 1.16, or >= 1.12 only for extreme plus_size BMI > 36)
    if p.gender == "male":
        min_shr = 1.12 if (p.body_shape == "plus_size" and p.bmi > 36.0) else 1.16
        assert p.shr >= min_shr, f"male SHR {p.shr} < {min_shr} (shape={p.body_shape}, bmi={p.bmi})"
    else:
        assert 0.88 <= p.shr <= 1.16, f"female SHR out of range: {p.shr}"

    # 5. Monotonic lower-limb taper: thigh > knee > calf*0.95 > ankle
    assert p.thigh_cm > p.knee_cm, f"thigh {p.thigh_cm} <= knee {p.knee_cm}"
    assert p.knee_cm > p.calf_cm * 0.95, f"knee {p.knee_cm} <= 0.95*calf {p.calf_cm}"
    assert p.calf_cm * 0.95 > p.ankle_cm, f"0.95*calf {p.calf_cm * 0.95} <= ankle {p.ankle_cm}"

    # 6. Neck bounds (no pencil neck)
    if p.gender == "male":
        assert 0.205 * p.height_cm - 0.1 <= p.neck_cm <= 0.255 * p.height_cm + 0.1
    else:
        assert 0.175 * p.height_cm - 0.1 <= p.neck_cm <= 0.215 * p.height_cm + 0.1
    assert 0.68 <= p.neck_to_head_width_ratio <= 0.96, f"neck/head_width out of range: {p.neck_to_head_width_ratio}"

    # 7. Waist depth-to-width ratio
    assert 0.66 <= p.waist_depth_ratio <= 0.86


@pytest.mark.parametrize("gender", ["male", "female"])
@pytest.mark.parametrize("body_shape", BODY_SHAPES)
@pytest.mark.parametrize("height_cm", [152.0, 166.0, 178.0, 194.0])
@pytest.mark.parametrize("weight_kg", [None, 46.0, 68.0, 92.0, 118.0])
def test_all_12_gender_shape_grid_bounds(gender, body_shape, height_cm, weight_kg):
    p = compute_coupled_proportions(
        gender=gender,
        height_cm=height_cm,
        weight_kg=weight_kg,
        body_shape=body_shape,
    )
    assert p.gender == gender
    assert p.body_shape == body_shape
    assert p.height_cm == height_cm
    _assert_physiological_bounds(p)


@pytest.mark.parametrize("gender", ["male", "female"])
def test_sublinear_head_height_scaling(gender):
    short = compute_coupled_proportions(gender=gender, height_cm=152.0, weight_kg=54.0, body_shape="straight")
    tall = compute_coupled_proportions(gender=gender, height_cm=194.0, weight_kg=88.0, body_shape="straight")
    assert tall.head_units > short.head_units
    assert tall.head_height_cm > short.head_height_cm
    # Sub-linear: height grew by 27.6%, head grew by much less (< 20%)
    assert (tall.head_height_cm / short.head_height_cm) < (tall.height_cm / short.height_cm)


@pytest.mark.parametrize("gender", ["male", "female"])
@pytest.mark.parametrize("body_shape", ["curvy", "broad", "plus_size"])
def test_coupled_bmi_scaling_prevents_twig_arms_and_pencil_necks(gender, body_shape):
    light = compute_coupled_proportions(gender=gender, height_cm=170.0, weight_kg=54.0, body_shape=body_shape)
    heavy = compute_coupled_proportions(gender=gender, height_cm=170.0, weight_kg=112.0, body_shape=body_shape)
    assert heavy.chest_cm > light.chest_cm
    assert heavy.waist_cm > light.waist_cm
    assert heavy.hip_cm > light.hip_cm
    assert heavy.upper_arm_cm > light.upper_arm_cm + 4.0
    assert heavy.forearm_cm > light.forearm_cm + 2.5
    assert heavy.neck_cm > light.neck_cm + 1.5
    assert heavy.calf_cm > light.calf_cm + 3.0
    assert heavy.thigh_cm > light.thigh_cm + 5.0
    _assert_physiological_bounds(light)
    _assert_physiological_bounds(heavy)


def test_noisy_oversized_and_adversarial_silhouette_observations():
    noisy_obs = {
        "chest_cm": 168.0,       # oversized hoodie inflation
        "waist_cm": 162.0,       # oversized hoodie inflation
        "hip_cm": 175.0,
        "thigh_cm": 108.0,       # balloon thigh outlier
        "upper_arm_cm": 11.0,    # twig arm outlier
        "neck_cm": 17.0,         # pencil neck outlier
        "calf_cm": 68.0,
        "knee_cm": 24.0,
        "ankle_cm": 39.0,
        "shoulder_cm": 22.0,     # collapsed shoulder outlier
        "depth_ratio": float("nan"),
    }
    for gender in ("male", "female"):
        for shape in BODY_SHAPES:
            p = compute_coupled_proportions(
                gender=gender,
                height_cm=172.0,
                weight_kg=None,
                body_shape=shape,
                observations=noisy_obs,
                fusion_weights=0.15,
                declothing_offsets_cm={"chest": 6.0, "waist": 8.0, "hip": 6.0},
            )
            _assert_physiological_bounds(p)


def test_supplied_extreme_balloon_thigh_still_clamped():
    p = compute_coupled_proportions(
        gender="female",
        height_cm=165.0,
        weight_kg=62.0,
        body_shape="curvy",
        observations={"hip_cm": 98.0, "thigh_cm": 89.0, "upper_arm_cm": 14.0},
        fusion_weights=1.0,
        supplied_keys=("hip_cm", "thigh_cm", "upper_arm_cm"),
    )
    _assert_physiological_bounds(p)
    assert p.thigh_cm <= 0.65 * p.hip_cm


def test_age_and_missing_weight_and_mapping_ergonomics():
    young = compute_coupled_proportions(gender="female", height_cm=168.0, weight_kg=None, age=22, body_shape="curvy")
    older = compute_coupled_proportions(gender="female", height_cm=168.0, weight_kg=None, age=58, body_shape="curvy")
    _assert_physiological_bounds(young)
    _assert_physiological_bounds(older)
    assert older.whr >= young.whr

    # Dataclass + Mapping duality
    assert young["waist_cm"] == young.waist_cm
    assert young.get("neck_cm") == young.neck_cm
    assert "head_height_cm" in young
    meas = young.measurement_dict()
    for req_key in (
        "height_cm",
        "weight_kg",
        "chest_cm",
        "waist_cm",
        "hip_cm",
        "thigh_cm",
        "knee_cm",
        "calf_cm",
        "ankle_cm",
        "upper_arm_cm",
        "forearm_cm",
        "shoulder_cm",
        "neck_cm",
        "head_height_cm",
        "inseam_cm",
    ):
        assert req_key in meas and meas[req_key] > 0.0

    # Aliases & inference helpers
    assert normalize_body_shape("hourglass") == "curvy"
    assert normalize_body_shape("balanced") == "straight"
    assert infer_body_shape("male", bmi=33.0) == "plus_size"
    assert estimate_weight_kg("male", 180.0, "athletic") > estimate_weight_kg("male", 180.0, "slim")
