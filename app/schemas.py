from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class Measurements(BaseModel):
    height_cm: float = Field(default=170.0, ge=120.0, le=230.0)
    weight_kg: Optional[float] = Field(default=None, ge=30.0, le=250.0)
    waist_cm: float = Field(default=78.0, ge=45.0, le=180.0)
    hip_cm: float = Field(default=96.0, ge=55.0, le=190.0)
    chest_cm: float = Field(default=92.0, ge=55.0, le=180.0)
    thigh_cm: Optional[float] = Field(default=None, ge=30.0, le=110.0)
    inseam_cm: Optional[float] = Field(default=None, ge=50.0, le=110.0)


class BodyScanAnalyzeResponse(BaseModel):
    status: str = "ok"
    estimated_measurements: Dict[str, float]
    body_shape: str
    skin_tone_hex: str
    fitzpatrick_type: Optional[int] = None
    detected_outfit: Optional[Dict[str, Any]] = None
    pose_quality: Optional[Dict[str, Any]] = None
    anthropometry_report: Optional[Dict[str, Any]] = None
    extracted_colors: Dict[str, str]
    confidence_score: float


class AvatarGenerateResponse(BaseModel):
    status: str = "ok"
    job_id: str
    gender: str
    cut: str
    category: Optional[str] = None
    elapsed_sec: float
    glb_filename: str
    glb_path: str
    download_url: str
    s3_url: Optional[str] = None
    size_bytes: int
    mode: str = "photo_3d"
    clothing_mode: Optional[str] = None
    colors_applied: Dict[str, str]
    measurements_applied: Dict[str, float]
    fit_metrics: Optional[Dict[str, Any]] = None
    detected_outfit: Optional[Dict[str, Any]] = None
    anthropometry_report: Optional[Dict[str, Any]] = None
    showcase: Optional[Dict[str, Any]] = None
