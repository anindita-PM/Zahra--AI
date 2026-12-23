"""Optional, clearly-labelled OpenAI studio showcase image generation."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Iterable

import httpx

from app.config import settings


class ShowcaseGenerationError(RuntimeError):
    """A safe error that can be returned without exposing provider details."""


def _clean_text(value: Any, fallback: str = "") -> str:
    text = str(value or "").strip().replace("_", " ")
    return " ".join(text.split())[:80] or fallback


def build_showcase_prompt(profile: dict[str, Any]) -> str:
    """Create a constrained editorial prompt from detected, not free-form, data."""
    outfit = profile.get("detected_outfit") if isinstance(profile.get("detected_outfit"), dict) else {}
    fit = profile.get("fit_options") if isinstance(profile.get("fit_options"), dict) else {}
    return (
        "Create one full-body, photorealistic e-commerce studio presentation of the same adult "
        "shown in the supplied reference photographs. Preserve their visible face, skin tone, hairstyle, "
        "body proportions, pose direction, and the actual garment colours and silhouettes from the references. "
        f"The outfit context is {_clean_text(outfit.get('top_archetype'), 'casual top')}, "
        f"{_clean_text(outfit.get('bottom_archetype'), 'bottoms')}, and "
        f"{_clean_text(outfit.get('footwear_archetype'), 'footwear')}; fit is "
        f"{_clean_text(fit.get('cut'), 'straight')} / {_clean_text(fit.get('length'), 'full length')}. "
        "Use a neutral relaxed standing pose, clean light-grey seamless studio background, soft realistic "
        "three-point lighting, natural fabric drape, and a subtle contact shadow. Keep the entire body and "
        "footwear in frame. Do not add text, logos, labels, mannequins, accessories, extra limbs, or a different outfit. "
        "This is a generative visual presentation and must not be represented as a measurement-grade body scan."
    )


def generate_showcase_image(
    output_path: Path,
    reference_images: Iterable[tuple[str, bytes, str]],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Generate one JPEG studio image from the submitted capture references.

    No call is made unless a caller selected ``showcase_mode=openai``. The source
    images are sent to OpenAI only for that request and the result is stored next
    to the generated GLB for the existing protected download flow.
    """
    api_key = settings.openai_api_key.strip()
    if not api_key:
        raise ShowcaseGenerationError("OpenAI showcase is not configured")

    references = [item for item in reference_images if item[1]]
    if not references:
        raise ShowcaseGenerationError("A front photo is required for an OpenAI showcase")

    files = [
        ("image[]", (name, data, media_type or "image/jpeg"))
        for name, data, media_type in references[:3]
    ]
    payload = {
        "model": settings.openai_showcase_model,
        "prompt": build_showcase_prompt(profile),
        "size": "1024x1536",
        "quality": settings.openai_showcase_quality,
        "output_format": "jpeg",
        "output_compression": "92",
        "moderation": "auto",
    }
    try:
        response = httpx.post(
            "https://api.openai.com/v1/images/edits",
            headers={"Authorization": f"Bearer {api_key}"},
            data=payload,
            files=files,
            timeout=httpx.Timeout(float(settings.openai_showcase_timeout_sec), connect=15.0),
        )
    except httpx.HTTPError as exc:
        raise ShowcaseGenerationError("OpenAI showcase request could not be completed") from exc

    if response.status_code >= 400:
        raise ShowcaseGenerationError("OpenAI could not generate the showcase image")
    try:
        encoded = (response.json().get("data") or [{}])[0].get("b64_json")
        image = base64.b64decode(encoded, validate=True) if encoded else b""
    except (TypeError, ValueError):
        image = b""
    if len(image) < 512:
        raise ShowcaseGenerationError("OpenAI returned an invalid showcase image")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(image)
    return {
        "provider": "openai",
        "model": settings.openai_showcase_model,
        "label": "AI-generated studio preview — not measurement-grade",
        "size_bytes": output_path.stat().st_size,
    }
