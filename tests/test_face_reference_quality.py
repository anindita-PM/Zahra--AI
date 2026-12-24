import pytest

from app import vision_analyzer


@pytest.mark.parametrize(
    ("rich_landmarks", "occluded", "yaw_deg", "usable"),
    [(True, False, 0, True), (False, False, 0, False),
     (True, True, 0, False), (True, False, 40, False)],
)
def test_face_reference_requires_clear_frontal_landmarks(rich_landmarks, occluded, yaw_deg, usable):
    landmarks = {
        "left_eye": [0.33, 0.60],
        "right_eye": [0.67, 0.60],
        "chin": [0.50, 0.27],
    }
    if rich_landmarks:
        landmarks["pts"] = {
            key: [0.5, 0.5] for key in vision_analyzer._FACIAL_LANDMARK_INDICES
        }
    quality = vision_analyzer._face_reference_quality(
        landmarks, {"yaw_deg": yaw_deg}, has_crop=True, occluded=occluded,
    )
    assert quality["usable"] is usable


@pytest.mark.parametrize("portrait_usable", [False, True])
def test_face_reference_quality_and_masks_follow_selected_photo(monkeypatch, portrait_usable):
    pixels = vision_analyzer.np.zeros((128, 128, 3), dtype=vision_analyzer.np.uint8)
    ok, encoded = vision_analyzer.cv2.imencode(".png", pixels)
    assert ok
    analysis_results = iter([
        {
            "face_crop_png": b"front crop",
            "face_parse_mask_png": b"front mask",
            "pose_quality": {"face_reference_quality": {"usable": True, "score": 0.70}},
        },
        {
            "face_crop_png": b"portrait crop",
            "face_parse_mask_png": None,
            "pose_quality": {
                "face_reference_quality": {"usable": portrait_usable, "score": 0.80},
            },
        },
    ])
    monkeypatch.setattr(vision_analyzer, "_analyze_decoded", lambda *args, **kwargs: next(analysis_results))

    result = vision_analyzer.analyze_user_photo(
        encoded.tobytes(), None, "female", {"height_cm": 170}, face_photo_bytes=encoded.tobytes(),
    )
    if portrait_usable:
        assert result["face_crop_png"] == b"portrait crop"
        assert result["face_parse_mask_png"] is None
        assert result["pose_quality"]["face_reference_quality"]["score"] == 0.80
    else:
        assert result["face_crop_png"] == b"front crop"
        assert result["face_parse_mask_png"] == b"front mask"
        assert result["pose_quality"]["face_reference_quality"]["score"] == 0.70


def test_sunglasses_portrait_can_update_hair_without_replacing_face(monkeypatch):
    pixels = vision_analyzer.np.zeros((128, 128, 3), dtype=vision_analyzer.np.uint8)
    ok, encoded = vision_analyzer.cv2.imencode(".png", pixels)
    assert ok
    body = {
        "face_crop_png": b"front crop",
        "selected_assets": {"hair_id": "textured_fringe_1a"},
        "detected_outfit": {"headwear_eyewear": "sunglasses"},
        "pose_quality": {"face_reference_quality": {"usable": False}},
    }
    portrait = {
        "face_crop_png": b"portrait crop",
        "selected_assets": {"hair_id": "long_curly"},
        "pose_quality": {
            "face_reference_quality": {
                "usable": False, "reason": "occluded_face", "landmark_count": 34,
            },
        },
    }
    results = iter((body, portrait))
    monkeypatch.setattr(vision_analyzer, "_analyze_decoded", lambda *args, **kwargs: next(results))

    result = vision_analyzer.analyze_user_photo(
        encoded.tobytes(), None, "male", {"height_cm": 175}, face_photo_bytes=encoded.tobytes(),
    )
    assert result["selected_assets"]["hair_id"] == "short_curly_3b"
    assert result["face_crop_png"] == b"front crop"
    assert result["pose_quality"]["face_reference"] == "portrait_unsuitable"
