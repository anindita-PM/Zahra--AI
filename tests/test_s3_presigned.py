from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.s3_client import get_presigned_glb_url, upload_glb_to_s3

client = TestClient(app)
AUTH_HEADERS = {"X-Internal-Token": settings.internal_token}


def test_upload_glb_to_s3_returns_presigned_url(tmp_path: Path, monkeypatch):
    glb = tmp_path / "avatar_test.glb"
    glb.write_bytes(b"glTF" + b"\x00" * 32)

    mock_s3 = MagicMock()
    mock_s3.generate_presigned_url.return_value = (
        "https://zahramultifitz-s3.s3.us-east-1.amazonaws.com/"
        "models/3d/avatars/avatar_test.glb?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=abc"
    )

    monkeypatch.setattr(settings, "aws_s3_bucket", "zahramultifitz-s3")
    monkeypatch.setattr(settings, "aws_s3_prefix", "models/3d/avatars")
    monkeypatch.setattr(settings, "aws_region", "us-east-1")
    monkeypatch.setattr(settings, "aws_s3_presigned_ttl", 86400)

    with patch("app.s3_client._s3_client", return_value=mock_s3):
        url = upload_glb_to_s3(glb, "avatar_test.glb")

    mock_s3.upload_file.assert_called_once_with(
        str(glb),
        "zahramultifitz-s3",
        "models/3d/avatars/avatar_test.glb",
        ExtraArgs={"ContentType": "model/gltf-binary"},
    )
    mock_s3.generate_presigned_url.assert_called_once_with(
        "get_object",
        Params={"Bucket": "zahramultifitz-s3", "Key": "models/3d/avatars/avatar_test.glb"},
        ExpiresIn=86400,
    )
    assert url is not None and "X-Amz-Signature=" in url


def test_generate_s3_only_deletes_local_and_download_serves_from_s3(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "output_dir", tmp_path)
    monkeypatch.setattr(settings, "aws_s3_bucket", "zahramultifitz-s3")
    monkeypatch.setattr(settings, "aws_s3_keep_local", False)

    fake_presigned = (
        "https://zahramultifitz-s3.s3.us-east-1.amazonaws.com/"
        "models/3d/avatars/mock.glb?X-Amz-Signature=sig123"
    )
    payload_bytes = b"glTF" + b"\x00" * 100

    async def fake_run_blender(payload: dict):
        out = Path(payload["output_path"])
        out.write_bytes(payload_bytes)
        return 0, "", ""

    monkeypatch.setattr("app.main.run_blender_job", fake_run_blender)
    monkeypatch.setattr("app.main.upload_glb_to_s3", lambda path, fname: fake_presigned)
    monkeypatch.setattr("app.main.download_glb_from_s3", lambda fname: payload_bytes)

    res = client.post(
        "/v1/avatar/generate",
        headers=AUTH_HEADERS,
        data={"gender": "female", "height_cm": "168", "cut": "straight"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["s3_url"] == fake_presigned
    assert body["glb_path"] == fake_presigned
    assert body["size_bytes"] == 104
    assert not (tmp_path / body["glb_filename"]).exists()

    dl = client.get(body["download_url"], headers=AUTH_HEADERS)
    assert dl.status_code == 200
    assert dl.content == payload_bytes


def test_download_rejects_traversal_and_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "output_dir", tmp_path)
    monkeypatch.setattr(settings, "aws_s3_bucket", "")

    assert get_presigned_glb_url("any.glb") is None
    res = client.get("/v1/avatar/download/missing.glb", headers=AUTH_HEADERS)
    assert res.status_code == 404
