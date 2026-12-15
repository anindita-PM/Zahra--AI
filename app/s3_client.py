from pathlib import Path
from typing import Optional
import boto3
from botocore.config import Config
from app.config import settings


def _s3_client():
    return boto3.client(
        "s3",
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id or None,
        aws_secret_access_key=settings.aws_secret_access_key or None,
        config=Config(signature_version="s3v4"),
    )


def _s3_key(s3_filename: str) -> str:
    prefix = settings.aws_s3_prefix.strip("/")
    return f"{prefix}/{s3_filename}" if prefix else s3_filename


def get_presigned_glb_url(
    s3_filename: str, expires_in: Optional[int] = None, client=None
) -> Optional[str]:
    """Generate a SigV4 presigned GET URL for an uploaded .glb object in S3."""
    if not settings.aws_s3_bucket:
        return None
    ttl = expires_in if expires_in is not None else settings.aws_s3_presigned_ttl
    ttl = max(60, int(ttl))
    s3 = client or _s3_client()
    return s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": settings.aws_s3_bucket, "Key": _s3_key(s3_filename)},
        ExpiresIn=ttl,
    )


def upload_glb_to_s3(local_path: Path, s3_filename: str) -> Optional[str]:
    """Upload a generated .glb to S3 and return a SigV4 presigned GET URL."""
    if not settings.aws_s3_bucket:
        return None

    client = _s3_client()
    client.upload_file(
        str(local_path),
        settings.aws_s3_bucket,
        _s3_key(s3_filename),
        ExtraArgs={"ContentType": "model/gltf-binary"},
    )
    return get_presigned_glb_url(s3_filename, client=client)


def download_glb_from_s3(s3_filename: str, client=None) -> Optional[bytes]:
    """Download an uploaded .glb object from S3 when local disk files are not retained."""
    if not settings.aws_s3_bucket:
        return None
    s3 = client or _s3_client()
    try:
        obj = s3.get_object(Bucket=settings.aws_s3_bucket, Key=_s3_key(s3_filename))
        return obj["Body"].read()
    except Exception:
        return None
