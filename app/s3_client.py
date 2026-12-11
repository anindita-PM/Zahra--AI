from pathlib import Path
from typing import Optional
import boto3
from app.config import settings


def upload_glb_to_s3(local_path: Path, s3_filename: str) -> Optional[str]:
    if not settings.aws_s3_bucket:
        return None

    client = boto3.client(
        "s3",
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id or None,
        aws_secret_access_key=settings.aws_secret_access_key or None,
    )
    key = f"{settings.aws_s3_prefix.strip('/')}/{s3_filename}"
    client.upload_file(
        str(local_path),
        settings.aws_s3_bucket,
        key,
        ExtraArgs={"ContentType": "model/gltf-binary"},
    )
    return f"https://{settings.aws_s3_bucket}.s3.{settings.aws_region}.amazonaws.com/{key}"
