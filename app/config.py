from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    blender_bin: str = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    internal_token: str = "dev-secret-change-me"
    max_concurrent_jobs: int = 2
    blender_timeout_sec: int = 90
    enable_face_parsing: bool = False
    enable_3ddfa: bool = False

    templates_dir: Path = Path(
        r"c:\laragon\www\MultiFitz_Zahra_backend\public\storage\avatars\3d\templates"
    )
    output_dir: Path = Path(r"C:\Python\multifitz_3d_worker\outputs")

    aws_s3_bucket: str = ""
    aws_s3_prefix: str = "models/3d/avatars"
    aws_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_s3_presigned_ttl: int = 86400
    aws_s3_keep_local: bool = False


settings = Settings()
