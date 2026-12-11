from typing import Optional
from fastapi import Header, HTTPException
from app.config import settings


def verify_internal_token(x_internal_token: Optional[str] = Header(None)) -> None:
    if settings.internal_token and x_internal_token != settings.internal_token:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Internal-Token")
