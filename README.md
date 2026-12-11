# MultiFitz 3D Avatar Worker (Python + Headless Blender)

Standalone FastAPI + Headless Blender worker for generating user-specific `.glb` 3D avatars and optional 360° turntable frames without 3rd-party 3D APIs.

## Setup (Windows)

```powershell
cd C:\Python\multifitz_3d_worker
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Server

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8090
```

## Run Onboarding Flow Tests

```powershell
pytest -v tests/test_onboarding_flow.py
```

## Laravel Integration

See `laravel_bridge/Python3dWorkerClient.php.example` for the HTTP contract (`X-Internal-Token`, `/v1/body-scan/analyze`, `/v1/avatar/generate`, `/v1/avatar/download/{filename}`).

## Documentation

- [`docs/TECHNICAL_AND_SETUP_GUIDE.md`](docs/TECHNICAL_AND_SETUP_GUIDE.md) — full installation, prerequisites (Git LFS, Python, Blender 5.3.0, MPFB2 2.0.18), `.env` reference, architecture, and HTTP API specification.
- [`docs/frontend_viewer_contract.md`](docs/frontend_viewer_contract.md) — Three.js / `<model-viewer>` lighting, camera, and glTF 2.0 contract.
