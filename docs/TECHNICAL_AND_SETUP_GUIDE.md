# MultiFitz 3D Avatar Worker — Setup & Technical Guide

## 1. Overview & Verified Stack

**MultiFitz 3D Avatar Worker** (`FastAPI` app version `2.0.0`, located at `C:\Python\multifitz_3d_worker`) is a standalone CPU-only photo-to-3D body analysis and headless Blender MPFB2 360° `.glb` avatar generation service. It runs with zero GPU, zero Cycles/OpenGL rendering overhead, and zero external 3D APIs.

### Verified Development Stack

| Component | Verified Version / Value | Notes |
|---|---|---|
| **OS** | Windows | PowerShell commands below target Windows |
| **Python** | `3.13.7` | Virtual environment at `.venv` |
| **FastAPI / Uvicorn** | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0` | Service exposes `app.main:app` on port `8090` |
| **ONNX Runtime / MediaPipe** | `onnxruntime==1.32.0`, `mediapipe==1.2.3` | CPU execution (`CPUExecutionProvider`) |
| **Blender** | `5.3.0` | Default path: `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` |
| **MPFB2 Extension** | `mpfb` v`2.0.18` (`blender_version_min = 4.2.0`) | Installed as Blender extension (`bl_ext.user_default.mpfb` / `bl_ext.blender_org.mpfb`) |
| **Git LFS** | `3.2.0` | Tracks `models/`, `assets/mpfb2/`, `assets/cache/*.blend`, and `*.onnx` |

---

## 2. Prerequisites & Installation Checklist

### Step A: Git & Git LFS

Large binary model weights and MPFB2 assets are stored in **Git LFS** (configured in `.gitattributes`):
- `models/**` (~185.12 MB)
- `assets/mpfb2/**` (~528.96 MB)
- `assets/cache/*.blend` (part of ~2.69 MB cache directory)
- `*.onnx`

Install Git and Git LFS, then clone and pull LFS objects:

```powershell
git lfs install
git clone https://github.com/anindita-PM/Zahra--AI.git C:\Python\multifitz_3d_worker
cd C:\Python\multifitz_3d_worker
git lfs pull
```

> Verify that `models/segformer_b2_clothes.onnx` is ~104.94 MB on disk and not a ~130-byte Git LFS pointer text file.

### Step B: Python Environment & Dependencies

Create and activate the virtual environment, then install `requirements.txt` (verified on Python `3.13.7`):

```powershell
cd C:\Python\multifitz_3d_worker
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Exact dependencies declared in `requirements.txt`:
- `fastapi>=0.115.0`
- `uvicorn[standard]>=0.30.0`
- `python-multipart>=0.0.9`
- `pydantic>=2.0.0`
- `pydantic-settings>=2.4.0`
- `numpy>=1.26.0`
- `scipy>=1.13.0`
- `opencv-python-headless>=4.10.0`
- `pillow>=10.0.0`
- `boto3>=1.35.0`
- `httpx>=0.27.0`
- `pytest>=8.3.0`
- `onnxruntime==1.32.0`
- `mediapipe==1.2.3`

### Step C: Blender 5.3.0

1. Install **Blender 5.3.0** at `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` (or set `BLENDER_BIN` in `.env` to your install path).
2. Blender scripts (`blender_scripts/*.py`) execute inside Blender's own bundled Python (`bpy`, `bmesh`, `mathutils`, `numpy`). No extra `pip` packages need to be installed into Blender's Python (`cv2` in `blender_scripts/skin_pbr.py` is optional with graceful fallback).

### Step D: MPFB2 Blender Extension (`mpfb` v2.0.18)

1. Install the **MPFB** extension (`id = "mpfb"`, `version = "2.0.18"`, `http://static.makehumancommunity.org/mpfb.html`) via Blender **Edit → Preferences → Get Extensions** (search `MPFB`), or extract it into:
   `%APPDATA%\Blender Foundation\Blender\5.3\extensions\user_default\mpfb`
2. Verify headless MPFB2 registration and base human creation:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python-exit-code 1 --python scripts/mpfb2_smoke.py
```

Expected output includes `MPFB2_HUMAN ...` and `MPFB2_SMOKE_OK` (the script asserts `mpfb.VERSION == (2, 0, 18)`).

### Step E: Required Models & Assets Inventory

All required model weights and static assets live inside the repository:

- **`models/` (185.12 MB):**
  - `segformer_b2_clothes.onnx` (104.94 MB) — clothing segmentation (`app/vision_analyzer.py`)
  - `body_keypoints.onnx` (12.17 MB) — body keypoints (`app/vision_analyzer.py`)
  - `face_landmarks.onnx` (4.69 MB) — face landmarks (`app/vision_analyzer.py`)
  - `bisenet_face_parsing.onnx` (50.74 MB) — optional 19-class CelebAMask-HQ facial parsing (`app/face_parser.py`, gated by `ENABLE_FACE_PARSING`)
  - `3ddfa_mb1_120x120.onnx` (12.57 MB) + `param_mean_std_62d_120x120.pkl` — optional 3DMM head pose/shape (`app/face_parser.py`, gated by `ENABLE_3DDFA`)
- **`assets/mpfb2/` (528.96 MB):** MPFB2 skins, clothes, teeth, tongue, and data used by `blender_scripts/blender_worker.py` and `blender_scripts/skin_pbr.py`.
- **`assets/cache/` (2.69 MB):** Pre-baked `hm08_base.blend`, `skin_pore_normal_1024.jpg`, `skin_base_orm_1024.jpg`, `skin_pbr/*`, and 10 seamless tileable `fabrics/*` maps (rebuildable via `scripts/build_cpu_caches.py`).
- **`assets/mpfb2_verified_targets.json`:** 1,258 verified MPFB2 morph targets manifest (rebuildable via `scripts/dump_mpfb2_targets.py`).
- **`assets/catalog.json`, `assets/garments/`, `assets/library/`:** Local `.mhclo` / `.obj` garment, hair, and footwear meshes.

---

## 3. Environment Configuration (`.env`)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

### Configuration Variables (`app/config.py`, `app/blender_runner.py`, `.env.example`)

| Variable | Default Value | Description |
|---|---|---|
| `BLENDER_BIN` | `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` | Path to the Blender executable invoked for headless `.glb` jobs |
| `INTERNAL_TOKEN` | `dev-secret-change-me` | Shared secret verified against the `X-Internal-Token` request header |
| `MAX_CONCURRENT_JOBS` | `2` | Fallback concurrency setting on `Settings` |
| `MAX_CONCURRENT_BLENDER_JOBS` | *(unset / auto)* | Optional env override in `app/blender_runner.py`; when unset, auto-computes from host RAM (`<= 8.5 GB -> 1`, else `max(1, int(ram_gb // 4.0))`) |
| `BLENDER_TIMEOUT_SEC` | `90` | Subprocess timeout in seconds per headless Blender job (returns exit code `124` on timeout) |
| `ENABLE_FACE_PARSING` | `false` | Enables BiSeNet facial parsing (`bisenet_face_parsing.onnx`) |
| `ENABLE_3DDFA` | `false` | Enables 3DDFA_V2 3DMM head pose/shape (`3ddfa_mb1_120x120.onnx`) |
| `TEMPLATES_DIR` | `c:\laragon\www\MultiFitz_Zahra_backend\public\storage\avatars\3d\templates` | Legacy/optional path retained in `app/config.py`; not required by the active MPFB2 `build_mpfb2_avatar_360` pipeline |
| `OUTPUT_DIR` | `C:\Python\multifitz_3d_worker\outputs` | Local output directory for generated `.glb` files |
| `AWS_S3_BUCKET` | `""` | S3 bucket name; leave empty for local-only file output & download endpoint |
| `AWS_S3_PREFIX` | `models/3d/avatars` | S3 object key prefix when `AWS_S3_BUCKET` is set |
| `AWS_REGION` | `us-east-1` | AWS region for S3 client |
| `AWS_ACCESS_KEY_ID` | `""` | Optional AWS access key ID (uses default boto3 credential chain if empty) |
| `AWS_SECRET_ACCESS_KEY` | `""` | Optional AWS secret access key |
| `AWS_S3_PRESIGNED_TTL` | `86400` | Presigned SigV4 S3 URL expiration in seconds (default 24h) |
| `AWS_S3_KEEP_LOCAL` | `false` | When `false` and `AWS_S3_BUCKET` is set, deletes local `.glb` after S3 upload (`/v1/avatar/download/{filename}` redirects `307` to presigned S3 URL) |
| `OPENAI_API_KEY` | `""` | Enables the opt-in OpenAI studio showcase image; source photos are not sent unless `showcase_mode=openai` is requested |
| `OPENAI_SHOWCASE_MODEL` | `gpt-image-2.5-sunburst` | OpenAI image edit model used for the studio presentation image |
| `OPENAI_SHOWCASE_QUALITY` | `high` | Render-quality setting for the optional presentation image |
| `OPENAI_SHOWCASE_TIMEOUT_SEC` | `150` | Timeout for the optional image-generation request |

---

## 4. Running the Service, Maintenance Scripts & Tests

### Start the API Server

```powershell
cd C:\Python\multifitz_3d_worker
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8090
```

For local development with auto-reload:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8090 --reload
```

Verify the server is healthy:

```powershell
Invoke-RestMethod http://127.0.0.1:8090/health
```

### Linux / Ubuntu Server Deployment Notes

- **Headless Blender:** Install Blender 5.3.0 (e.g. `/usr/local/bin/blender`) and set `BLENDER_BIN=/usr/local/bin/blender` in `.env` (Blender runs `--background` with zero GPU/X11 required).
- **MPFB2 Extension Path:** Place or install `mpfb` v`2.0.18` under `~/.config/blender/5.3/extensions/user_default/mpfb` for the service user running Uvicorn, then verify with `blender --background --python-exit-code 1 --python scripts/mpfb2_smoke.py`.
- **Virtual Environment:** Create and activate with `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
- **Process Supervision:** Run `uvicorn app.main:app --host 127.0.0.1 --port 8090` (or internal VPC bind) under `systemd` or `supervisor` and keep `OUTPUT_DIR` pointed to a writable directory with periodic cleanup if `AWS_S3_BUCKET` is enabled.

### Offline Blender Maintenance Scripts

Run these directly with headless Blender when upgrading MPFB2 or rebuilding static caches:

```powershell
# 1. Verify Blender + MPFB2 v2.0.18
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python-exit-code 1 --python scripts/mpfb2_smoke.py

# 2. Rebuild assets/cache/ (hm08_base.blend, skin pore/ORM, 10 fabric PBR maps)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python-exit-code 1 --python scripts/build_cpu_caches.py

# 3. Rebuild assets/mpfb2_verified_targets.json (1,258 verified MPFB2 targets)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python-exit-code 1 --python scripts/dump_mpfb2_targets.py
```

### Automated Tests & QA Suites

`pyproject.toml` configures `pytest` (`pythonpath = ["."]`, `testpaths = ["tests"]`):

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v tests/test_anthropometry.py
pytest -v tests/test_onboarding_flow.py
pytest -v
```

Additional QA and diagnostic scripts available under `tests/`:
- `tests/render_turnaround.py` — renders multi-angle turnaround frames for visual verification
- `tests/run_10_user_onboarding_e2e.py` — 10-user end-to-end onboarding run
- `tests/audit_diverse_10_qa.py` — diverse 10-subject fixture QA audit (`tests/fixtures/diverse_10/`)

---

## 5. Technical Architecture & Directory Map

### End-to-End Processing Pipeline

```text
Laravel / HTTP Client
  │  (X-Internal-Token)
  ▼
FastAPI (app/main.py, app/auth.py)
  │
  ├──► CPU Vision & Anthropometry
  │      ├── app/vision_analyzer.py  (SegFormer clothing, body keypoints, face landmarks)
  │      ├── app/face_parser.py      (optional BiSeNet + 3DDFA_V2 when enabled)
  │      └── app/anthropometry.py    (ISO 7250 / ANSUR II / CAESAR 14-region solver)
  │
  ├──► Temp JSON Payload ──► Semaphore-Gated Subprocess (app/blender_runner.py)
  │                              │
  │                              ▼
  │                        Headless Blender (blender_scripts/blender_worker.py)
  │                          ├── anatomy_morphs.py  (1,258 targets + standing pose)
  │                          ├── skin_pbr.py        (2K CPU skin atlas, cavity AO, ORM)
  │                          └── garment_builder.py (.mhclo assembly, fit-tension folds)
  │
  ├──► Exports standard glTF 2.0 .glb to OUTPUT_DIR
  ├──► Optional S3 upload (app/s3_client.py) when AWS_S3_BUCKET is set
  ▼
JSON Response (download_url, s3_url, fit_metrics, anthropometry_report)
```

### Directory & Module Map

- **`app/`** — FastAPI application and CPU vision/anthropometry logic:
  - `main.py` — API routes (`/health`, `/v1/body-scan/analyze`, `/v1/avatar/generate`, `/v1/avatar/download/{filename}`), clothing mode resolution, fit metrics (`_compute_fit_metrics`), job orchestration.
  - `config.py` — `pydantic-settings` configuration loader (`.env`).
  - `auth.py` — `verify_internal_token` dependency checking `X-Internal-Token`.
  - `schemas.py` — `Measurements`, `BodyScanAnalyzeResponse`, `AvatarGenerateResponse`.
  - `anthropometry.py` — coupled 14-region human anthropometry solver across 6 body shape priors (`slim`, `athletic`, `straight`, `curvy`, `broad`, `plus_size`) and `male` / `female` sexes.
  - `vision_analyzer.py` — local CPU photo analysis, garment photo extraction, scan measurement estimation.
  - `face_parser.py` — optional BiSeNet CelebAMask-HQ facial parsing and 3DDFA_V2 3DMM head pose/shape prediction.
  - `image_analysis.py` & `image_to_3d.py` — foreground segmentation, landmark/part analysis, and image-to-3D helpers.
  - `blender_runner.py` — RAM-aware asyncio semaphore and blocking subprocess runner for Blender.
  - `s3_client.py` — optional `boto3` `.glb` uploader (`model/gltf-binary`).
- **`blender_scripts/`** — scripts executed inside Blender's Python (`bpy`):
  - `blender_worker.py` — main `build_mpfb2_avatar_360` pipeline and glTF `.glb` export.
  - `anatomy_morphs.py` — MPFB2 anatomical body/face target solver, natural standing pose, anthropometry meter (`ANTHROPOMETRY_REPORT:`).
  - `skin_pbr.py` — pure-CPU 2K skin PBR atlas baking, cavity AO, photo micro-normals, melanin-adaptive ORM.
  - `garment_builder.py` — dynamic modular CC0 `.mhclo` garment assembly, CPU fit-tension 3D fold sculpting, fabric PBR synthesis.
- **`scripts/`** — offline Blender utilities (`mpfb2_smoke.py`, `build_cpu_caches.py`, `dump_mpfb2_targets.py`).
- **`assets/`** — `catalog.json`, `mpfb2_verified_targets.json`, `garments/`, `library/`, `mpfb2/`, `cache/`.
- **`models/`** — ONNX model files and `param_mean_std_62d_120x120.pkl`.
- **`docs/`** — `TECHNICAL_AND_SETUP_GUIDE.md` and `frontend_viewer_contract.md`.
- **`laravel_bridge/`** — `Python3dWorkerClient.php.example` HTTP integration reference.
- **`tests/`** — pytest suites, QA scripts, and diverse image fixtures (`tests/fixtures/`).

### Key Subsystem Notes

- **Clothing Modes (`clothing_mode`):**
  - `auto` (default): automatically selects `tryon_catalog` if any catalog/product parameters (`garment_photo`, `product_waist_cm`, `product_hip_cm`, `product_inseam_cm`, `product_length_cm`, `fabric_stretch_percentage`, `size_label`, `product_color`, `wash_type`) are provided; otherwise uses `preserve_user`.
  - `preserve_user`: preserves outfit appearance from the user photo (or procedural defaults).
  - `tryon_catalog`: applies catalog garment fit/color/wash/fabric settings.
- **Fit Metrics (`_compute_fit_metrics` in `app/main.py`):**
  - Evaluates ease (`waist_ease_cm`, `hip_ease_cm`, `inseam_diff_cm`), stretch strain (`strain_pct`), `tension_rating` (`Low`, `Optimal`, `High`), `fit_score`, `comfort_score`, and `drape_description` across canonical cuts (`skinny`, `slim`, `straight`, `bootcut`, `relaxed`, `wide`) plus shorts detection.

---

## 6. HTTP API Specification

All `/v1/*` endpoints enforce `X-Internal-Token` when `INTERNAL_TOKEN` is non-empty (returning HTTP `401` if missing or invalid).

### `GET /health`

Unauthenticated health check returning Blender availability and worker capacity:

```json
{
  "status": "ok",
  "blender": "Blender 5.3.0",
  "max_concurrent_jobs": 2,
  "s3_enabled": false
}
```

### `POST /v1/body-scan/analyze`

- **Auth:** `X-Internal-Token`
- **Content-Type:** `multipart/form-data`
- **Form Fields:**
  - `gender` (`str`, default `"female"`)
  - `height_cm` (`float`, default `170.0`)
  - `weight_kg` (`Optional[float]`)
  - `age` (`Optional[int]`)
  - `body_shape` (`Optional[str]`)
  - `front_photo` (`Optional[UploadFile]`)
  - `side_photo` (`Optional[UploadFile]`)
- **Response (`BodyScanAnalyzeResponse`):**
  `status`, `estimated_measurements`, `body_shape`, `skin_tone_hex`, `fitzpatrick_type`, `detected_outfit`, `pose_quality`, `anthropometry_report`, `extracted_colors`, `confidence_score`.

### `POST /v1/avatar/generate`

- **Auth:** `X-Internal-Token`
- **Content-Type:** `multipart/form-data`
- **Form Fields:**
  - **Body & Identity:** `gender` (`"female"`), `height_cm` (`170.0`), `waist_cm`, `hip_cm`, `chest_cm`, `thigh_cm`, `inseam_cm`, `weight_kg`, `age`, `body_shape`, `skin_tone_hex`
  - **Fit & Style:** `cut` (`"straight"`), `preferred_fit`, `rise` (`"mid_rise"`), `preferred_rise`, `length` (`"full_length"`), `preferred_length`, `wear_style` (`"casual"`), `preferred_look` (`"perfect_fit"`), `stretch_preference`, `clothing_mode` (`"auto" | "preserve_user" | "tryon_catalog"`)
  - **Product / Catalog Garment:** `product_color`, `wash_type`, `product_waist_cm`, `product_hip_cm`, `product_inseam_cm`, `product_length_cm`, `fabric_stretch_percentage`, `size_label`, `category`, `garment_category`, `category_id`, `category_name`
  - **Uploads:** `photo`, `side_photo`, `back_photo`, `garment_photo`. Use front + side for the GLB's body-depth fitting; provide the back photo as an additional reference for the optional showcase image.
  - **Presentation:** `showcase_mode` (`"none"` by default, or `"openai"`). OpenAI is called only when this is explicitly set and `OPENAI_API_KEY` is configured. The returned image is a labelled generative studio preview, never a measurement-grade scan.

  The worker also accepts the native flattened FitProfile names: `height` +
  `height_unit`, `weight` + `weight_unit`, `waist_inches`, `hip_inches`, `thigh_inches`, and
  `inseam_inches`. It converts inch values to centimetres internally. When
  both forms are sent, the explicit `*_cm` values take precedence. The nested
  Laravel `fit_profile` response must be flattened before it is sent as
  `multipart/form-data`; use `Python3dWorkerClient::avatarParamsFromFitProfile()`
  in the included bridge example. Send `front_view_image` as `photo` and
  `side_view_image` as `side_photo` as separate uploaded files, not S3 URLs.
- **Response (`AvatarGenerateResponse`):**
  `status`, `job_id`, `gender`, `cut`, `category`, `elapsed_sec`, `glb_filename`, `glb_path`, `download_url`, `s3_url`, `size_bytes`, `mode`, `clothing_mode`, `colors_applied`, `measurements_applied`, `fit_metrics`, `detected_outfit`, `anthropometry_report`, `showcase`.

### `GET /v1/avatar/download/{filename}`

- **Auth:** `X-Internal-Token`
- Serves the generated `.glb` binary from `OUTPUT_DIR` (`media_type="model/gltf-binary"`) with path-traversal protection (`target.parent == settings.output_dir.resolve()`). Returns `404` if not found.

### `GET /v1/avatar/showcase/{filename}`

- **Auth:** `X-Internal-Token`
- Serves an optional OpenAI-generated JPEG studio preview returned by `showcase.download_url`. It is labelled as generative and must not be used as a body-measurement source.

---

## 7. Client & Frontend 3D Viewer Integration

### PHP / Laravel Bridge Reference

See `laravel_bridge/Python3dWorkerClient.php.example` for the reference PHP HTTP client contract calling `/v1/body-scan/analyze`, `/v1/avatar/generate`, and `/v1/avatar/download/{filename}` with `X-Internal-Token`. Laravel-side configuration and queue setup are documented in the Laravel repository (`docs/TECHNICAL_AND_SETUP_GUIDE.md`).

### Frontend 3D Viewer Contract

See [`docs/frontend_viewer_contract.md`](frontend_viewer_contract.md) for full React Three Fiber (`@react-three/fiber`) and `<model-viewer>` / `model_viewer_plus` snippets. Key glTF 2.0 guarantees:
- **No mandatory extensions:** `extensionsRequired` is omitted (`None`).
- **Coordinate space:** Standard glTF `Y`-up in meters (`1 unit = 1 m`), facing `+Z`, grounded at `y = 0.000 ± 0.005 m`.
- **Viewer calibration:** `AgX` or `ACESFilmic` tone mapping at `exposure: 1.05`, camera FOV `38°–42°` (default `40°`), orbit target `[0, 0.95, 0]`, studio softbox HDRI (`envMapIntensity: 0.9`).

---

## 8. Troubleshooting & Operational Notes

| Symptom | Cause | Resolution |
|---|---|---|
| ONNX load failure / tiny `.onnx` file (~130 bytes) | Git LFS objects were not pulled | Run `git lfs install` and `git lfs pull` inside `C:\Python\multifitz_3d_worker` |
| `/health` returns `status: "error"` | `BLENDER_BIN` path is wrong or Blender 5.3 is missing | Verify Blender executable exists and update `BLENDER_BIN` in `.env` |
| `MPFB2 is not installed` or `unexpected mpfb version` | MPFB2 extension missing or version != `2.0.18` | Install MPFB2 `2.0.18` in Blender Extensions and run `scripts/mpfb2_smoke.py` |
| `Blender worker timed out` (`exit_code: 124`) | Job exceeded `BLENDER_TIMEOUT_SEC` or CPU/RAM contention | Increase `BLENDER_TIMEOUT_SEC` (e.g. `120`–`150`) and size concurrency (~4 GB RAM per concurrent Blender process via `MAX_CONCURRENT_BLENDER_JOBS`) |
| HTTP `401 Invalid or missing X-Internal-Token` | Header does not match `INTERNAL_TOKEN` | Ensure Laravel / caller `X-Internal-Token` matches `INTERNAL_TOKEN` in `.env` |
| `s3_url` is `null` | `AWS_S3_BUCKET` is empty | Expected in local-only mode; fetch the `.glb` from `download_url` (`/v1/avatar/download/{filename}`) |
