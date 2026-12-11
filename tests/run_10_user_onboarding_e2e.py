"""Sequential 10-user (M1..M5, F1..F5) live Laravel 12 + CPU Python 3D Worker E2E runner.

Implements Step 46 & Step 48:
  1. Verifies Laravel 12 API (`http://127.0.0.1:8000`) and CPU Python worker (`http://127.0.0.1:8090`).
  2. Provisions an isolated `<id>@qa-diverse10.test` user & Sanctum Bearer token per persona.
  3. Runs all 7 Laravel Fit-Journey endpoints sequentially:
       - POST /api/fit-journey/personal-details
       - POST /api/fit-journey/body-scan (front.jpg + side.jpg)
       - POST /api/fit-journey/style-preferences
       - POST /api/fit-journey/lifestyle-questions
       - POST /api/fit-journey/complete
       - GET  /api/fit-journey/profile
       - GET  /api/fit-journey/recommendations
       - GET  /api/virtual-fit-preview/{product_id} -> downloads `tryon_catalog.glb`
  4. Calls POST /v1/avatar/generate (`clothing_mode="preserve_user"`) -> downloads `preserve_user.glb`.
  5. Optionally renders 6-view studio turnaround sheets (`0, 45, 90, 180, 270, 85mm closeup`)
     into `outputs/diverse_10_qa/<id>/renders/{preserve_user,tryon_catalog}/`.
  6. Supports `--cleanup` / `--cleanup-only` to remove `@qa-diverse10.test` DB rows when requested.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

WORKER_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = WORKER_ROOT / "tests" / "fixtures" / "diverse_10" / "manifest.json"
DEFAULT_OUTPUT_ROOT = WORKER_ROOT / "outputs" / "diverse_10_qa"
DEFAULT_LARAVEL_DIR = Path(r"c:\laragon\www\MultiFitz_Zahra_backend")
DEFAULT_BLENDER_BIN = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
RENDER_SCRIPT = WORKER_ROOT / "tests" / "render_turnaround.py"
QA_EMAIL_DOMAIN = "qa-diverse10.test"
QA_PASSWORD = "QaDiverse10!Pass"


def _find_php_bin() -> str:
    found = shutil.which("php")
    if found:
        return found
    candidates = sorted(glob.glob(r"C:\laragon\bin\php\*\php.exe"), reverse=True)
    if candidates:
        return candidates[0]
    raise RuntimeError("PHP binary not found on PATH or under C:\\laragon\\bin\\php")


def _find_blender_bin() -> str:
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    if DEFAULT_BLENDER_BIN.is_file():
        return str(DEFAULT_BLENDER_BIN)
    found = shutil.which("blender")
    if found:
        return found
    raise RuntimeError("Blender binary not found; set BLENDER_BIN or install Blender 5.3")


def _run_laravel_php(laravel_dir: Path, php_bin: str, code: str, args: list[str] | None = None) -> str:
    cmd = [php_bin, "-r", code, "--", *(args or [])]
    proc = subprocess.run(
        cmd,
        cwd=str(laravel_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Laravel PHP helper failed (exit={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return proc.stdout.strip()


def provision_qa_user(laravel_dir: Path, php_bin: str, persona_id: str) -> dict[str, Any]:
    """Ensure verified `<id>@qa-diverse10.test` user exists with clean FitProfile & return fallback token."""
    email = f"{persona_id.lower()}@{QA_EMAIL_DOMAIN}"
    php_code = r"""
require 'vendor/autoload.php';
$app = require 'bootstrap/app.php';
$app->make(Illuminate\Contracts\Console\Kernel::class)->bootstrap();

$email = $argv[1];
$name = $argv[2];
$password = $argv[3];

$user = App\Models\User::where('email', $email)->first();
if (!$user) {
    $user = new App\Models\User();
    $user->email = $email;
}
$user->name = $name;
$user->phone = '555010' . substr(md5($email), 0, 4);
$user->cc = '+1';
$user->is_verified = '1';
$user->otp = null;
$user->password = Illuminate\Support\Facades\Hash::make($password);
$user->save();

if ($user->roles()->count() === 0) {
    $user->assignRole('user');
}

App\Models\FitProfile::where('user_id', $user->id)->delete();
$user->tokens()->delete();
$fallbackToken = $user->createToken('qa_diverse10_fallback')->plainTextToken;

echo json_encode([
    'user_id' => $user->id,
    'email' => $user->email,
    'fallback_token' => $fallbackToken,
]);
"""
    raw = _run_laravel_php(laravel_dir, php_bin, php_code, [email, f"QA Diverse10 {persona_id}", QA_PASSWORD])
    return json.loads(raw.splitlines()[-1])


def cleanup_qa_users(laravel_dir: Path, php_bin: str) -> dict[str, Any]:
    """Delete all temporary `*@qa-diverse10.test` users, tokens, and FitProfiles."""
    php_code = r"""
require 'vendor/autoload.php';
$app = require 'bootstrap/app.php';
$app->make(Illuminate\Contracts\Console\Kernel::class)->bootstrap();

$domain = $argv[1];
$users = App\Models\User::where('email', 'like', '%@' . $domain)->get();
$deletedUsers = 0;
$deletedProfiles = 0;
foreach ($users as $u) {
    $deletedProfiles += App\Models\FitProfile::where('user_id', $u->id)->delete();
    $u->tokens()->delete();
    $u->delete();
    $deletedUsers++;
}
echo json_encode([
    'deleted_users' => $deletedUsers,
    'deleted_fit_profiles' => $deletedProfiles,
]);
"""
    raw = _run_laravel_php(laravel_dir, php_bin, php_code, [QA_EMAIL_DOMAIN])
    return json.loads(raw.splitlines()[-1])


def _login_sanctum(client: httpx.Client, laravel_url: str, email: str, fallback_token: str) -> tuple[str, int]:
    res = client.post(
        f"{laravel_url}/api/login",
        json={"email": email, "password": QA_PASSWORD},
        headers={"Accept": "application/json"},
    )
    if res.status_code == 200:
        body = res.json()
        token = body.get("access_token") or (body.get("data") or {}).get("access_token")
        if token:
            return str(token), 200
    if res.status_code == 429:
        return fallback_token, 429
    raise RuntimeError(f"POST /api/login failed ({res.status_code}): {res.text[:500]}")


def _pick_product_id(rec_json: dict, laravel_dir: Path, php_bin: str) -> int:
    recs = rec_json.get("recommendations") or []
    for item in recs:
        if isinstance(item, dict) and item.get("id"):
            return int(item["id"])
        if isinstance(item, dict) and item.get("product_id"):
            return int(item["product_id"])
    php_code = r"""
require 'vendor/autoload.php';
$app = require 'bootstrap/app.php';
$app->make(Illuminate\Contracts\Console\Kernel::class)->bootstrap();
$p = App\Models\Product::where('is_visible', 1)->orderBy('id')->first() ?: App\Models\Product::orderBy('id')->first();
echo $p ? $p->id : 0;
"""
    pid = int(_run_laravel_php(laravel_dir, php_bin, php_code).splitlines()[-1] or "0")
    if pid <= 0:
        raise RuntimeError("No visible Product found in Laravel DB for virtual-fit-preview")
    return pid


def _download_glb(client: httpx.Client, base_url: str, url_or_path: str, dest: Path, headers: dict[str, str] | None = None) -> int:
    full_url = url_or_path if url_or_path.startswith(("http://", "https://")) else urljoin(base_url.rstrip("/") + "/", url_or_path.lstrip("/"))
    resp = client.get(full_url, headers=headers or {}, follow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to download GLB from {full_url}: HTTP {resp.status_code}")
    data = resp.content
    if len(data) < 10_240 or data[:4] != b"glTF":
        raise RuntimeError(f"Invalid GLB downloaded from {full_url}: bytes={len(data)} magic={data[:4]!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return len(data)


def _render_turnaround(blender_bin: str, glb_path: Path, out_dir: Path) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            blender_bin,
            "--background",
            "--python",
            str(RENDER_SCRIPT),
            "--",
            "--glb",
            str(glb_path),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"render_turnaround failed for {glb_path.name} (exit={proc.returncode}):\n{proc.stderr[-1000:]}"
        )
    return round(time.perf_counter() - t0, 3)


def check_preflight(laravel_url: str, worker_url: str) -> None:
    with httpx.Client(timeout=15.0) as client:
        w_resp = client.get(f"{worker_url}/health")
        if w_resp.status_code != 200:
            raise RuntimeError(f"Python worker /health failed ({w_resp.status_code}): {w_resp.text}")
        w_body = w_resp.json()
        if w_body.get("status") != "ok":
            raise RuntimeError(f"Python worker unhealthy: {w_body}")
        if int(w_body.get("max_concurrent_jobs") or 0) != 1:
            print(
                f"[WARN] Python worker max_concurrent_jobs={w_body.get('max_concurrent_jobs')} (expected 1 on 7.8 GB RAM host)",
                file=sys.stderr,
            )

        l_resp = client.get(f"{laravel_url}/api/master-data", headers={"Accept": "application/json"})
        if l_resp.status_code != 200:
            raise RuntimeError(f"Laravel /api/master-data failed ({l_resp.status_code}): {l_resp.text[:400]}")


def run_persona(
    persona: dict[str, Any],
    *,
    laravel_url: str,
    worker_url: str,
    worker_token: str,
    laravel_dir: Path,
    php_bin: str,
    blender_bin: str | None,
    output_root: Path,
    do_render: bool,
) -> dict[str, Any]:
    pid = persona["id"]
    fixtures_dir = MANIFEST_PATH.parent
    front_path = fixtures_dir / persona["front_photo"]
    side_path = fixtures_dir / persona["side_photo"]
    if not front_path.is_file() or not side_path.is_file():
        raise FileNotFoundError(f"Missing fixture photo(s) for {pid}: {front_path}, {side_path}")

    p_out = output_root / pid
    p_out.mkdir(parents=True, exist_ok=True)

    prov = provision_qa_user(laravel_dir, php_bin, pid)
    steps: dict[str, Any] = {}
    t_persona_start = time.perf_counter()

    with httpx.Client(timeout=180.0) as client:
        token, login_status = _login_sanctum(client, laravel_url, prov["email"], prov["fallback_token"])
        auth_headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        steps["login"] = {"status": login_status, "email": prov["email"]}

        def _post_json(step_name: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
            t0 = time.perf_counter()
            r = client.post(f"{laravel_url}{path}", json=payload, headers=auth_headers)
            dt = round(time.perf_counter() - t0, 3)
            if r.status_code not in (200, 201):
                raise RuntimeError(f"[{pid}] {path} failed HTTP {r.status_code}: {r.text[:600]}")
            body = r.json()
            steps[step_name] = {"status": r.status_code, "elapsed_sec": dt, "response": body}
            return body

        # 1. Personal Details
        _post_json("personal_details", "/api/fit-journey/personal-details", persona["personal_details"])

        # 2. Body Scan (front + side photos)
        t0 = time.perf_counter()
        with front_path.open("rb") as f_fp, side_path.open("rb") as s_fp:
            r_scan = client.post(
                f"{laravel_url}/api/fit-journey/body-scan",
                headers=auth_headers,
                data={"recent_photo_confirmed": "1"},
                files={
                    "front_view": ("front.jpg", f_fp, "image/jpeg"),
                    "side_view": ("side.jpg", s_fp, "image/jpeg"),
                },
            )
        dt_scan = round(time.perf_counter() - t0, 3)
        if r_scan.status_code not in (200, 201):
            raise RuntimeError(f"[{pid}] /api/fit-journey/body-scan failed HTTP {r_scan.status_code}: {r_scan.text[:600]}")
        scan_body = r_scan.json()
        steps["body_scan"] = {"status": r_scan.status_code, "elapsed_sec": dt_scan, "response": scan_body}

        # 3. Style Preferences
        _post_json("style_preferences", "/api/fit-journey/style-preferences", persona["style_preferences"])

        # 4. Lifestyle Questions
        _post_json("lifestyle_questions", "/api/fit-journey/lifestyle-questions", persona["lifestyle_questions"])

        # 5. Complete Fit Journey
        _post_json("complete", "/api/fit-journey/complete", {"validate_steps": True})

        # 6. Profile & Recommendations
        t0 = time.perf_counter()
        r_prof = client.get(f"{laravel_url}/api/fit-journey/profile", headers=auth_headers)
        if r_prof.status_code != 200:
            raise RuntimeError(f"[{pid}] /api/fit-journey/profile failed HTTP {r_prof.status_code}: {r_prof.text[:500]}")
        prof_body = r_prof.json()
        steps["profile"] = {"status": r_prof.status_code, "elapsed_sec": round(time.perf_counter() - t0, 3), "response": prof_body}

        t0 = time.perf_counter()
        r_rec = client.get(f"{laravel_url}/api/fit-journey/recommendations", headers=auth_headers)
        if r_rec.status_code != 200:
            raise RuntimeError(f"[{pid}] /api/fit-journey/recommendations failed HTTP {r_rec.status_code}: {r_rec.text[:500]}")
        rec_body = r_rec.json()
        steps["recommendations"] = {"status": r_rec.status_code, "elapsed_sec": round(time.perf_counter() - t0, 3), "count": len(rec_body.get("recommendations") or [])}

        # 7. Virtual Fit Preview (`tryon_catalog`)
        product_id = _pick_product_id(rec_body, laravel_dir, php_bin)
        t0 = time.perf_counter()
        r_prev = client.get(f"{laravel_url}/api/virtual-fit-preview/{product_id}", headers=auth_headers)
        dt_prev = round(time.perf_counter() - t0, 3)
        if r_prev.status_code != 200:
            raise RuntimeError(f"[{pid}] /api/virtual-fit-preview/{product_id} failed HTTP {r_prev.status_code}: {r_prev.text[:600]}")
        prev_body = r_prev.json()
        vfp = prev_body.get("virtual_fit_preview") or {}
        visual = (vfp.get("fit_prediction") or {}).get("visual_model") or {}
        sim = vfp.get("avatar_3d_simulation") or {}
        sim_m3d = sim.get("model_3d") or {}
        tryon_glb_url = visual.get("glb_model_url") or sim_m3d.get("avatar_glb_url")
        if not tryon_glb_url:
            raise RuntimeError(f"[{pid}] Missing glb_model_url in virtual-fit-preview response")
        tryon_glb_path = p_out / "tryon_catalog.glb"
        tryon_size = _download_glb(client, laravel_url, str(tryon_glb_url), tryon_glb_path)
        steps["virtual_fit_preview"] = {
            "status": r_prev.status_code,
            "product_id": product_id,
            "elapsed_sec": dt_prev,
            "glb_url": tryon_glb_url,
            "glb_path": str(tryon_glb_path),
            "size_bytes": tryon_size,
            "fit_metrics": vfp.get("fit_metrics"),
            "active_cut": sim.get("active_cut"),
        }

        # 8. Worker direct `preserve_user` generation + body-scan analyze metadata
        ai_meas = scan_body.get("ai_extracted_measurements") or {}
        pd = persona["personal_details"]
        sp = persona["style_preferences"]
        lq = persona["lifestyle_questions"]
        worker_headers = {"X-Internal-Token": worker_token}

        # Also query /v1/body-scan/analyze directly so we store detected_outfit, fitzpatrick_type, pose_quality
        with front_path.open("rb") as f_fp, side_path.open("rb") as s_fp:
            r_ws = client.post(
                f"{worker_url}/v1/body-scan/analyze",
                headers=worker_headers,
                data={
                    "gender": str(pd["gender"]),
                    "height_cm": str(pd["height"]),
                    "weight_kg": str(pd["weight"]),
                    "age": str(pd["age"]),
                    "body_shape": str(pd["body_shape"]),
                },
                files={
                    "front_photo": ("front.jpg", f_fp, "image/jpeg"),
                    "side_photo": ("side.jpg", s_fp, "image/jpeg"),
                },
            )
        if r_ws.status_code != 200:
            raise RuntimeError(f"[{pid}] Worker /v1/body-scan/analyze failed HTTP {r_ws.status_code}: {r_ws.text[:500]}")
        ws_body = r_ws.json()

        est = ws_body.get("estimated_measurements") or {}
        wear_style_val = lq["wear_style"] if isinstance(lq["wear_style"], str) else ",".join(lq["wear_style"])
        pref_len_val = lq["preferred_length"] if isinstance(lq["preferred_length"], str) else ",".join(lq["preferred_length"])

        gen_form = {
            "gender": str(pd["gender"]),
            "cut": str(sp["preferred_fit"]),
            "height_cm": str(est.get("height_cm") or pd["height"]),
            "weight_kg": str(est.get("weight_kg") or pd["weight"]),
            "waist_cm": str(ai_meas.get("waist_cm") or est.get("waist_cm") or 76.0),
            "hip_cm": str(ai_meas.get("hip_cm") or est.get("hip_cm") or 96.0),
            "chest_cm": str(ai_meas.get("chest_cm") or est.get("chest_cm") or 92.0),
            "thigh_cm": str(ai_meas.get("thigh_cm") or est.get("thigh_cm") or 55.0),
            "inseam_cm": str(ai_meas.get("inseam_cm") or est.get("inseam_cm") or 76.0),
            "age": str(pd["age"]),
            "body_shape": str(pd["body_shape"]),
            "clothing_mode": "preserve_user",
            "rise": str(sp["preferred_rise"]),
            "length": str(pref_len_val),
            "wear_style": str(wear_style_val),
            "preferred_look": str(sp.get("preferred_look") or "casual"),
            "wash_type": str(sp.get("wash_type") or ""),
            "stretch_preference": str(sp.get("stretch_preference") or ""),
        }
        t0 = time.perf_counter()
        with front_path.open("rb") as f_fp, side_path.open("rb") as s_fp:
            r_gen = client.post(
                f"{worker_url}/v1/avatar/generate",
                headers=worker_headers,
                data=gen_form,
                files={
                    "photo": ("front.jpg", f_fp, "image/jpeg"),
                    "side_photo": ("side.jpg", s_fp, "image/jpeg"),
                },
            )
        dt_gen = round(time.perf_counter() - t0, 3)
        if r_gen.status_code != 200:
            raise RuntimeError(f"[{pid}] Worker /v1/avatar/generate (preserve_user) failed HTTP {r_gen.status_code}: {r_gen.text[:600]}")
        gen_body = r_gen.json()
        preserve_glb_path = p_out / "preserve_user.glb"
        preserve_size = _download_glb(client, worker_url, gen_body["download_url"], preserve_glb_path, headers=worker_headers)
        steps["preserve_user"] = {
            "status": r_gen.status_code,
            "elapsed_sec": dt_gen,
            "api_elapsed_sec": gen_body.get("elapsed_sec"),
            "size_bytes": preserve_size,
            "glb_path": str(preserve_glb_path),
            "detected_outfit": gen_body.get("detected_outfit"),
            "anthropometry_report": gen_body.get("anthropometry_report"),
            "colors_applied": gen_body.get("colors_applied"),
            "measurements_applied": gen_body.get("measurements_applied"),
            "fit_metrics": gen_body.get("fit_metrics"),
        }
        steps["worker_body_scan"] = ws_body

        # Also generate tryon_catalog directly on worker if Laravel's anthropometry_report wasn't surfaced on profile
        # while keeping the Laravel virtual-fit-preview GLB as the primary tryon_catalog.glb artifact.

    renders_info: dict[str, Any] = {}
    if do_render and blender_bin:
        renders_info["preserve_user"] = {
            "dir": str(p_out / "renders" / "preserve_user"),
            "elapsed_sec": _render_turnaround(blender_bin, p_out / "preserve_user.glb", p_out / "renders" / "preserve_user"),
        }
        renders_info["tryon_catalog"] = {
            "dir": str(p_out / "renders" / "tryon_catalog"),
            "elapsed_sec": _render_turnaround(blender_bin, p_out / "tryon_catalog.glb", p_out / "renders" / "tryon_catalog"),
        }

    result = {
        "id": pid,
        "status": "ok",
        "total_elapsed_sec": round(time.perf_counter() - t_persona_start, 3),
        "steps": steps,
        "renders": renders_info,
    }
    (p_out / "e2e_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequential 10-user Laravel 12 + CPU Python worker E2E runner.")
    parser.add_argument("--laravel-url", default="http://127.0.0.1:8000")
    parser.add_argument("--worker-url", default="http://127.0.0.1:8090")
    parser.add_argument("--worker-token", default=os.environ.get("PYTHON_3D_WORKER_TOKEN", "dev-secret-change-me"))
    parser.add_argument("--laravel-dir", type=Path, default=DEFAULT_LARAVEL_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--personas", default="", help="Comma-separated subset (e.g. M1,F2); default all 10.")
    parser.add_argument("--skip-renders", action="store_true", help="Skip 6-view Blender turnaround rendering.")
    parser.add_argument("--cleanup", action="store_true", help="Delete @qa-diverse10.test DB rows after run finishes.")
    parser.add_argument("--cleanup-only", action="store_true", help="Only delete @qa-diverse10.test DB rows and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    php_bin = _find_php_bin()

    if args.cleanup_only:
        res = cleanup_qa_users(args.laravel_dir, php_bin)
        print(json.dumps({"cleanup": res}, indent=2))
        return 0

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    personas = manifest["personas"]
    if args.personas.strip():
        wanted = {p.strip().upper() for p in args.personas.split(",") if p.strip()}
        personas = [p for p in personas if p["id"].upper() in wanted]
        if not personas:
            raise ValueError(f"No personas matched --personas={args.personas!r}")

    check_preflight(args.laravel_url.rstrip("/"), args.worker_url.rstrip("/"))
    blender_bin = None if args.skip_renders else _find_blender_bin()
    args.output_root.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, Any]] = []
    failures = 0
    for persona in personas:
        pid = persona["id"]
        print(f"[E2E] Running persona {pid}...", flush=True)
        try:
            res = run_persona(
                persona,
                laravel_url=args.laravel_url.rstrip("/"),
                worker_url=args.worker_url.rstrip("/"),
                worker_token=args.worker_token,
                laravel_dir=args.laravel_dir,
                php_bin=php_bin,
                blender_bin=blender_bin,
                output_root=args.output_root,
                do_render=not args.skip_renders,
            )
            summary.append(
                {
                    "id": pid,
                    "status": "ok",
                    "total_elapsed_sec": res["total_elapsed_sec"],
                    "preserve_user_bytes": res["steps"]["preserve_user"]["size_bytes"],
                    "tryon_catalog_bytes": res["steps"]["virtual_fit_preview"]["size_bytes"],
                    "preserve_user_sec": res["steps"]["preserve_user"]["api_elapsed_sec"],
                    "tryon_catalog_sec": res["steps"]["virtual_fit_preview"]["elapsed_sec"],
                }
            )
            print(
                f"[E2E] {pid} OK in {res['total_elapsed_sec']}s "
                f"(preserve={res['steps']['preserve_user']['size_bytes']}B, "
                f"tryon={res['steps']['virtual_fit_preview']['size_bytes']}B)",
                flush=True,
            )
        except Exception as exc:
            failures += 1
            err_rec = {"id": pid, "status": "error", "error": str(exc)}
            (args.output_root / pid).mkdir(parents=True, exist_ok=True)
            (args.output_root / pid / "e2e_error.json").write_text(json.dumps(err_rec, indent=2), encoding="utf-8")
            summary.append(err_rec)
            print(f"[E2E] {pid} FAILED: {exc}", file=sys.stderr, flush=True)

    summary_path = args.output_root / "e2e_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.cleanup:
        c_res = cleanup_qa_users(args.laravel_dir, php_bin)
        print(f"[E2E] Cleanup: {c_res}", flush=True)

    print(f"[E2E] Complete: {len(personas) - failures}/{len(personas)} passed -> {summary_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
