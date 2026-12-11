"""Regenerate the four diagnostic avatars and their 6-view sheets."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

ROOT = Path(r"C:\Python\multifitz_3d_worker")
STORE = Path(r"C:\laragon\www\MultiFitz_Zahra_backend\public\storage\fit_profiles")
OUT = ROOT / "outputs" / "ws12_cpu_verify"
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
TOKEN = "dev-secret-change-me"
URL = "http://127.0.0.1:8090/v1/avatar/generate"

CASES = [
    {
        "name": "realistic_user_front",
        "front": ROOT / "tests" / "fixtures" / "realistic_user_front.jpg",
        "side": None,
        "gender": "female",
        "height_cm": 168,
        "weight_kg": 62,
        "body_shape": "straight",
    },
    {
        "name": "10_Hannah",
        "front": STORE / "front_6af6c2d92ad4e.jpg",
        "side": STORE / "side_6af6c2dc72574.jpg",
        "gender": "female",
        "height_cm": 165,
        "weight_kg": 82,
        "body_shape": "curvy",
    },
    {
        "name": "19_Camila",
        "front": STORE / "front_6afb15270f908.jpg",
        "side": None,
        "gender": "female",
        "height_cm": 168,
        "weight_kg": 63,
        "body_shape": "straight",
    },
    {
        "name": "35_Rohan",
        "front": STORE / "front_6b053350dbaf3.jpg",
        "side": None,
        "gender": "male",
        "height_cm": 178,
        "weight_kg": 76,
        "body_shape": "athletic",
    },
]


def main() -> None:
    summary = []
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        for case in CASES:
            dest = OUT / case["name"]
            dest.mkdir(parents=True, exist_ok=True)
            files = {"photo": (case["front"].name, case["front"].read_bytes(), "image/jpeg")}
            if case["side"] and case["side"].is_file():
                files["side_photo"] = (case["side"].name, case["side"].read_bytes(), "image/jpeg")
            data = {
                "gender": case["gender"],
                "height_cm": str(case["height_cm"]),
                "weight_kg": str(case["weight_kg"]),
                "body_shape": case["body_shape"],
                "clothing_mode": "preserve_user",
                "cut": "straight",
                "rise": "mid_rise",
                "length": "full_length",
                "wear_style": "sneakers",
                "preferred_look": "perfect_fit",
            }
            print(f"GENERATE {case['name']}", flush=True)
            resp = client.post(URL, headers={"X-Internal-Token": TOKEN}, data=data, files=files)
            body = resp.json()
            if resp.status_code != 200:
                print(case["name"], "FAIL", resp.status_code, str(body)[:500], flush=True)
                summary.append({"name": case["name"], "status": resp.status_code, "error": body})
                continue
            glb_src = Path(body["glb_path"])
            glb_dst = dest / f"{case['name']}.glb"
            glb_dst.write_bytes(glb_src.read_bytes())
            outfit = body.get("detected_outfit") or {}
            anthro = body.get("anthropometry_report") or {}
            row = {
                "name": case["name"],
                "status": 200,
                "elapsed_sec": body.get("elapsed_sec"),
                "size_bytes": body.get("size_bytes"),
                "top": outfit.get("top_archetype"),
                "bottom": outfit.get("bottom_archetype"),
                "full": outfit.get("fullbody_archetype"),
                "shoe": outfit.get("footwear_archetype"),
                "hip_width_cm": anthro.get("hip_width_cm"),
                "hip_circ_cm": anthro.get("hip_circ_cm"),
                "shoulder_hip_ratio": anthro.get("shoulder_hip_ratio"),
                "thigh_hip_ratio": anthro.get("thigh_hip_ratio"),
                "upper_arm_circ_cm": anthro.get("upper_arm_circ_cm"),
            }
            print(json.dumps(row), flush=True)
            render_dir = dest
            cmd = [
                str(BLENDER),
                "--background",
                "--python",
                str(ROOT / "tests" / "render_turnaround.py"),
                "--",
                "--glb",
                str(glb_dst),
                "--out-dir",
                str(render_dir),
            ]
            print(f"RENDER {case['name']}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            row["render_code"] = proc.returncode
            if proc.returncode != 0:
                row["render_err"] = (proc.stderr or "")[-400:]
            summary.append(row)
            (OUT / "verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
