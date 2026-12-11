"""Read-only discovery script: enumerate every MPFB2 .target.gz across all 24 categories.

Run inside headless Blender 5.3.0:
    blender --background --python-exit-code 1 --python scripts/dump_mpfb2_targets.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import addon_utils
import bpy

EXPECTED_CATEGORIES = (
    "arms",
    "asym",
    "breast",
    "buttocks",
    "cheek",
    "chin",
    "ears",
    "expression",
    "eyebrows",
    "eyes",
    "feet",
    "forehead",
    "genitals",
    "hands",
    "head",
    "hip",
    "legs",
    "macrodetails",
    "mouth",
    "neck",
    "nose",
    "pelvis",
    "stomach",
    "torso",
)


def _enable_mpfb() -> str:
    candidates = (
        "bl_ext.user_default.mpfb",
        "bl_ext.blender_org.mpfb",
        "bl_ext.local.mpfb",
        "mpfb",
    )
    for mod in candidates:
        if mod in sys.modules:
            return mod
    for mod in addon_utils.modules():
        name = mod.__name__
        if name == "mpfb" or name.endswith(".mpfb"):
            try:
                addon_utils.enable(name, default_set=False, persistent=False)
                importlib.import_module(name)
                return name
            except Exception:
                continue
    for mod in candidates:
        try:
            addon_utils.enable(mod, default_set=False, persistent=False)
            importlib.import_module(mod)
            return mod
        except Exception:
            continue
    raise RuntimeError("Failed to enable MPFB2 addon in headless Blender")


def _find_targets_root() -> Path:
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.endswith("mpfb.services.locationservice") and hasattr(mod, "LocationService"):
            p = Path(str(mod.LocationService.get_mpfb_data("targets")))
            if p.is_dir():
                return p
    fallback = (
        Path.home()
        / "AppData"
        / "Roaming"
        / "Blender Foundation"
        / "Blender"
        / "5.3"
        / "extensions"
        / "user_default"
        / "mpfb"
        / "data"
        / "targets"
    )
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"MPFB2 targets root not found (checked fallback {fallback})")


def main() -> None:
    mod_name = _enable_mpfb()
    mpfb_mod = sys.modules.get(mod_name)
    mpfb_ver = ".".join(str(x) for x in getattr(mpfb_mod, "VERSION", ())) or "unknown"

    targets_root = _find_targets_root()
    categories: dict[str, list[str]] = {}
    category_counts: dict[str, int] = {}
    by_name: dict[str, str] = {}
    duplicates: dict[str, list[str]] = {}

    for cat in EXPECTED_CATEGORIES:
        cat_dir = targets_root / cat
        if not cat_dir.is_dir():
            raise FileNotFoundError(f"Expected MPFB2 target category folder missing: {cat_dir}")
        rel_paths = sorted(
            p.relative_to(targets_root).as_posix()
            for p in cat_dir.rglob("*.target.gz")
            if p.is_file()
        )
        categories[cat] = rel_paths
        category_counts[cat] = len(rel_paths)
        for rel in rel_paths:
            fname = Path(rel).name
            stem = fname[: -len(".target.gz")] if fname.endswith(".target.gz") else Path(rel).stem
            if stem in by_name:
                duplicates.setdefault(stem, [by_name[stem]]).append(rel)
            else:
                by_name[stem] = rel

    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "assets" / "mpfb2_verified_targets.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "blender_version": bpy.app.version_string,
        "mpfb_version": mpfb_ver,
        "targets_root": str(targets_root),
        "category_count": len(categories),
        "total_targets": sum(category_counts.values()),
        "category_counts": category_counts,
        "categories": categories,
        "by_name": by_name,
        "duplicate_names": duplicates,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"DUMP_MPFB2_TARGETS_OK categories={len(categories)} total={payload['total_targets']} out={out_path}"
    )


if __name__ == "__main__":
    main()
