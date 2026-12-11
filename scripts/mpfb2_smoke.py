"""Headless MPFB2 check: enable the extension, import mpfb, create one base human.

Prints MPFB2_SMOKE_OK only when the basemesh exists and register() raised nothing.
"""
import importlib
import sys
import traceback

import bpy

CANDIDATES = (
    "bl_ext.user_default.mpfb",
    "bl_ext.blender_org.mpfb",
    "mpfb",
)


def _enable():
    # Blender already loads an enabled extension before --python runs.
    # Enabling it again calls register() twice and warns on the preferences class.
    for module in CANDIDATES:
        if module in sys.modules:
            return module
    errors = []
    for module in CANDIDATES:
        try:
            result = bpy.ops.preferences.addon_enable(module=module)
        except Exception as exc:  # noqa: BLE001 - surface every enable failure
            errors.append(f"{module}: {exc}")
            continue
        if "FINISHED" not in set(result):
            errors.append(f"{module}: enable returned {set(result)}")
            continue
        return module
    raise RuntimeError("MPFB enable failed: " + "; ".join(errors))


def _human_service():
    for name, mod in list(sys.modules.items()):
        if name.endswith("mpfb.services.humanservice") and hasattr(mod, "HumanService"):
            return mod.HumanService
    raise RuntimeError("HumanService was not registered with mpfb")


def main():
    module_name = _enable()
    mpfb = importlib.import_module(module_name)
    # Extension packages load as bl_ext.<repo>.mpfb. Alias so `import mpfb` works.
    sys.modules["mpfb"] = mpfb
    import mpfb as imported

    if imported.VERSION != (2, 0, 18):
        raise RuntimeError(f"unexpected mpfb version {imported.VERSION}")

    human = _human_service().create_human()
    mesh = getattr(human, "data", None)
    verts = len(mesh.vertices) if mesh is not None and hasattr(mesh, "vertices") else 0
    if human is None or human.type != "MESH" or verts < 1000:
        raise RuntimeError(f"base human missing or not a mesh (type={getattr(human, 'type', None)} verts={verts})")

    print(f"MPFB2_HUMAN name={human.name} verts={verts} module={imported.__name__}")
    print("MPFB2_SMOKE_OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
