"""Headless turnaround renderer for a generated avatar GLB.

Do not collect or execute this from pytest. Run it inside Blender:

    blender --background --python tests/render_turnaround.py -- --glb model.glb --out-dir renders

Writes standardized 6-view QA sheets: front_000.png (0 deg), threequarter_045.png (45 deg),
side_090.png (90 deg), back_180.png (180 deg), side_270.png (270 deg), and face_closeup_85mm.png.
After Blender's glTF import the avatar is Z-up and faces -Y, so angle 0 sits on -Y looking at the face.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

VIEWS = (
    (0, "front_000.png"),
    (45, "threequarter_045.png"),
    (90, "side_090.png"),
    (180, "back_180.png"),
    (270, "side_270.png"),
)


def _args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 6-view studio turnaround PNGs of a GLB.")
    parser.add_argument("--glb", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--closeup", action="store_true", default=True, help="Render 85mm face close-up PNG (default on).")
    parser.add_argument("--no-closeup", action="store_false", dest="closeup", help="Skip 85mm face close-up PNG.")
    if argv is None:
        argv = sys.argv
        if "--" in argv:
            argv = argv[argv.index("--") + 1 :]
        else:
            argv = []
    return parser.parse_args(argv)


def _set_engine(scene) -> str:
    for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = name
        except (TypeError, ValueError):
            continue
        if name == "CYCLES":
            scene.cycles.device = "CPU"
            scene.cycles.samples = 16
        return name
    scene.render.engine = "BLENDER_WORKBENCH"
    return "BLENDER_WORKBENCH"


def main(argv: list[str] | None = None) -> None:
    args = _args(argv)
    import bpy
    from mathutils import Vector

    glb = Path(args.glb).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not glb.is_file():
        raise SystemExit(f"GLB not found: {glb}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.preferences.addon_enable(module="io_scene_gltf2")
    except Exception:
        pass
    bpy.ops.import_scene.gltf(filepath=str(glb))

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise SystemExit(f"No mesh in {glb}")

    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, world.x)
            min_v.y = min(min_v.y, world.y)
            min_v.z = min(min_v.z, world.z)
            max_v.x = max(max_v.x, world.x)
            max_v.y = max(max_v.y, world.y)
            max_v.z = max(max_v.z, world.z)
    center = (min_v + max_v) * 0.5
    extent = max(max_v.x - min_v.x, max_v.y - min_v.y, max_v.z - min_v.z, 0.3)
    radius = extent * 1.52

    scene = bpy.context.scene
    _set_engine(scene)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = 0.0
    except Exception:
        pass
    try:
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 24
            if hasattr(scene.eevee, "use_shadows"):
                scene.eevee.use_shadows = True
    except Exception:
        pass

    # Remove raw punctual glTF lights so calibrated 3-point studio softboxes govern shading consistently
    for obj in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(obj, do_unlink=True)

    world = scene.world or bpy.data.worlds.new("TurnaroundWorld")
    scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background") if world.node_tree else None
    if background:
        background.inputs[0].default_value = (0.76, 0.78, 0.81, 1.0)
        background.inputs[1].default_value = 0.36

    # Soft matte studio floor for contact shadow grounding
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(center.x, center.y, min_v.z - 0.0005))
    floor = bpy.context.active_object
    floor_mat = bpy.data.materials.new("StudioFloor")
    floor_mat.use_nodes = True
    fbsdf = next(n for n in floor_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    fbsdf.inputs["Base Color"].default_value = (0.75, 0.77, 0.80, 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.94
    spec = fbsdf.inputs.get("Specular IOR Level") or fbsdf.inputs.get("Specular")
    if spec is not None:
        spec.default_value = 0.12
    floor.data.materials.append(floor_mat)

    def _area(name: str, loc: Vector, energy: float, size: float, color: tuple[float, float, float], target: Vector):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = True
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    # Key: warm 5200K, 35 deg elevation, 40 deg right from front (-Y)
    key_dist = 2.7
    el_key = math.radians(35.0)
    az_key = math.radians(40.0)
    key_loc = Vector((
        center.x + key_dist * math.cos(el_key) * math.sin(az_key),
        center.y - key_dist * math.cos(el_key) * math.cos(az_key),
        center.z + key_dist * math.sin(el_key),
    ))
    key_energy = 115.0
    # Fill: cool 6500K at 40% key energy
    fill_loc = Vector((center.x - 1.95, center.y - 1.80, center.z + 0.55))
    # Rim: crisp back-top separator
    rim_loc = Vector((center.x + 0.65, center.y + 2.15, center.z + 1.35))

    _area("StudioKey", key_loc, key_energy, 1.45, (1.0, 0.93, 0.85), center)
    _area("StudioFill", fill_loc, key_energy * 0.40, 2.40, (0.91, 0.95, 1.0), center)
    _area("StudioRim", rim_loc, key_energy * 0.72, 1.15, (0.98, 0.99, 1.0), center)

    cam_data = bpy.data.cameras.new("TurnaroundCam")
    cam_data.lens = 50
    cam_data.clip_end = max(100.0, radius * 10)
    cam = bpy.data.objects.new("TurnaroundCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    for angle, name in VIEWS:
        theta = math.radians(angle)
        cam.location = (
            center.x + math.sin(theta) * radius,
            center.y - math.cos(theta) * radius,
            center.z,
        )
        direction = center - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / name)
        bpy.ops.render.render(write_still=True)

    if args.closeup:
        head_z = min_v.z + (max_v.z - min_v.z) * 0.915
        head_target = Vector((center.x, center.y - 0.02, head_z))
        cam_data.lens = 85
        cam.location = Vector((center.x + 0.04, center.y - 0.68, head_z + 0.01))
        cam.rotation_euler = (head_target - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / "face_closeup_85mm.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
