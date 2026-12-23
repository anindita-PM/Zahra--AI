import bpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for filename in ("woman-base-character.glb", "man-base-character.glb"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ROOT / "assets" / "human_bases" / filename))
    print("FILE", filename)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            print("MESH", obj.name, "vertices", len(obj.data.vertices), "polygons", len(obj.data.polygons), "uv_layers", len(obj.data.uv_layers), "vertex_groups", len(obj.vertex_groups), "materials", [m.name for m in obj.data.materials])
        elif obj.type == "ARMATURE":
            print("ARMATURE", obj.name, "bones", len(obj.data.bones))
