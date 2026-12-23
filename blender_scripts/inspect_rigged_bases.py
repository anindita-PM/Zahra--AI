import bpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for filename in ("female_highpoly_rigged.glb", "male_highpoly_rigged.glb"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = ROOT / "assets" / "human_bases" / filename
    bpy.ops.import_scene.gltf(filepath=str(path))
    print("FILE", filename)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            print("MESH", obj.name, "groups", len(obj.vertex_groups), "modifiers", [(m.type, getattr(m.object, "name", None)) for m in obj.modifiers])
        elif obj.type == "ARMATURE":
            print("ARMATURE", obj.name, "bones", len(obj.data.bones))
