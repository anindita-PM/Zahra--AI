import bpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "outputs" / "highpoly_dynamic_test.glb"
bpy.ops.import_scene.gltf(filepath=str(path))
for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        print("MESH", obj.name, "verts", len(obj.data.vertices), "polys", len(obj.data.polygons), "materials", [m.name for m in obj.data.materials])
    elif obj.type == "ARMATURE":
        print("ARMATURE", obj.name, "bones", len(obj.data.bones))
