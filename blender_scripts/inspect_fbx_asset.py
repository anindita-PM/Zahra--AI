import bpy
from pathlib import Path

path = Path(r"C:\Users\test\Downloads\male1.fbx")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(path))
print("FILE", path.name)
for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        print("MESH", obj.name, "vertices", len(obj.data.vertices), "polygons", len(obj.data.polygons),
              "uv_layers", len(obj.data.uv_layers), "vertex_groups", len(obj.vertex_groups),
              "dimensions", tuple(round(v, 4) for v in obj.dimensions),
              "materials", [m.name for m in obj.data.materials])
        for material in obj.data.materials:
            if material and material.use_nodes:
                images = [n.image for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
                print("TEXTURES", material.name, [(i.name, i.size[:], i.packed_file is not None) for i in images])
    elif obj.type == "ARMATURE":
        print("ARMATURE", obj.name, "bones", len(obj.data.bones))
