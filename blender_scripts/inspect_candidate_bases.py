import bpy
from pathlib import Path

FILES = (
    Path(r"C:\Users\test\Downloads\slim-female-base-mesh.glb"),
    Path(r"C:\Users\test\Downloads\male-base-mesh-t-pose.glb"),
)

for path in FILES:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    print("FILE", path.name)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            print(
                "MESH", obj.name,
                "vertices", len(obj.data.vertices),
                "polygons", len(obj.data.polygons),
                "uv_layers", len(obj.data.uv_layers),
                "vertex_groups", len(obj.vertex_groups),
                "dimensions", tuple(round(v, 4) for v in obj.dimensions),
                "materials", [m.name for m in obj.data.materials],
            )
            for material in obj.data.materials:
                if material and material.use_nodes:
                    images = [node.image for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image]
                    print("TEXTURES", material.name, [(image.name, image.size[:], image.packed_file is not None) for image in images])
        elif obj.type == "ARMATURE":
            print("ARMATURE", obj.name, "bones", len(obj.data.bones))
