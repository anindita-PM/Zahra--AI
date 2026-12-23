import bpy
from mathutils import Vector
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
bpy.ops.import_scene.gltf(filepath=str(ROOT / "outputs" / "highpoly_dynamic_test.glb"))
human = bpy.data.objects.get("RealisticHuman")
pts = [human.matrix_world @ vertex.co for vertex in human.data.vertices]
z0, z1 = min(p.z for p in pts), max(p.z for p in pts)
cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))

bpy.ops.object.camera_add(location=(cx, cy - 3.6, z0 + 0.56 * (z1 - z0)))
camera = bpy.context.object
camera.rotation_euler = ((Vector((cx, cy, z0 + 0.54 * (z1 - z0))) - camera.location).to_track_quat("-Z", "Y").to_euler())
bpy.context.scene.camera = camera
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 512
scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(ROOT / "outputs" / "highpoly_dynamic_preview.png")
scene.world.color = (0.055, 0.055, 0.065)
bpy.ops.render.render(write_still=True)
