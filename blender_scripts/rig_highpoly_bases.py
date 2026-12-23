"""Create separately rigged GLB copies of the supplied neutral high-poly bases.

Run with Blender in background mode.  This intentionally never writes to the
downloaded source GLBs: outputs are stored in assets/human_bases instead.
"""

import bpy
from mathutils import Vector
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPECS = (
    (ROOT / "assets" / "human_bases" / "slim-female-base-mesh.glb", ROOT / "assets" / "human_bases" / "female_highpoly_rigged.glb"),
    (ROOT / "assets" / "human_bases" / "male-base-mesh-t-pose.glb", ROOT / "assets" / "human_bases" / "male_highpoly_rigged.glb"),
)


def add_bone(edit_bones, name, head, tail, parent=None):
    bone = edit_bones.new(name)
    bone.head = head
    bone.tail = tail
    if parent:
        bone.parent = parent
    return bone


def make_rig(mesh):
    """Build a neutral T-pose humanoid skeleton scaled to ``mesh`` bounds."""
    bpy.context.view_layer.update()
    corners = [mesh.matrix_world @ Vector(c) for c in mesh.bound_box]
    x0, x1 = min(v.x for v in corners), max(v.x for v in corners)
    y0, y1 = min(v.y for v in corners), max(v.y for v in corners)
    z0, z1 = min(v.z for v in corners), max(v.z for v in corners)
    width, height = x1 - x0, z1 - z0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    rig = bpy.context.object
    rig.name = "HighPolyHumanRig"
    rig.data.name = "HighPolyHumanRig"
    bones = rig.data.edit_bones
    bones.remove(bones[0])

    # Central chain. Ratios are based on an upright neutral adult mesh.
    root = add_bone(bones, "root", (cx, cy, z0), (cx, cy, z0 + .10 * height))
    pelvis = add_bone(bones, "pelvis", (cx, cy, z0 + .10 * height), (cx, cy, z0 + .56 * height), root)
    spine = add_bone(bones, "spine", (cx, cy, z0 + .56 * height), (cx, cy, z0 + .69 * height), pelvis)
    chest = add_bone(bones, "chest", (cx, cy, z0 + .69 * height), (cx, cy, z0 + .79 * height), spine)
    neck = add_bone(bones, "neck", (cx, cy, z0 + .79 * height), (cx, cy, z0 + .86 * height), chest)
    add_bone(bones, "head", (cx, cy, z0 + .86 * height), (cx, cy, z0 + .99 * height), neck)

    # T-pose limbs. The source models have arms extended horizontally.
    shoulder_x = width * .205
    elbow_x = width * .335
    wrist_x = width * .455
    hip_x = width * .105
    for side, suffix in ((-1, "L"), (1, "R")):
        clavicle = add_bone(bones, "clavicle." + suffix,
                            (cx, cy, z0 + .765 * height),
                            (cx + side * shoulder_x, cy, z0 + .765 * height), chest)
        upper = add_bone(bones, "upper_arm." + suffix,
                         clavicle.tail, (cx + side * elbow_x, cy, z0 + .745 * height), clavicle)
        lower = add_bone(bones, "forearm." + suffix,
                         upper.tail, (cx + side * wrist_x, cy, z0 + .720 * height), upper)
        add_bone(bones, "hand." + suffix, lower.tail,
                 (cx + side * (wrist_x + width * .035), cy, z0 + .712 * height), lower)

        thigh = add_bone(bones, "thigh." + suffix,
                         (cx + side * hip_x, cy, z0 + .56 * height),
                         (cx + side * hip_x * 1.1, cy, z0 + .285 * height), pelvis)
        shin = add_bone(bones, "shin." + suffix, thigh.tail,
                        (cx + side * hip_x, cy, z0 + .055 * height), thigh)
        # Point the foot towards the frontmost extent; harmless for a static base,
        # useful for normal animation and automatic weighting.
        add_bone(bones, "foot." + suffix, shin.tail,
                 (cx + side * hip_x, y0 + .10 * (y1 - y0), z0 + .018 * height), shin)

    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def assign_neutral_weights(mesh, rig):
    """Assign deterministic neutral-pose weights when heat weighting is unstable.

    The supplied scan-style meshes are very dense and Blender's bone-heat solver
    reports unsolved bones on them.  These zones give every vertex a valid joint
    influence, which is required for a GLB skin and is reliable for neutral
    display and modest posing.  Fine animation weighting can be painted later.
    """
    corners = [mesh.matrix_world @ Vector(c) for c in mesh.bound_box]
    x0, x1 = min(v.x for v in corners), max(v.x for v in corners)
    z0, z1 = min(v.z for v in corners), max(v.z for v in corners)
    width, height = x1 - x0, z1 - z0
    cx = (x0 + x1) * .5
    buckets = {bone.name: [] for bone in rig.data.bones}

    for vertex in mesh.data.vertices:
        point = mesh.matrix_world @ vertex.co
        z = (point.z - z0) / height
        dx = point.x - cx
        ax = abs(dx) / width
        side = "L" if dx < 0 else "R"
        if z > .855:
            name = "head"
        elif z > .790:
            name = "neck"
        elif z > .690 and ax <= .230:
            name = "chest"
        elif z > .560 and ax <= .230:
            name = "spine"
        elif z > .600 and ax > .205:
            if ax < .280:
                name = "clavicle." + side
            elif ax < .380:
                name = "upper_arm." + side
            elif ax < .465:
                name = "forearm." + side
            else:
                name = "hand." + side
        elif z <= .058:
            name = "foot." + side
        elif z < .285:
            name = "shin." + side
        elif z < .565:
            name = "thigh." + side
        else:
            name = "pelvis"
        buckets[name].append(vertex.index)

    for group in list(mesh.vertex_groups):
        mesh.vertex_groups.remove(group)
    for name, indices in buckets.items():
        group = mesh.vertex_groups.new(name=name)
        if indices:
            group.add(indices, 1.0, "REPLACE")


def rig_one(source, output):
    if not source.is_file():
        raise FileNotFoundError(source)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    rig = make_rig(mesh)

    assign_neutral_weights(mesh, rig)
    skinning = "neutral_zone_weights"

    # Ensure the exported glTF has an explicit skin relationship.  In Blender
    # 5.3 the parenting operator can create vertex groups yet omit this modifier
    # when heat weighting reports a partial-bone warning.
    mesh.parent = rig
    armature_modifier = next((m for m in mesh.modifiers if m.type == "ARMATURE"), None)
    if armature_modifier is None:
        armature_modifier = mesh.modifiers.new("HighPolyHumanArmature", "ARMATURE")
    armature_modifier.object = rig
    print("SKIN STATE", mesh.parent.name if mesh.parent else None,
          [(m.type, getattr(m.object, "name", None), m.show_viewport) for m in mesh.modifiers])

    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output), export_format="GLB", export_yup=True,
        # Applying modifiers bakes the Armature modifier and removes the skin
        # from the glTF. Keep it unapplied so the rig is exported.
        export_animations=True, export_apply=False,
    )
    print(f"RIGGED {output.name}: bones={len(rig.data.bones)}, groups={len(mesh.vertex_groups)}, skinning={skinning}")


for source_path, output_path in SPECS:
    rig_one(source_path, output_path)
