"""Combine Mixamo FBX animations into one character.glb for FaintGuard.
Usage: blender -b -P merge_mixamo.py -- <folder_with_fbx> <output.glb>"""
import os
import sys

import bpy

CLIPS = {
    "Idle": "Idle.fbx",
    "Walk": "Walk.fbx",
    "Run": "Run.fbx",
    "DizzyIdle": "DizzyIdle.fbx",
    "Fall": "Fall.fbx",
}


def read_args() -> tuple[str, str]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) != 2:
        raise SystemExit("Usage: blender -b -P merge_mixamo.py -- <folder_with_fbx> <output.glb>")
    return argv[0], argv[1]


def import_fbx(path: str) -> list:
    if not os.path.isfile(path):
        raise SystemExit(f"Missing file: {path}")
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.fbx(filepath=path)
    except RuntimeError as err:
        raise SystemExit(f"Could not import {path}: {err}")
    return [obj for obj in bpy.data.objects if obj not in before]


def find_armature(objects: list, path: str):
    armature = next((obj for obj in objects if obj.type == "ARMATURE"), None)
    if armature is None or armature.animation_data is None or armature.animation_data.action is None:
        raise SystemExit(f"No animated skeleton found in {path}")
    return armature


def main() -> None:
    source_dir, output_path = read_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    main_armature = None
    for clip_name, file_name in CLIPS.items():
        path = os.path.join(source_dir, file_name)
        new_objects = import_fbx(path)
        armature = find_armature(new_objects, path)
        action = armature.animation_data.action
        action.name = clip_name
        action.use_fake_user = True
        if main_armature is None:
            main_armature = armature
            if not any(obj.type == "MESH" for obj in new_objects):
                raise SystemExit(f"{file_name} has no body (mesh). Download it from Mixamo 'With Skin'.")
        else:
            for obj in new_objects:
                bpy.data.objects.remove(obj, do_unlink=True)

    main_armature.animation_data.action = None
    for clip_name in CLIPS:
        action = bpy.data.actions[clip_name]
        track = main_armature.animation_data.nla_tracks.new()
        track.name = clip_name
        track.strips.new(clip_name, int(action.frame_range[0]), action)

    for action in list(bpy.data.actions):
        if action.name not in CLIPS:
            bpy.data.actions.remove(action)
    try:
        bpy.data.orphans_purge(do_recursive=True)
    except (AttributeError, RuntimeError) as err:
        print(f"Skipped purging unused data ({err})")

    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    except OSError as err:
        raise SystemExit(f"Could not create output folder: {err}")
    try:
        bpy.ops.export_scene.gltf(
            filepath=output_path,
            export_format="GLB",
            export_animations=True,
            export_animation_mode="NLA_TRACKS",
            export_apply=True,
        )
    except RuntimeError as err:
        raise SystemExit(f"Export failed: {err}")
    print(f"Saved {output_path} with clips: {', '.join(CLIPS)}")


main()
