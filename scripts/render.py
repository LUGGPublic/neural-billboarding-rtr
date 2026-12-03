"""Render a dataset with Blender: images of an object under random light directions, from random or fixed views.

    python render.py SCENE.blend -n 500 -o OUTPUT_DIR [camera and light options] [--blender BLENDER]

The .blend must contain a camera called 'Camera' and a light called 'Light', with the object at the origin. Render
settings (engine, samples, film transparency) come from the .blend. OUTPUT_DIR receives:

    color0000.exr ...  premultiplied RGBA
    camera.csv         camera position per image
    light.csv          direction the light travels per image
    transforms.json    camera poses in the NeRF synthetic format, with the light direction per frame
    albedo.exr         with --albedo_normal: diffuse colour and coverage, from the .blend's compositor
    normal.exr         with --albedo_normal: world space normal mapped to [0, 1], from the .blend's compositor

Foliage is rendered from one fixed view (--fixed_camera --albedo_normal). Its .blend has a compositor File Output
node with the slots 'albedo' (Diffuse Color pass with the render alpha) and 'normal' (Normal pass mapped from
[-1, 1] to [0, 1], with the render alpha). Neither depends on the light, so the first frame's are kept.
"""

import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess

# Runs inside Blender, with SETTINGS defined before it
BLENDER_SCRIPT = """
import bpy
import json
import os

import mathutils
import numpy as np

if SETTINGS["seed"] is not None:
    np.random.seed(SETTINGS["seed"])


def look_at(pos, target, up):
    f = (pos - target).normalized()
    u = up.normalized()
    s = (f.cross(u)).normalized()
    u = (s.cross(f)).normalized()

    rot = mathutils.Matrix(((s.x, s.y, s.z, -s.dot(pos)),
                            (u.x, u.y, u.z, -u.dot(pos)),
                            (f.x, f.y, f.z, -f.dot(pos)),
                            (0.0, 0.0, 0.0, 1.0)))
    return rot.transposed()


def random_on_sphere(radius):
    x = np.random.normal()
    y = np.random.normal()
    z = np.random.normal()
    r = radius / np.linalg.norm(np.array([x, y, z]))
    return mathutils.Vector((r * x, r * y, r * z))


def random_on_circle(radius):
    theta = 2.0 * np.pi * np.random.random()
    return mathutils.Vector((radius * np.cos(theta), radius * np.sin(theta)))


def render():
    scene = bpy.context.scene
    camera = bpy.data.objects["Camera"]
    light = bpy.data.objects["Light"]
    output = SETTINGS["output"]
    height = SETTINGS["camera_height"]

    scene.render.resolution_x = SETTINGS["resolution_x"]
    scene.render.resolution_y = SETTINGS["resolution_y"]
    scene.render.image_settings.file_format = "OPEN_EXR"

    # Compositor file outputs go to a subfolder of the output, and are only enabled for the albedo and normal passes
    if scene.use_nodes and scene.node_tree is not None:
        for node in scene.node_tree.nodes:
            if node.type == "OUTPUT_FILE":
                node.base_path = os.path.join(output, "passes")
                if SETTINGS["albedo_normal"]:
                    node.mute = False

    # Blender cameras look down -Z with +Y up, the convention of the NeRF synthetic format, so matrix_world is
    # written as it is
    transforms = {"camera_angle_x": camera.data.angle_x, "frames": []}

    for frame in range(SETTINGS["images"]):
        if not SETTINGS["fixed_camera"]:
            if SETTINGS["camera_circle"]:
                cam_pos = mathutils.Vector((*random_on_circle(SETTINGS["camera_radius"]), height))
            else:
                cam_pos = random_on_sphere(SETTINGS["camera_radius"])

            camera.matrix_world.identity()
            camera.matrix_world[0].w = cam_pos.x
            camera.matrix_world[1].w = cam_pos.y
            camera.matrix_world[2].w = cam_pos.z

            rot = look_at(camera.location, mathutils.Vector((0.0, 0.0, height)), mathutils.Vector((0.0, 0.0, 1.0)))
            camera.matrix_world[0].xyz = rot[0].xyz
            camera.matrix_world[1].xyz = rot[1].xyz
            camera.matrix_world[2].xyz = rot[2].xyz

        # The light shines along its local -Z, which look_at points along light_dir
        if SETTINGS["light_direction"] is not None:
            light_dir = mathutils.Vector(SETTINGS["light_direction"]).normalized()
        else:
            light_dir = random_on_sphere(1.0)

        light.matrix_world.identity()
        rot = look_at(light.location, light_dir, mathutils.Vector((0.0, 0.0, 1.0)))
        light.matrix_world[0].xyz = rot[0].xyz
        light.matrix_world[1].xyz = rot[1].xyz
        light.matrix_world[2].xyz = rot[2].xyz

        # The frame number names the compositor outputs
        scene.frame_set(frame)
        scene.render.filepath = os.path.join(output, f"color{frame:04d}")
        bpy.ops.render.render(write_still=True)

        with open(os.path.join(output, "camera.csv"), "a") as file:
            file.write(f"{camera.location.x}, {camera.location.y}, {camera.location.z}\\n")
        with open(os.path.join(output, "light.csv"), "a") as file:
            file.write(f"{light_dir.x}, {light_dir.y}, {light_dir.z}\\n")

        # Rewritten every frame, so an interrupted render still leaves a usable file
        transforms["frames"].append({
            "file_path": f"color{frame:04d}",
            "transform_matrix": [list(row) for row in camera.matrix_world],
            "light_direction": list(light_dir),
        })
        with open(os.path.join(output, "transforms.json"), "w") as file:
            json.dump(transforms, file, indent=2)


render()
"""


def main():
    parser = argparse.ArgumentParser(
        prog="render.py",
        description="Render a dataset using Blender",
        epilog="This script is part of neural-billboarding-rtr",
    )
    parser.add_argument(
        "blend",
        help=("A *.blend file to render. It must contain a camera called 'Camera' and a light called 'Light'. The "
              "object to capture is assumed to be placed at the origin."),
    )
    parser.add_argument("-n", "--number_of_images", type=int, default=1, help="Number of images to render")
    parser.add_argument(
        "-o", "--output", help="Output folder (default: renders/<timestamp> in the current directory)"
    )
    parser.add_argument("-x", "--resolution_x", type=int, default=1000, help="Image width")
    parser.add_argument("-y", "--resolution_y", type=int, default=1000, help="Image height")
    parser.add_argument(
        "-fc",
        "--fixed_camera",
        action="store_true",
        help="Keep the camera of the .blend for every image and only vary the light (foliage)",
    )
    parser.add_argument("-cr", "--camera_radius", type=float, default=100.0, help="Distance of the camera from the origin")
    parser.add_argument(
        "-cc",
        "--camera_circle",
        action="store_true",
        help="Place the camera on a horizontal circle at --camera_height instead of on a sphere",
    )
    parser.add_argument(
        "-ch", "--camera_height", type=float, default=0.0, help="Height of the camera circle and of the camera target"
    )
    parser.add_argument(
        "-ld",
        "--light_direction",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help=("Use this light direction for every image instead of a random one, in the convention of light.csv. "
              "Must not be parallel to the Z axis."),
    )
    parser.add_argument("-s", "--seed", type=int, help="Seed for the random camera and light directions")
    parser.add_argument(
        "-an",
        "--albedo_normal",
        action="store_true",
        help="Enable the compositor File Output node and keep its 'albedo' and 'normal' outputs (foliage)",
    )
    parser.add_argument("--blender", default="blender", help="Blender executable to render with")
    parser.add_argument(
        "--keep_passes",
        action="store_true",
        help="Keep the per frame compositor outputs in OUTPUT/passes",
    )
    args = parser.parse_args()

    if args.light_direction is not None:
        x, y, z = args.light_direction
        if x * x + y * y < 1e-6 * (x * x + y * y + z * z):
            # look_at uses +Z as its up vector and cannot build a rotation around it
            parser.error("--light_direction must not be parallel to the Z axis")

    output = args.output or os.path.join("renders", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = os.path.abspath(output)
    if os.path.exists(os.path.join(output, "light.csv")):
        parser.error(f"{output} already holds a render")
    os.makedirs(output, exist_ok=True)

    settings = {
        "output": output,
        "images": args.number_of_images,
        "resolution_x": args.resolution_x,
        "resolution_y": args.resolution_y,
        "fixed_camera": args.fixed_camera,
        "camera_radius": args.camera_radius,
        "camera_circle": args.camera_circle,
        "camera_height": args.camera_height,
        "light_direction": args.light_direction,
        "seed": args.seed,
        "albedo_normal": args.albedo_normal,
    }
    script = f"import json\nSETTINGS = json.loads({json.dumps(settings)!r})\n" + BLENDER_SCRIPT
    subprocess.run([args.blender, "--background", args.blend, "--python-expr", script], check=True)

    # The albedo and normal passes do not depend on the light, keep the first frame's
    passes = os.path.join(output, "passes")
    if args.albedo_normal:
        for name in ("albedo", "normal"):
            frames = sorted(glob.glob(os.path.join(passes, f"{name}*.exr")))
            if not frames:
                raise SystemExit(f"The compositor wrote no '{name}' output, see the docstring of render.py")
            shutil.copy(frames[0], os.path.join(output, f"{name}.exr"))
    if os.path.isdir(passes) and not args.keep_passes:
        shutil.rmtree(passes)

    print(f"Rendered {args.number_of_images} images into {output}")


if __name__ == "__main__":
    main()
