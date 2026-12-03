"""Write the .tree file the renderer loads for a trained foliage model, with its albedo and normal textures.

    python make_tree_files.py RUN_DIR [RUN_DIR ...] [--dataset TRAIN.pt] [--scale S] [--offset O]

RUN_DIR is a folder train.py trained a foliage model into. The training set is the one in the config saved there,
or --dataset. Each RUN_DIR receives:

    albedo.png  albedo and coverage of the training set, linear 8-bit RGBA
    normal.png  normal map of the training set, mapped to [0, 1], with the coverage as alpha
    model.tree  read line by line by TreeBillboard.cpp: the .mlp, the albedo and normal textures (relative to the
                .tree file), the three ambient coefficients k_a, the scale of the billboard and its vertical offset

k_a is the one stored in the training set by pack_dataset.py. The scale is half the width of the billboard in the
demo scene, from SCALE for the trees of the paper or --scale. The renderer stands the bottom edge of the billboard on
the ground; the offset moves the bottom of the trunk to SINK of the billboard's height below the ground.
"""

import argparse
import configparser
import glob
import os
import struct

import numpy as np
import torch
from PIL import Image

# Half the billboard width of the paper's trees in the demo scene, by the prefix of the config name
SCALE = {"broadleaf": 10.0, "jacaranda": 16.0, "othonna": 2.5}

# How far the trunk goes into the ground, as a fraction of the billboard's height
SINK = 0.01


def ground_offset(alpha, scale):
    """Offset that stands the bottom of the trunk SINK into the ground, in world units at the tree's scale."""
    rows = np.nonzero((alpha >= 0.5).any(axis=1))[0]  # The renderer discards below 0.5 coverage
    empty_below = (alpha.shape[0] - 1 - rows.max()) / alpha.shape[0]
    return -(empty_below + SINK) * 2.0 * scale


def to_png(image, path):
    Image.fromarray(np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA").save(path)


def encoding_of(mlp_path):
    """The encoding header of an .mlp file, to report what the renderer will load."""
    with open(mlp_path, "rb") as file:
        header = file.read(16)
    encoding = struct.unpack("I", header[:4])[0]
    if encoding in (4, 5):
        res, phi, features = struct.unpack("III", header[4:16])
        return f"latent texture {res}x{res}, {phi} slice(s), {features} features"
    if encoding == 1:
        return f"frequency encoding, {struct.unpack('I', header[4:8])[0]} frequencies"
    return {0: "no encoding", 2: "hash grid"}.get(encoding, f"encoding {encoding}")


def main():
    parser = argparse.ArgumentParser(description="Write .tree files for trained foliage models")
    parser.add_argument("runs", nargs="+", help="Folders train.py trained foliage models into")
    parser.add_argument("--dataset", help="Training set, instead of the one in the run's config")
    parser.add_argument("--scale", type=float, help="Half the billboard width in the demo scene")
    parser.add_argument("--offset", type=float, help="Vertical offset of the billboard, instead of the computed one")
    args = parser.parse_args()

    for run_dir in args.runs:
        mlps = sorted(glob.glob(os.path.join(run_dir, "*.mlp")))
        configs = glob.glob(os.path.join(run_dir, "*.cfg"))
        if not mlps or not configs:
            print(f"{run_dir}: no .mlp or .cfg, skipping")
            continue

        config = configparser.ConfigParser()
        config.read(configs[0])
        if config["general"]["model"] != "tree":
            print(f"{run_dir}: not a foliage model, skipping")
            continue

        name = os.path.splitext(os.path.basename(configs[0]))[0].split("_")[0]
        scale = args.scale if args.scale is not None else SCALE.get(name)
        if scale is None:
            raise SystemExit(f"{run_dir}: no scale for '{name}', give one with --scale")

        dataset = torch.load(args.dataset or config["training"]["dataset"], mmap=True, map_location="cpu")
        albedo = dataset["albedo"].numpy()
        normal = np.dstack((dataset["normal"].numpy() * 0.5 + 0.5, albedo[..., 3]))
        ka = [float(k) for k in dataset["ka"]]
        to_png(albedo, os.path.join(run_dir, "albedo.png"))
        to_png(normal, os.path.join(run_dir, "normal.png"))

        offset = args.offset if args.offset is not None else round(ground_offset(albedo[..., 3], scale), 3)
        lines = [os.path.basename(mlps[-1]), "albedo.png", "normal.png", *[repr(k) for k in ka], repr(scale), repr(offset)]
        out = os.path.join(run_dir, "model.tree")
        with open(out, "w", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
        print(f"{out}: {encoding_of(mlps[-1])}, k_a {[round(k, 4) for k in ka]}, scale {scale}, offset {offset}")


if __name__ == "__main__":
    main()
