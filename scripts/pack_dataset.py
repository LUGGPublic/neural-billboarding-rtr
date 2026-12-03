"""Pack folders of images rendered by render.py into the .pt file train.py and metrics.py read.

    python pack_dataset.py cloud OUTPUT.pt FOLDER [FOLDER ...]
    python pack_dataset.py tree  OUTPUT.pt FOLDER [FOLDER ...] [--ka R G B]

A tree dataset gets the ambient term k_a that fits it best (fit_ambient.py), unless --ka is given. Pack an
evaluation set with the k_a of its training set, which pack prints.

Only per-pixel data is stored per pixel. The colour is one row per pixel of every image, image major; what is
constant over an image (light and view direction) is one row per image; and the uv of a pixel follows from its row.

Cloud file:
    format      PACKED_FORMAT
    color       (images * H * W, 4)  RGBA
    light       (images, 3)          normalized, shifted to [0, 1]
    view        (images, 3)          normalized, shifted to [0, 1]
    resolution  (H, W)

Tree file:
    format      PACKED_FORMAT
    color       (images * H * W, 3)  RGB
    light       (images, 3)          normalized, shifted to [0, 1]
    albedo      (H, W, 4)
    normal      (H, W, 3)            remapped to [-1, 1]
    ka          (3,)                 ambient term of the diffuse shading the network adds its residual to
    resolution  (H, W)
"""

import argparse
import glob
import os

import numpy as np
import OpenEXR as exr
import torch

PACKED_FORMAT = "neural-billboards-packed-v2"


def read_exr_rgba(file):
    with exr.File(file) as infile:
        return infile.channels()["RGBA"].pixels


def read_images(folder):
    files = sorted(glob.glob(os.path.join(folder, "color*.exr")))
    if not files:
        raise SystemExit(f"No color*.exr images in {folder}")
    images = []
    for file in files:
        print(f"\r\t{file:128}", end="")
        images.append(read_exr_rgba(file))
    print()
    return images


def read_directions(folder, name, count):
    """Rows of a CSV written by render.py, normalized and shifted to [0, 1]."""
    rows = np.atleast_2d(np.genfromtxt(os.path.join(folder, name), delimiter=","))
    if rows.shape[0] != count:
        raise SystemExit(f"{folder}: {count} images but {rows.shape[0]} rows in {name}")
    rows = rows / np.linalg.norm(rows, axis=-1)[:, np.newaxis] * 0.5 + 0.5
    return torch.tensor(rows, dtype=torch.float32)


def read_cloud_folder(folder):
    print(f"Reading {folder}")
    images = read_images(folder)
    return {
        "color": torch.from_numpy(np.asarray(images, dtype=np.float32)).view(-1, 4),
        "light": read_directions(folder, "light.csv", len(images)),
        # The normalized camera position: the direction to the camera when it looks at the origin
        "view": read_directions(folder, "camera.csv", len(images)),
        "resolution": images[0].shape[0:2],
    }


def read_tree_folder(folder):
    print(f"Reading {folder}")
    images = read_images(folder)
    return {
        "color": torch.from_numpy(np.asarray(images, dtype=np.float32)[..., 0:3]).reshape(-1, 3),
        "light": read_directions(folder, "light.csv", len(images)),
        "albedo": torch.tensor(read_exr_rgba(os.path.join(folder, "albedo.exr"))),
        "normal": torch.tensor(read_exr_rgba(os.path.join(folder, "normal.exr"))[..., 0:3] * 2.0 - 1.0),
        "resolution": images[0].shape[0:2],
    }


def pack_clouds(folders, output):
    parts = [read_cloud_folder(folder) for folder in folders]
    if any(part["resolution"] != parts[0]["resolution"] for part in parts):
        raise SystemExit("The folders have different resolutions")
    torch.save(
        {
            "format": PACKED_FORMAT,
            "color": torch.cat([part["color"] for part in parts]),
            "light": torch.cat([part["light"] for part in parts]),
            "view": torch.cat([part["view"] for part in parts]),
            "resolution": torch.tensor(parts[0]["resolution"]),
        },
        output,
    )


def pack_trees(folders, output, ka=None):
    from fit_ambient import fit

    parts = [read_tree_folder(folder) for folder in folders]
    if any(part["resolution"] != parts[0]["resolution"] for part in parts):
        raise SystemExit("The folders have different resolutions")
    # The view is fixed, so every folder has the same albedo and normal
    blob = {
        "format": PACKED_FORMAT,
        "color": torch.cat([part["color"] for part in parts]),
        "light": torch.cat([part["light"] for part in parts]),
        "albedo": parts[0]["albedo"],
        "normal": parts[0]["normal"],
        "resolution": torch.tensor(parts[0]["resolution"]),
    }
    if ka is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ka, error, _ = fit(blob["color"], blob["albedo"], blob["normal"], blob["light"], device)
        print(f"Fitted k_a = {' '.join(str(k) for k in ka.tolist())} (error {error:.3f})")
    blob["ka"] = torch.as_tensor(ka, dtype=torch.float32)
    torch.save(blob, output)


def main():
    parser = argparse.ArgumentParser(description="Pack rendered images into a dataset file for train.py")
    parser.add_argument("kind", choices=("cloud", "tree"), help="Kind of dataset")
    parser.add_argument("output", help="Dataset file to write (.pt)")
    parser.add_argument("folders", nargs="+", help="Folders written by render.py")
    parser.add_argument(
        "--ka", type=float, nargs=3, metavar=("R", "G", "B"),
        help="Tree datasets: use this ambient term instead of fitting one (the training set's, for an evaluation set)",
    )
    args = parser.parse_args()

    if args.kind == "cloud":
        if args.ka is not None:
            parser.error("--ka is for tree datasets")
        pack_clouds(args.folders, args.output)
    else:
        pack_trees(args.folders, args.output, args.ka)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
