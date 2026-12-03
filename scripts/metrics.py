"""Image metrics of trained models on evaluation sets.

    python metrics.py CHECKPOINT.pt EVAL.pt [CHECKPOINT.pt EVAL.pt ...] [--fp fp16|fp8e4m3] [--csv OUT.csv]

For each checkpoint and evaluation set pair, prints the mean PSNR and FLIP over the evaluation images, and for a
tree model also those of the diffuse shading it adds its residual to: PSNR over the pixels the reference covers,
and FLIP (LDR) of both images composited over white with their own alpha. With --csv, the value of every image is
written as well, one row per image. --fp emulates the precision of the renderer's cooperative vector MLP.
"""

import argparse
import csv

import numpy as np
import torch

import flip_evaluator as flip

from coopvec import FORMATS, emulate_coopvec
from dataset import CloudDataset, TreeDataset
from model import build_model


def alpha_blend_to_white(rgba):
    """Composite premultiplied RGBA (as Blender writes EXRs, and the networks learn) over white."""
    rgb, alpha = rgba[..., :3], rgba[..., 3:]
    return rgb + (1.0 - alpha)


def psnr(ref, test):
    mask = ref[..., 3] != 0
    mse = np.mean((ref[mask] - test[mask]) ** 2.0)
    return np.inf if mse == 0 else -10.0 * np.log10(mse)


def flip_error(ref, test):
    return flip.evaluate(alpha_blend_to_white(ref), alpha_blend_to_white(test), "LDR")[1]


LATENT_STORAGE = ("fp16", "8bit")


def quantize_latent(model, mode):
    """Round the latent texture of a model, in place, to how it would be stored: FP16, or 8 bits with one scale and
    offset per feature channel, as a UNORM texture with a remap would hold it."""
    plane = model.input_enc.plane.data
    if mode == "fp16":
        plane.copy_(plane.half().float())
    elif mode == "8bit":
        lo = plane.amin(dim=(0, 2, 3, 4), keepdim=True)
        hi = plane.amax(dim=(0, 2, 3, 4), keepdim=True)
        plane.copy_(torch.round((plane - lo) / (hi - lo) * 255.0) / 255.0 * (hi - lo) + lo)
    return model


def load_model(path, fp, latent_storage=None):
    checkpoint = torch.load(path, weights_only=False)
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to("cuda").eval()
    if latent_storage is not None:
        quantize_latent(model, latent_storage)
    if fp is not None:
        emulate_coopvec(model, fp)
    return model, config


def precision_tag(fp, latent_storage):
    """The precision column of the CSV, e.g. "fp16" or "fp32/latent-8bit"."""
    tag = fp or "fp32"
    return f"{tag}/latent-{latent_storage}" if latent_storage else tag


def evaluate(checkpoint_path, dataset_path, fp, latent_storage=None):
    model, config = load_model(checkpoint_path, fp, latent_storage)
    tree = config["general"]["model"] == "tree"

    config["training"]["dataset"] = dataset_path
    config["general"]["dataset_device"] = "cuda"
    torch.set_default_device("cuda")
    Dataset = TreeDataset if tree else CloudDataset
    dataset = Dataset(config, evaluate=True)
    H, W = int(dataset.resolution[0]), int(dataset.resolution[1])
    alpha = dataset.albedo[..., 3].cpu().numpy() if tree else None

    rows = []
    with torch.no_grad():
        for i, (inputs, gt) in enumerate(dataset):
            inputs = [t.to("cuda") for t in inputs]
            pred = model(inputs)
            if tree:
                diffuse = inputs[2]
                pred = pred + diffuse
            pred = pred.reshape(H, W, -1).float().cpu().numpy()
            ref = gt.reshape(H, W, -1).float().cpu().numpy()

            if tree:
                # Tree images are opaque where the albedo is, as in the renderer
                pred = np.dstack((pred, alpha))
                ref = np.dstack((ref, alpha))
                pi = np.dstack((diffuse.reshape(H, W, -1).float().cpu().numpy(), alpha))
            else:
                # The exponential output activation is unbounded, the renderer clamps alpha before blending
                pred[..., 3] = np.clip(pred[..., 3], 0.0, 1.0)

            row = {"image": i, "psnr": psnr(ref, pred), "flip": flip_error(ref, pred)}
            if tree:
                row.update(psnr_pi=psnr(ref, pi), flip_pi=flip_error(ref, pi))
            rows.append(row)
            print(f"\r\tImage {i + 1}/{len(dataset)}", end="")
    print()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Image metrics of trained models on evaluation sets")
    parser.add_argument("pairs", nargs="+", help="Checkpoint and evaluation set, repeated")
    parser.add_argument("--fp", choices=FORMATS, help="Emulate the precision of the renderer's cooperative vectors")
    parser.add_argument("--csv", help="Write per image values to this file")
    parser.add_argument("--latent-storage", choices=LATENT_STORAGE,
                        help="Round the latent texture to this storage format first (latent texture models only)")
    args = parser.parse_args()

    if len(args.pairs) % 2:
        parser.error("give checkpoints and evaluation sets in pairs")

    tag = precision_tag(args.fp, args.latent_storage)
    all_rows = []
    for checkpoint_path, dataset_path in zip(args.pairs[0::2], args.pairs[1::2]):
        rows = evaluate(checkpoint_path, dataset_path, args.fp, args.latent_storage)
        mean = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k != "image"}
        summary = f"PSNR {mean['psnr']:7.3f} dB  FLIP {mean['flip']:.4f}"
        if "psnr_pi" in mean:
            summary += f"   |  Pi: PSNR {mean['psnr_pi']:7.3f} dB  FLIP {mean['flip_pi']:.4f}"
        print(f"{checkpoint_path}\n  on {dataset_path} ({len(rows)} images, {tag}): {summary}")
        for r in rows:
            r.update(checkpoint=checkpoint_path, dataset=dataset_path, precision=tag)
        all_rows += rows

    if args.csv:
        fields = ["checkpoint", "dataset", "precision", "image", "psnr", "flip", "psnr_pi", "flip_pi"]
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    main()
