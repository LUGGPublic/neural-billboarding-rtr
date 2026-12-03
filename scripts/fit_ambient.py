"""Fit the ambient term k_a of the diffuse shading the foliage model adds its residual to, by least squares.

pack_dataset.py calls this when it packs a tree dataset. As a script it works on a packed file:

    python fit_ambient.py DATASET.pt                  print the k_a that fits DATASET best
    python fit_ambient.py DATASET.pt --write          also store it in DATASET
    python fit_ambient.py DATASET.pt --compare R G B  also report the error of another k_a
    python fit_ambient.py EVAL.pt --set R G B         store a given k_a, e.g. the training set's in its evaluation set

The shading is the one the loader and BillboardTree.frag compute, per colour channel:

    pi = albedo * (max(n . l, 0) + k_a)

The error is the squared difference of the reference and the shading, both composited over white with the albedo
alpha, summed over pixels and averaged over images. The composited difference alpha * (ref - pi) is linear in k_a,
so the minimiser per channel is

    k_a = sum(alpha^2 * albedo * (ref - albedo * max(n . l, 0))) / sum(alpha^2 * albedo^2)
"""

import argparse

import torch

from pack_dataset import PACKED_FORMAT


def fit(color, albedo, normal, light, device, compare=()):
    """The least squares k_a, its error, and the error of each k_a in compare.

    color (images * H * W, 3), albedo (H, W, 4), normal (H, W, 3) in [-1, 1], light (images, 3) as stored in a packed
    file: normalized and shifted to [0, 1], the direction the light travels.
    """
    albedo = albedo.reshape(-1, 4).to(device=device, dtype=torch.float64)
    alpha, albedo = albedo[:, 3:4], albedo[:, 0:3]
    normal = normal.reshape(-1, 3).to(device=device, dtype=torch.float64)
    normal = normal / (normal.norm(dim=-1, keepdim=True) + 1e-8)
    light = -(light.to(device=device, dtype=torch.float64) * 2.0 - 1.0)  # Towards the light, as in the loader
    pixels = albedo.shape[0]
    images = light.shape[0]

    # The error as a quadratic in k_a, so any k_a can be scored afterwards:
    # sum(alpha^2 (d - albedo k_a)^2) = s_dd - 2 k_a s_da + k_a^2 s_aa, with d = ref - albedo * max(n . l, 0)
    s_dd = torch.zeros(3, dtype=torch.float64, device=device)
    s_da = torch.zeros(3, dtype=torch.float64, device=device)
    s_aa = images * (alpha**2 * albedo**2).sum(0)

    for i in range(images):
        ref = color[i * pixels : (i + 1) * pixels, 0:3].to(device=device, dtype=torch.float64)
        ndotl = (normal * light[i]).sum(-1, keepdim=True).clamp(min=0.0)
        d = ref - albedo * ndotl
        s_da += (alpha**2 * albedo * d).sum(0)
        s_dd += (alpha**2 * d**2).sum(0)
        print(f"\r\tFitting k_a: image {i + 1}/{images}", end="")
    print()

    ka = (s_da / s_aa).clamp(min=0.0)

    def error(k):
        k = torch.as_tensor(k, dtype=torch.float64, device=device)
        return ((s_dd - 2.0 * k * s_da + k**2 * s_aa).sum() / images).item()

    return ka.cpu(), error(ka), [(k, error(k)) for k in compare]


def main():
    parser = argparse.ArgumentParser(description="Fit the ambient term of the foliage model's diffuse shading")
    parser.add_argument("dataset", help="A packed tree dataset (.pt)")
    parser.add_argument("--write", action="store_true", help="Store the fitted k_a in the dataset file")
    parser.add_argument(
        "--compare", type=float, nargs=3, action="append", default=[], metavar=("R", "G", "B"),
        help="Also report the error of this k_a (can be given more than once)",
    )
    parser.add_argument(
        "--set", type=float, nargs=3, metavar=("R", "G", "B"),
        help=("Store this k_a instead of fitting one. An evaluation set should be shaded with the k_a fitted on "
              "its training set, not with one fitted on itself"),
    )
    args = parser.parse_args()

    blob = torch.load(args.dataset, mmap=True, map_location="cpu")
    if blob.get("format") != PACKED_FORMAT or "albedo" not in blob:
        raise SystemExit(f"{args.dataset} is not a tree dataset written by pack_dataset.py")

    if args.set is not None:
        ka = torch.tensor(args.set, dtype=torch.float64)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ka, err, compared = fit(blob["color"], blob["albedo"], blob["normal"], blob["light"], device, args.compare)
        print(f"k_a = {ka.tolist()}")
        print(f"error {err:.3f} (squared error per image, composited over white)")
        for k, e in compared:
            print(f"error {e:.3f} for k_a = {k}")

    if args.write or args.set is not None:
        blob = torch.load(args.dataset, map_location="cpu")
        blob["ka"] = ka.to(torch.float32)
        torch.save(blob, args.dataset)
        print(f"Stored k_a = {ka.tolist()} in {args.dataset}")


if __name__ == "__main__":
    main()
