"""Write the .mlp file the renderer loads from a training checkpoint. train.py already writes one at the end of
training; this is for checkpoints of other epochs.

    python export_mlp.py CHECKPOINT.pt [-o OUTPUT.mlp]
"""

import argparse
import os

import torch

from model import build_model


def main():
    parser = argparse.ArgumentParser(
        prog="export_mlp.py",
        description="Save an .mlp file from a checkpoint",
        epilog="This script is part of neural-billboarding-rtr",
    )
    parser.add_argument("checkpoint", help="A checkpoint (.pt) written by train.py -c")
    parser.add_argument("-o", "--output", help="Output file (default: the checkpoint with .mlp as extension)")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.save(args.output or os.path.splitext(args.checkpoint)[0] + ".mlp")


if __name__ == "__main__":
    main()
