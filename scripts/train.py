import argparse
import configparser
import datetime
import os
import time

import torch
import torch.optim as optim
from tqdm import tqdm

from dataset import CloudDataset, TreeDataset
from model import build_model


def get_timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def save(model, output, optimizer, scheduler, losses, epoch, config, checkpoint=False):
    model.save(f"{output}/{get_timestamp()}_{epoch + 1}.mlp")

    if checkpoint:
        checkpoint_path = f"{output}/checkpoints"
        os.makedirs(checkpoint_path, exist_ok=True)
        torch.save(
            {
                "config": config,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "losses": losses,
            },
            f"{checkpoint_path}/{get_timestamp()}_{epoch + 1}.pt",
        )


def train(config, args, dataset, checkpoint=None):
    device = config["general"]["device"]
    tree = config["general"]["model"] == "tree"

    with torch.device(device):
        model = build_model(config)
        if checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])

    loss_fn = torch.nn.MSELoss()

    # Encoding parameters (feature grids) may use their own learning rate, encoding_learning_rate, which defaults to
    # learning_rate
    learning_rate = float(config["training"]["learning_rate"])
    encoding_learning_rate = float(config["training"].get("encoding_learning_rate", learning_rate))
    encoding_params = [p for name, p in model.named_parameters() if name.startswith("input_enc.")]
    other_params = [p for name, p in model.named_parameters() if not name.startswith("input_enc.")]
    groups = [{"params": encoding_params, "lr": encoding_learning_rate}]
    if other_params:
        groups.append({"params": other_params, "lr": learning_rate})
    optimizer = torch.optim.Adam(groups, lr=learning_rate)

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config["training"]["lr_step_size"]),
        gamma=float(config["training"]["lr_step_gamma"]),
    )

    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if args.save_initial and not args.dry_run:
        model.save(f"{args.output}/{get_timestamp()}_0.mlp")

    model = model.to(device=device)

    start = time.time()
    epoch_start = checkpoint["epoch"] + 1 if checkpoint else 0
    epochs_total = int(config["training"]["epochs"])
    losses = checkpoint["losses"] if checkpoint else []
    on_device = config["general"]["dataset_device"] == device

    def predict(data):
        if not on_device:
            data = [[t.to(device, non_blocking=True) for t in data[0]], data[1].to(device, non_blocking=True)]
        inputs, gt = data
        pred = model(inputs)
        if tree:
            pred = pred + inputs[2]  # Residual on the diffuse shading
        return pred, gt

    epoch = epoch_start - 1
    for epoch in range(epoch_start, epochs_total):
        dataset.shuffle()
        model.train()

        batch_progress = tqdm(dataset, total=len(dataset), desc=f"Epoch {epoch + 1}/{epochs_total}", leave=True)
        loss_sum = 0.0
        for data in batch_progress:
            optimizer.zero_grad()
            pred, gt = predict(data)
            loss = loss_fn(pred, gt)
            loss.backward()
            optimizer.step()

            loss_sum += loss.detach().item()
            batch_progress.set_postfix({"loss": loss.detach().item()})

        scheduler.step()

        # Validation
        model.eval()
        vloss_sum = 0.0
        validation_batches = dataset.get_number_of_validation_batches()
        with torch.no_grad():
            for i in range(validation_batches):
                pred, gt = predict(dataset.get_validation_batch(i))
                vloss_sum += loss_fn(pred, gt).item()

        losses.append((loss_sum / max(len(dataset), 1), vloss_sum / max(validation_batches, 1)))
        print(f"\tTraining loss {losses[-1][0]:.6f}, validation loss {losses[-1][1]:.6f}")

        if not args.dry_run and args.save_all:
            save(model, args.output, optimizer, scheduler, losses, epoch, config, args.checkpoint)

    if not args.dry_run and not args.save_all:
        save(model, args.output, optimizer, scheduler, losses, epoch, config, args.checkpoint)

    print(f"Total training time: {(time.time() - start) / 60:8.2f} m")


def main():
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Train a neural billboard on a packed dataset",
        epilog="This script is part of neural-billboarding-rtr",
    )
    parser.add_argument("config", help="Config file (see configs/paper)")
    parser.add_argument("-o", "--output", default=".", type=str, help="Output directory")
    parser.add_argument("-d", "--dataset", help="Dataset file, overrides the one in the config")
    parser.add_argument("--dry-run", action="store_true", help="Dry run without saving")
    parser.add_argument("-si", "--save-initial", action="store_true", help="Save initial state")
    parser.add_argument("-sa", "--save-all", action="store_true", help="Save every epoch")
    parser.add_argument(
        "-c",
        "--checkpoint",
        action="store_true",
        help="Also save a checkpoint (.pt), which metrics.py reads and training can continue from",
    )
    parser.add_argument("-l", "--load", type=str, help="Load a checkpoint and continue training from there")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    checkpoint = None
    if args.load:
        checkpoint = torch.load(args.load, weights_only=False)
        config = checkpoint["config"]
    else:
        config = configparser.ConfigParser()
        if not config.read(args.config):
            raise SystemExit(f"Cannot read {args.config}")
    if args.dataset:
        config["training"]["dataset"] = args.dataset

    # The config as trained, with the dataset override
    if not args.dry_run:
        with open(os.path.join(args.output, os.path.basename(args.config)), "w") as file:
            config.write(file)

    dtypes = {"float16": torch.float16, "float32": torch.float32, "float64": torch.float64}
    dtype = dtypes[config["general"]["dtype"]]

    # The dataset is kept on the training device, or on the CPU and moved per batch
    config["general"]["dataset_device"] = (
        config["general"]["device"]
        if config["training"].get("keep_on_device", "true").lower() in ("true", "yes", "1")
        else "cpu"
    )

    torch.set_default_device(config["general"]["dataset_device"])
    torch.set_default_dtype(dtype)
    if dtype == torch.float32:
        torch.set_float32_matmul_precision("high")

    if config["general"]["model"] == "tree":
        dataset = TreeDataset(config)
    else:
        dataset = CloudDataset(config)

    train(config, args, dataset, checkpoint)


if __name__ == "__main__":
    main()
