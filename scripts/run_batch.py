"""Train a list of configs one after the other, each into its own folder, skipping those already trained.

    python run_batch.py OUTPUT_DIR CONFIG.cfg [CONFIG.cfg ...]

Each config trains into OUTPUT_DIR/<config name>, with a checkpoint for metrics.py. A failed run is reported and
the batch continues. Dataset paths in the configs are relative to the current directory.
"""

import argparse
import datetime
import glob
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Train a list of configs one after the other")
    parser.add_argument("output", help="Folder to train into, one subfolder per config")
    parser.add_argument("configs", nargs="+", help="Config files")
    args = parser.parse_args()

    train = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")
    failed = []
    for config in args.configs:
        name = os.path.splitext(os.path.basename(config))[0]
        out = os.path.join(args.output, name)
        if glob.glob(os.path.join(out, "checkpoints", "*.pt")):
            print(f"[{datetime.datetime.now():%H:%M}] {name}: already trained, skipping", flush=True)
            continue

        print(f"[{datetime.datetime.now():%H:%M}] {name}: training", flush=True)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "train.log"), "w") as log:
            result = subprocess.run([sys.executable, train, config, "-o", out, "-c"], stdout=log, stderr=subprocess.STDOUT)
        status = "done" if result.returncode == 0 else f"FAILED ({result.returncode}), see {out}/train.log"
        print(f"[{datetime.datetime.now():%H:%M}] {name}: {status}", flush=True)
        if result.returncode != 0:
            failed.append(name)

    if failed:
        print(f"Failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
