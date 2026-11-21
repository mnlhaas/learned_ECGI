import os
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import random

import numpy as np
import torch

from training.trainer import Trainer


def main(device, config_path):
    config = json.load(open(config_path))

    # seeds, double precision and a fixed number of threads
    seed = config["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

    Trainer(config, device).train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bilevel training of the learned regularizer")
    parser.add_argument("--device", "-d", type=str, default="cuda:0", help="Device (e.g., cpu or cuda:n)")
    parser.add_argument("--config", "-c", type=str, default="training/config_train_ecgi.json", help="Path to training config json")
    args = parser.parse_args()
    main(args.device, args.config)
