import json
from pathlib import Path

import numpy as np
import torch

from data_generation.utils_data import load_sparse
from models.regularizer import LearnedRegularizer


class Dataset:
    """Dataset written by data_generation: dataset.json, hearts/*.npz (mesh, mass matrices, gradient, forward matrix)
    and {train,val,test}/*.npz (truth u and measurements z, z_noisy, one column per time step)."""

    def __init__(self, path):
        self.dir = Path(path)
        self.info = json.loads((self.dir / "dataset.json").read_text())
        self.hearts = {}

    def subset(self, name):
        return [s for s in self.info["samples"] if s["subset"] == name]

    def heart(self, entry):
        """Mesh data of one heart, loaded once."""
        if entry["heart"] not in self.hearts:
            h = dict(np.load(self.dir / entry["heart"]))
            for name in ("M", "S", "G"):
                h[name] = load_sparse(h, name)
            self.hearts[entry["heart"]] = h
        return self.hearts[entry["heart"]]

    def load(self, entry, stride=1):
        """Truth u, noisy measurements z and the mesh of one sample, every stride-th time step from t = 0."""
        d = np.load(self.dir / entry["file"])
        fr = np.arange(0, d["u"].shape[1], stride)
        return dict(u=d["u"][:, fr], z=d["z_noisy"][:, fr], times=d["times"][fr], heart=self.heart(entry), name=Path(entry["file"]).stem)


def active_frames(u, d, rel=1e-3):
    """Frames whose norm exceeds rel times the largest frame norm."""
    e = np.sqrt((d[:, None] * u * u).sum(0))
    return np.where(e > rel * e.max())[0]


def relative_error(x, u, M):
    """Space-time relative error (sum_t ||x_t - u_t||_M^2 / sum_t ||u_t||_M^2)^(1/2)."""
    e = x - u
    return float(np.sqrt(np.einsum("it,it", e, M @ e) / np.einsum("it,it", u, M @ u)))


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = LearnedRegularizer(**ck["config"]["model_params"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck["config"]
