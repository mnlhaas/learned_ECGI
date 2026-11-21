import os
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.base_methods import reconstruct_tikhonov, reconstruct_tv, tv_operators
from models.filters import build_operators
from models.optimization import reconstruct_learned
from utils import Dataset, load_model, relative_error


class Reconstruction:
    """Reconstructions of the learned regularizer (lam of the training) and of TV and first-order Tikhonov with lam
    selected on the validation set: logarithmic grid, extended while the best value is at its edge, refined by 2^(+-1/4)."""

    def __init__(self, config, device):
        self.config, self.device = config, torch.device(device)
        self.data = Dataset(config["dataset"])
        self.out = Path(config["out_dir"])
        self.learned, self.tv_pre, self.tv_state, self.ops_key = {}, {}, {}, None

        for method, cfg in config["methods"].items():
            if "checkpoint" in cfg:
                self.learned[method] = load_model(cfg["checkpoint"], self.device)

    def reconstruct(self, method, lam, entry):
        """Reconstruction of one sample, saved in out_dir/recon and loaded from there if it exists."""
        path = self.out / "recon" / f"{method}_{lam:.6g}" / f"{Path(entry['file']).stem}.npy"
        if path.exists():
            return np.load(path)
        s = self.data.load(entry, self.config["frame_stride"])

        if method in self.learned:
            model, cfg = self.learned[method]

            # operators of one heart at a time on the device
            if self.ops_key != (method, entry["heart"]):
                self.ops = None
                torch.cuda.empty_cache()
                self.ops = build_operators(s["heart"], model.blocks, model.J, cfg["operator_cache"], self.device, cfg["deterministic"])
                self.ops_key = (method, entry["heart"])

            z = torch.as_tensor(s["z"], device=self.device)
            x = reconstruct_learned(model, self.ops, z, lam, continuation=cfg["solver_params"]["continuation"])[0].cpu().numpy()

        elif method == "tv":
            # warm start from the last solve of the same sample
            if entry["heart"] not in self.tv_pre:
                self.tv_pre[entry["heart"]] = tv_operators(s["heart"], self.device)
            x, self.tv_state[path.stem] = reconstruct_tv(s["z"], lam, self.tv_pre[entry["heart"]], warm=self.tv_state.get(path.stem))

        elif method == "tik1":
            x = reconstruct_tikhonov(s["heart"], s["z"], lam)

        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
        return x

    def errors(self, method, lam, entries):
        """Relative L2 and H1 errors of every sample (pooled over its columns) and the L2 error of every column."""
        out = {}
        for e in entries:
            s = self.data.load(e, self.config["frame_stride"])
            x, u, M, S = self.reconstruct(method, lam, e), s["u"], s["heart"]["M"], s["heart"]["S"]
            d = x - u
            columns = np.sqrt(np.einsum("ij,ij->j", d, M @ d) / np.einsum("ij,ij->j", u, M @ u))
            out[s["name"]] = dict(l2=relative_error(x, u, M), h1=relative_error(x, u, M + S), l2_columns=columns.tolist())
        return out

    def mean_error(self, method, lam, entries):
        return float(np.mean([v["l2"] for v in self.errors(method, lam, entries).values()]))

    def tune(self, method, entries):
        cfg = self.config["methods"][method]
        factors = sorted(cfg["factors"])

        # logarithmic grid around the initial lam
        scores = {}
        for f in factors:
            scores[cfg["lam"] * f] = self.mean_error(method, cfg["lam"] * f, entries)

        # extend the grid while the best value lies at its edge
        for _ in range(8):
            grid, best = sorted(scores), min(scores, key=scores.get)
            if best == grid[0]:
                lam = grid[0] * factors[0] / factors[1]
            elif best == grid[-1]:
                lam = grid[-1] * factors[-1] / factors[-2]
            else:
                break
            scores[lam] = self.mean_error(method, lam, entries)

        # refine around the best value
        best = min(scores, key=scores.get)
        for f in (2 ** -0.25, 2 ** 0.25):
            scores[best * f] = self.mean_error(method, best * f, entries)
        best = min(scores, key=scores.get)

        print(f"{method}: lambda = {best:.6g} (validation error {scores[best]:.4f})", flush=True)
        return best

    def run(self):
        val, test = self.data.subset("val"), self.data.subset("test")
        results = {}
        for method in self.config["methods"]:
            if method in self.learned:
                lam = 1.0
            else:
                lam = self.tune(method, val)

            verrs, errs = self.errors(method, lam, val), self.errors(method, lam, test)
            results[method] = dict(lam=lam,
                                   val_l2=float(np.mean([v["l2"] for v in verrs.values()])),
                                   l2=float(np.mean([v["l2"] for v in errs.values()])),
                                   h1=float(np.mean([v["h1"] for v in errs.values()])),
                                   test=errs)
            print(f"{method}: test L2 {results[method]['l2']:.4f}, H1 {results[method]['h1']:.4f}", flush=True)

            # results after every method
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction and comparison on the test set")
    parser.add_argument("--device", "-d", type=str, default="cuda:0", help="Device (e.g., cpu or cuda:n)")
    parser.add_argument("--config", "-c", type=str, default="problems/config_recon_ecgi.json", help="Path to reconstruction config json")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    Reconstruction(json.load(open(args.config)), args.device).run()
