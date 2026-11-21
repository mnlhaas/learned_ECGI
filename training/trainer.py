import json
import os
import time

import numpy as np
import torch
from torch.utils import tensorboard

from models.filters import build_operators
from models.optimization import gauge, hypergradient, pooled_loss, reconstruct_learned
from models.regularizer import LearnedRegularizer
from utils import Dataset, active_frames, relative_error


class Trainer:
    """Bilevel training of the learned regularizer: every update solves the reconstruction problems of
    functions_per_step training sequences and differentiates them implicitly."""

    def __init__(self, config, device):
        self.config, self.device = config, torch.device(device)
        tp = config["training_options"]

        self.data = Dataset(config["dataset"])
        self.train_entries, self.val_entries = self.data.subset("train"), self.data.subset("val")
        self.stride = config["frame_stride"]
        self.lam = 1.0
        self.model = LearnedRegularizer(**config["model_params"]).to(self.device)

        # experiment directory with the config, the checkpoints and tensorboard
        self.exp_dir = os.path.join(config["logging_info"]["log_dir"], config["exp_name"])
        os.makedirs(os.path.join(self.exp_dir, "checkpoints"), exist_ok=True)
        with open(os.path.join(self.exp_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        self.writer = tensorboard.SummaryWriter(os.path.join(self.exp_dir, "tensorboard"))
        self.ops_heart, self.ops = None, None

        # initialization from three training sequences: filter magnitudes, equal block energies, overall scale
        cal = [self.problem(self.train_entries[i]) for i in config["calibration"]["train_functions"]]
        truths = []
        for s, ops in cal:
            fa = active_frames(s["u"].cpu().numpy(), ops["d"].cpu().numpy())
            truths.append((s["u"][:, fa[fa > 0]], ops))
        self.model.calibrate(truths)
        self.scale_search(truths, cal, config["calibration"]["energy_ratios"])
        self.save_checkpoint("init")

        # one learning rate for the radial filter coefficients, one for the potentials
        potentials = list(self.model.w.values()) + list(self.model.log_delta.values()) + list(self.model.log_delta_tilde.values())
        self.optimizer = torch.optim.Adam([{"params": list(self.model.xi.values()), "lr": tp["lr_filters"]},
                                           {"params": potentials, "lr": tp["lr_potentials"]}])

    @torch.no_grad()
    def scale_search(self, truths, samples, ratios):
        """Overall weight: lam R(u_true) / data term among `ratios`, chosen by the training loss of the calibration sequences."""
        data = np.mean([float((0.5 * (ops["A"] @ s["u"] - s["z"]) ** 2).sum(0).mean()) for s, ops in samples])
        reg = np.mean([float(self.model.energy(u, ops).mean()) for u, ops in truths])
        base = [p.clone() for p in self.model.w.values()]

        # from strong to weak regularization, until the loss rises again
        scores = {}
        for r in sorted(ratios, reverse=True):
            for p, v in zip(self.model.w.values(), base):
                p.copy_(v + float(np.log(r * data / (self.lam * reg))))

            losses = []
            for s, ops in samples:
                with torch.enable_grad():
                    x, _ = reconstruct_learned(self.model, ops, s["z"], self.lam, **self.config["solver_params"])
                losses.append(float(pooled_loss(x, s["u"], ops["M"])))
            scores[r] = float(np.mean(losses))
            self.log(f"scale search: ratio {r:g}, loss {scores[r]:.4f}")

            if len(scores) > 1 and scores[r] > min(scores.values()):
                break

        best = min(scores, key=scores.get)
        for p, v in zip(self.model.w.values(), base):
            p.copy_(v + float(np.log(best * data / (self.lam * reg))))

    def problem(self, entry):
        """Sample on the device and the operators of its heart (one heart at a time on the device)."""
        s = self.data.load(entry, self.stride)
        if self.ops_heart != entry["heart"]:
            self.ops = None
            torch.cuda.empty_cache()
            self.ops = build_operators(s["heart"], self.model.blocks, self.model.J, self.config["operator_cache"], self.device, self.config["deterministic"])
            self.ops_heart = entry["heart"]

        u = gauge(torch.as_tensor(s["u"], device=self.device), self.ops["d"], self.ops["free_mean"])
        return dict(s, u=u, z=torch.as_tensor(s["z"], device=self.device)), self.ops

    def solve(self, entry):
        s, ops = self.problem(entry)
        x, info = reconstruct_learned(self.model, ops, s["z"], self.lam, **self.config["solver_params"])
        return s, ops, x, info

    def validate(self, entries):
        errors = []
        for e in entries:
            s, _, x, _ = self.solve(e)
            errors.append(relative_error(x.cpu().numpy(), s["u"].cpu().numpy(), self.data.heart(e)["M"]))
        return float(np.mean(errors))

    def log(self, msg):
        print(msg, flush=True)
        with open(os.path.join(self.exp_dir, "train.log"), "a") as f:
            f.write(time.strftime("%F %T ") + msg + "\n")

    def save_checkpoint(self, name, **extra):
        path = os.path.join(self.exp_dir, "checkpoints", f"{name}.pth")
        torch.save(dict(model=self.model.state_dict(), config=self.config, **extra), path)

    def train(self):
        tp = self.config["training_options"]

        # training sequences heart by heart, the hearts in random order
        hearts = {}
        for e in self.train_entries:
            hearts.setdefault(e["geometry_id"], []).append(e)
        order = np.random.default_rng(self.config["seed"]).permutation(len(hearts))
        queue = []
        for h in order:
            queue += hearts[list(hearts)[h]]

        val = [self.val_entries[i] for i in tp["val_functions"]]
        B = tp["functions_per_step"]
        best, since, decays = np.inf, 0, 0

        for step in range(tp["n_steps"] + 1):
            t0 = time.time()

            # hypergradient averaged over B training sequences
            self.optimizer.zero_grad()
            losses = []
            for j in range(B):
                s, ops, x, info = self.solve(queue[(step * B + j) % len(queue)])
                losses.append(hypergradient(self.model, ops, x, s["u"], s["z"], self.lam, **self.config["adjoint_params"]))
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad /= B
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), tp["clip"]))

            msg = f"step {step} loss {np.mean(losses):.4f} grad norm {grad_norm:.3g}"
            self.writer.add_scalar("train/loss", np.mean(losses), step)

            # validation, best checkpoint and learning rate halving on a plateau
            if step % tp["val_every"] == 0:
                val_err = self.validate(val)
                self.writer.add_scalar("val/error", val_err, step)
                msg += f" validation {val_err:.4f}"

                if val_err < best:
                    best, since = val_err, 0
                    self.save_checkpoint("best", step=step, val_err=val_err)
                else:
                    since += 1

                if since >= tp["patience"]:
                    since = 0
                    if decays < tp["max_decays"]:
                        decays += 1
                        for g in self.optimizer.param_groups:
                            g["lr"] *= 0.5
                        msg += " (learning rates halved)"

            self.log(msg + f" ({time.time() - t0:.0f} s)")
            if step == tp["n_steps"]:
                break
            self.optimizer.step()
            self.model.project()

        self.writer.close()
