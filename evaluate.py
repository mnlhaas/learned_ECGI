import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from problems.activation import activation_map, map_metrics
from utils import Dataset

METHODS = ("learned", "tv", "tik1")


def ci(x):
    """Mean and half width of the 95% confidence interval (t distribution)."""
    x = np.asarray(x, float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def ecgi_tables(entries, values, metrics):
    """Per pacing site: interval over the sequences of that site (one per heart). All sites: interval over the heart
    means of the four sequences. values[method][sequence][metric]; also the paired differences learned - TV."""
    sites = sorted({e["site"] for e in entries})
    hearts = sorted({e["geometry_id"] for e in entries})

    for metric in metrics:
        print(f"\n{metric}" + "".join(f"{s:>20}" for s in sites) + f"{'all sites':>20}")

        # value of every sequence, for every method and for the paired difference
        rows = {}
        for m in METHODS:
            rows[m] = {Path(e["file"]).stem: values[m][Path(e["file"]).stem][metric] for e in entries}
        rows["learned - TV"] = {k: rows["learned"][k] - rows["tv"][k] for k in rows["learned"]}

        for label, row in rows.items():
            cells = []
            for site in sites:
                cells.append(ci([row[Path(e["file"]).stem] for e in entries if e["site"] == site]))
            heart_means = [np.mean([row[Path(e["file"]).stem] for e in entries if e["geometry_id"] == h]) for h in hearts]
            cells.append(ci(heart_means))
            print(f"{label:<14}" + "".join(f"{m:>12.4f}+-{c:<6.4f}" for m, c in cells))


def main(config_path):
    config = json.load(open(config_path))
    data, out = Dataset(config["dataset"]), Path(config["out_dir"])
    results = json.loads((out / "results.json").read_text())
    test = data.subset("test")

    # planar problems: error of every test field, paired with the baseline of lower validation error
    if config["tables"] == "planar":
        err = {}
        for m in METHODS:
            err[m] = np.concatenate([results[m]["test"][Path(e["file"]).stem]["l2_columns"] for e in test])
            mean, half = ci(err[m])
            print(f"{m:<8} lambda {results[m]['lam']:<10.4g} L2 error {mean:.4f} +- {half:.4f}")

        best = min(("tv", "tik1"), key=lambda m: results[m]["val_l2"])
        mean, half = ci(err["learned"] - err[best])
        print(f"learned - {best}: {mean:+.4f} +- {half:.4f}")
        return

    print("relative potential errors on the test set")
    ecgi_tables(test, {m: results[m]["test"] for m in METHODS}, ("l2", "h1"))

    # activation maps of all methods against the maps of the true potentials (computed once)
    path = out / "activation.json"
    if path.exists():
        act = json.loads(path.read_text())
    else:
        act = {m: {} for m in METHODS}
        for e in test:
            s = data.load(e)
            tau_ref = activation_map(s["u"], s["times"], s["heart"])
            for m in METHODS:
                x = np.load(out / "recon" / f"{m}_{results[m]['lam']:.6g}" / f"{s['name']}.npy")
                act[m][s["name"]] = map_metrics(activation_map(x, s["times"], s["heart"]), tau_ref, s["heart"])
            print(s["name"], " ".join(f"{m}: MAE {act[m][s['name']]['mae']:.2f} ms" for m in METHODS), flush=True)
        path.write_text(json.dumps(act, indent=1))

    print("\nactivation maps on the test set (against the maps of the true potentials)")
    ecgi_tables(test, act, ("rel_l2", "cc", "sc", "mae", "rmse"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tables of the test results")
    parser.add_argument("--config", "-c", type=str, default="problems/config_recon_ecgi.json", help="Path to reconstruction config json")
    main(parser.parse_args().config)
