# LEARNED SPATIAL PRIORS ON UNSTRUCTURED MESHES

Implementation of **Learning Spatial Priors on Unstructured Meshes for Electrocardiographic Imaging and Beyond** (Haas et al., 2026). The learned variational regularizer combines geodesic steerable filters on curved surfaces with weakly convex potential functions. It is discretized with finite elements, so the same regularizer applies to every mesh, and its parameters are learned by bilevel optimization with implicit differentiation.

The main application is **Electrocardiographic Imaging (ECGI)**, the reconstruction of the epicardial potential from body-surface measurements, on 100 different heart-torso geometries. The backward heat equation and limited-view photoacoustic tomography (PAT) show that the approach is not specific to ECGI.

<p align="center">
  <img src="figures/ecgi_problem.png" width="90%" alt="ECGI forward and inverse problem">
</p>

*ECGI forward and inverse problem. The epicardial potential $u$ on the heart surface $\Gamma_H$ determines the torso potential $v=\mathcal{S}u$, from which the body-surface measurements $\mathbf{z}=\mathcal{A}u$ are obtained. The reconstruction minimizes the data fidelity $\frac12\|\mathcal{A}u-\mathbf{z}^\eta\|_2^2$ plus the learned regularizer $\lambda\mathcal{R}_\theta(u)$.*

## Installation

```bash
conda env create -f environment.yaml
conda activate learned_ECGI
```

## Usage

### 1. Data Generation

`data/meshes/` contains the 100 heart-torso geometries with their fiber directions, epicardium and four pacing sites (LV, RV, APEX, RVOT). For every geometry and pacing site, the ECGI data generation computes eikonal activation times and pseudo-bidomain potentials on the fine mesh, remeshes the epicardium (mesh width 2 mm) and computes the forward matrix to 192 body-surface electrodes. The data are then normalized, split by geometry (80/10/10) and corrupted by noise at 20 dB SNR. The settings are in `data_generation/config_data_ecgi.json`.

```bash
python data_generation/gen_data_ecgi.py                         # all geometries and the dataset
python data_generation/gen_data_ecgi.py --geometries 0 1 2      # only these geometries (e.g. in parallel)
python data_generation/gen_data_ecgi.py --dataset               # only the dataset, after all geometries
python data_generation/gen_data_heat.py --T 2                   # and --T 8
python data_generation/gen_data_pat.py --view half              # and --view quarter
```

### 2. Training

<p align="center">
  <img src="figures/bilevel_learning.png" width="90%" alt="Bilevel learning of the regularizer">
</p>

*Bilevel learning of the regularizer. The inner problem reconstructs the unknown, the outer problem compares it with the ground truth, and implicit differentiation provides the gradients for updating the parameters $\theta$.*

```bash
python train.py --device cuda:0 --config training/config_train_ecgi.json
```

The best checkpoint on the validation set is saved to `runs/<exp_name>/checkpoints/best.pth`, and the training can be monitored with `tensorboard --logdir runs/`. The models of the paper are in `trained_models/`.

### 3. Reconstruction & Evaluation

```bash
python reconstruct.py --device cuda:0 --config problems/config_recon_ecgi.json
python evaluate.py --config problems/config_recon_ecgi.json
```

`reconstruct.py` selects the regularization parameters of TV and first-order Tikhonov regularization on the validation set and reconstructs the test set with all methods. `evaluate.py` prints the tables of the paper: the errors of the potentials and the accuracy of the activation maps with 95% confidence intervals. The configs of the planar problems are `training/config_train_*.json` and `problems/config_recon_*.json`.

## Structure

```text
learned_ECGI/
├── data/
│   └── meshes/                 # 100 heart-torso geometries (input of the ECGI data generation)
├── data_generation/
│   ├── gen_data_ecgi.py        # ECGI simulations, coarse forward model and dataset
│   ├── gen_data_heat.py        # backward heat equation
│   ├── gen_data_pat.py         # limited-view photoacoustic tomography
│   ├── geometry.py             # heart-torso geometry, coarse epicardium and torso mesh
│   ├── simulation.py           # eikonal activation, pseudo-bidomain model, electrodes, forward matrix
│   ├── utils_data.py           # FEM and mesh utilities
│   └── config_data_ecgi.json   # ECGI simulation parameters
├── models/
│   ├── regularizer.py          # learned regularizer (filters and weakly convex potentials)
│   ├── filters.py              # geodesic steerable basis filters on the mesh
│   ├── operators.py            # sparse operators with deterministic products
│   ├── optimization.py         # L-BFGS with graduated nonconvexity, implicit differentiation
│   └── base_methods.py         # FEM total variation and first-order Tikhonov regularization
├── problems/
│   ├── activation.py           # activation maps and their accuracy
│   └── config_recon_*.json     # reconstruction configs
├── trained_models/             # models of the paper
├── training/
│   ├── trainer.py              # bilevel training
│   └── config_train_*.json     # training configs
├── figures/                    # figures of this README (PDF and PNG)
├── environment.yaml            # Conda environment definition
├── evaluate.py                 # tables of the test results
├── reconstruct.py              # reconstructions and comparison
├── train.py                    # training entry point
└── utils.py                    # dataset, errors, loading of models
```
