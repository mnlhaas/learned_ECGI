# LEARNED SPATIAL PRIORS ON UNSTRUCTURED MESHES

The repository contains the implementation of **Learning Spatial Priors on Unstructured Meshes for Electrocardiographic Imaging and Beyond** (Haas et al., 2026). The learned variational regularizer combines geodesic steerable filters on curved surfaces with weakly convex potential functions. It is discretized with finite elements, so the same regularizer applies to every mesh, and its parameters are learned by bilevel optimization with implicit differentiation.

The main application is **Electrocardiographic Imaging (ECGI)**, the reconstruction of the epicardial potential from body-surface measurements on 100 different heart-torso geometries. The backward heat equation and limited-view photoacoustic tomography (PAT) on planar domains show that the construction is not specific to ECGI.

The project includes the complete pipeline for:
1.  Generating the ECGI data (eikonal activation, pseudo-bidomain potentials, coarse epicardium and Laplace forward matrix) and the data of the planar problems.
2.  Training the learned regularizer by bilevel optimization.
3.  Comparing it with total variation (TV) and first-order Tikhonov regularization, including the activation maps.

## Requirements

*   Python 3.11
*   CUDA-capable GPU (recommended for training and reconstruction; the deterministic sparse products use cuSPARSE)

Install the required packages from the environment file `environment.yaml`:

```bash
conda env create -f environment.yaml
conda activate learned_ECGI
```

## Usage

All commands are run from the root of the repository.

### 1. Data Generation

**ECGI.** `data/meshes/` contains the 100 heart-torso geometries (`mesh_000.npz.xz` to `mesh_099.npz.xz`, xz-compressed npz files): the tetrahedral heart-torso mesh with the myocardium first, the fiber directions, the epicardial faces of the heart mesh and the nodes of the four pacing sites (LV, RV, APEX, RVOT). The epicardium (the outer surface of the heart up to the valve plane) and the pacing sites were selected once from the surface normals and the universal ventricular coordinates of the original meshes. The data are generated per geometry and then normalized, split by geometry (80/10/10) and corrupted by noise at 20 dB SNR:

```bash
python data_generation/gen_data_ecgi.py                         # all geometries and the dataset
python data_generation/gen_data_ecgi.py --geometries 0 1 2      # only these geometries (e.g. in parallel)
python data_generation/gen_data_ecgi.py --dataset               # only the dataset, after all geometries
```

For every geometry and pacing site, `gen_geometry` computes the eikonal activation times and the pseudo-bidomain potentials on the fine mesh (`sim_<site>.npz`, about 2 minutes each). It then remeshes the epicardium with mesh width 2 mm, closes it by a cap, tetrahedralizes the torso and computes the forward matrix to 192 electrodes (`coarse.npz`). The settings are in `data_generation/config_data_ecgi.json`. The dataset is written to `data/ecgi/dataset/`.

**Backward heat equation and PAT.**

```bash
python data_generation/gen_data_heat.py --T 2                   # and --T 8
python data_generation/gen_data_pat.py --view half              # and --view quarter
```

### 2. Training

```bash
python train.py --device cuda:0 --config training/config_train_ecgi.json
```

The configs for the planar problems are `training/config_train_{heat_T2,heat_T8,pat_half,pat_quarter}.json`. The checkpoint with the lowest validation error is saved to `runs/<exp_name>/checkpoints/best.pth`, and training progress can be monitored with `tensorboard --logdir runs/`.

**Key configuration options:**
*   `model_params`:      Filter blocks (support radius `R`, angular order `m`), number of radial bumps and filters per block, the factor `rho` of the potential functions.
*   `calibration`:       Training sequences for the initialization and the energy ratios of the scale search.
*   `training_options`:  Number of updates, sequences per update, learning rates and validation.
*   `solver_params`:     L-BFGS and the stages of the graduated nonconvexity.
*   `adjoint_params`:    Conjugate gradients of the implicit differentiation.

The models of the paper are in `trained_models/`.

### 3. Reconstruction & Evaluation

```bash
python reconstruct.py --device cuda:0 --config problems/config_recon_ecgi.json
python evaluate.py --config problems/config_recon_ecgi.json
```

`reconstruct.py` selects the regularization parameters of TV and first-order Tikhonov regularization on the validation set, reconstructs the test set with all methods and writes the reconstructions and errors to `results/<problem>/`. The learned regularizer uses the checkpoint given in the config and λ = 1. `evaluate.py` prints the tables of the paper: the relative L² and H¹ errors of the potentials and the accuracy of the activation maps for every pacing site, with 95% confidence intervals, and for the planar problems the mean error over the test fields. For the planar problems, use the configs `problems/config_recon_{heat_T2,heat_T8,pat_half,pat_quarter}.json`.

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
├── environment.yaml            # Conda environment definition
├── evaluate.py                 # tables of the test results
├── reconstruct.py              # reconstructions and comparison
├── train.py                    # training entry point
└── utils.py                    # dataset, errors, loading of models
```
