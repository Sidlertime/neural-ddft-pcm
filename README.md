# Neural DDFT for Underdamped Dynamics: PCM Functional + Learned Superadiabatic Force

![Breakthrough simulation](breakthrough_simulation.gif)

This repository extends the code of
[Ram et al. (2025)](https://doi.org/10.1103/22fd-ykkb), *Learned Free-Energy Functionals from
Pair-Correlation Matching for Dynamical Density Functional Theory*, from **overdamped** to
**underdamped** (inertial) dynamical density functional theory (DDFT).

The underdamped DDFT of Archer (2009) evolves the one-body density ρ(z,t) and velocity
v(z,t) of a fluid in an external potential. The internal force has two parts:
- the **adiabatic** force f_eq = −∂_z δF_exc/δρ, from the pair-correlation-matching (PCM)
  neural free-energy functional of Dijkman et al. (2025), kept frozen;
- a **superadiabatic** correction f_sup, learned by a small convolutional network.

The network is trained end-to-end through a differentiable PDE solver
([PhiFlow](https://github.com/tum-pbs/PhiFlow)) on density and velocity profiles from Langevin
molecular dynamics (MD), without any force labels. On potential 3a it reduces the trajectory
error of the PCM-only model by 43 % in density and 50 % in velocity (3 seeds). A single model
trained on four potentials also improves an unseen one (−24 % / −39 %). Alternatively, the
correction can be trained in minutes by regression on force labels, computed from MD force
sampling or inverted from the density and velocity alone.

This was done as an interdisciplinary project (IDP) at the Technical University of Munich.
The repository contains:
- the solver, models and training/evaluation pipeline, including force-label training;
- all trained models;
- scripts that reproduce every table and figure.

**Versions.**

| Tag | Content |
|---|---|
| [`v1.0-report`](../../tree/v1.0-report) | Code, models and data protocol of the submitted IDP report (2026-11-16) |
| `v2.0` | Corrected data and solver (see [Corrections in v2.0](#corrections-in-v20)), force labels, final results. Use this version for new work. |

The report numbers are reproducible with both versions (`experiments/report.yaml`; all
corrections are options that are off by default), but only with the MD data of the report
protocol.

**Related repositories** (clone all three next to each other, see [Installation](#installation)):

| Repository | Purpose |
|---|---|
| [mdext-ddft](https://github.com/Sidlertime/mdext-ddft) | Generates the Langevin MD reference data (density + velocity profiles), the external potentials and the viscosity measurement |
| [goddard-ddft](https://github.com/Sidlertime/goddard-ddft) | Pseudo-spectral underdamped DDFT solver, used for numerical validation |
| neural-ddft-pcm (this) | PhiFlow solver, hybrid model, training, evaluation, report reproduction |

## Contents

```
neural-ddft-pcm/
├── ddft/                       working directory of all commands below
│   ├── src/neural_ddft/        Python package
│   │   ├── physics/            PhiFlow underdamped DDFT solver, force computation (f_eq, f_sup)
│   │   ├── models/             PCM functional, SuperadiabaticNet, alternative outputs
│   │   ├── data/               MD trajectory datasets for training
│   │   └── utils/              config, paths, metrics, plotting, experiment manifest
│   ├── scripts/
│   │   ├── training/           train_phiflow.py (end-to-end training, optional mixed loss)
│   │   ├── labels/             force labels: training on labels, PFT net, Zimmermann-type net, analysis
│   │   ├── evaluation/         phiflow_eval.py (simulate a model), compare_runs.py (plots)
│   │   ├── reproduce/          train / evaluate / tables / figures from a manifest
│   │   ├── figures/            talk figures, diagrams and videos (final results)
│   │   ├── analysis/           old vs corrected MD, learned vs measured superadiabatic force
│   │   └── tools/              diagnostics (continuity check, profile comparison, ...)
│   ├── configs/report/         training configs of all report models
│   ├── configs/final/          configs of the final (v2.0) models
│   ├── experiments/            manifests: report.yaml (v1.0), final.yaml + final_hard.yaml (v2.0)
│   ├── models/                 PCM functionals (c1/c2, Ram et al.), report/ and final/ (trained models)
│   ├── tests/                  pytest suite
│   └── legacy/                 original overdamped solvers of Ram et al. (py-pde)
├── bd/                         Brownian dynamics data generation of Ram et al.
├── scripts/                    figure scripts of the original PR-E article
└── data/                       MD data (not in git, see "Data")
```

## Installation

**Platforms:** Linux, macOS and Windows. The environment solves on all three; it was installed
and tested on Linux. MD data generation (mdext-ddft) needs LAMMPS, which is available for Linux
and macOS only (on Windows use WSL2).

```bash
mkdir workspace && cd workspace
git clone https://github.com/Sidlertime/neural-ddft-pcm.git
git clone https://github.com/Sidlertime/goddard-ddft.git goddard   # optional: numerical validation
git clone https://github.com/Sidlertime/mdext-ddft.git             # optional: generate MD data

cd neural-ddft-pcm
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate neural-ddft               # installs the neural_ddft package in editable mode
```

- **GPU:** the environment installs the CPU build of PyTorch. Evaluation runs fine on a CPU.
  Training is much faster on a GPU. Install a CUDA build of PyTorch into the environment, e.g.
  `pip install torch --index-url https://download.pytorch.org/whl/cu126` (see
  [pytorch.org](https://pytorch.org/get-started/locally/)).
- **Pinned versions:** PhiFlow 3.4.0 with PhiML 1.15.1. PhiML 1.16 breaks the semi-Lagrangian
  advection step of the solver.
- **Locations** are set in `ddft/src/neural_ddft/utils/paths.py`. Each can be overridden with an
  environment variable: `DATA_ROOT` (MD data, default `data/lj_data`), `RESULTS_ROOT` (default
  `ddft/results`), `GODDARD_ROOT` (default `../goddard`), `MDEXT_ROOT` (default
  `../mdext-ddft`).

### Tests

```bash
cd ddft
pytest tests          # about 1 min on a CPU
```

The tests cover the grid operators, the PDE step and rollout, the force computation, the
datasets and the alternative output models. They include a regression test that the training
unroll (100 solver substeps per MD frame) reproduces the evaluation solver step by step. Tests
that need MD data are skipped if it is missing.

## Data

| What | Where it comes from | Where it goes |
|---|---|---|
| Langevin MD reference data (density, current, force sampling; 400 frames of 0.01τ) | generated with [mdext-ddft](https://github.com/Sidlertime/mdext-ddft): `examples/lj/run_collection.sh` | `data/lj_data/ref_<dataset>[_gamma<γ>]_langevin_01/avg_<trials>/` |
| PCM free-energy functionals `c1`, `c2` | Ram et al. (2025), included | `ddft/models/c*_dz*.ckpt` |
| Trained correction models | included | `ddft/models/report/` (v1.0), `ddft/models/final/` (v2.0) |
| Pretrained network of Zimmermann et al. (2024), only to retrain `Z1/joint4_full` | `NeuralForceFunctional.keras` from the data published with the paper, converted with `scripts/tools/zimmermann_translate.py` | `ddft/models/zimmermann_pytorch.pt` |
| Brownian dynamics data of Ram et al. (overdamped, legacy only) | [Zenodo](https://doi.org/10.5281/zenodo.17116150) (CC BY 4.0) | `data/<name>-closed-dz100/` (unzipped) |

The MD data is not part of the repository. Create it with mdext-ddft (see its README); the
datasets of the final results use the corrected protocol of mdext-ddft v2.0 (true T = 2, force
sampling). About 2.4 h per 500 trials on one core; `CHUNKS` runs them in parallel:

```bash
cd ../mdext-ddft/examples/lj
python potentials.py && python potentials.py --reference      # mg1, mg2, s1, s2, s3, gausin1; 3a-3d
TRIALS=2000 CHUNKS=8 TAG=full ./run_collection.sh 3a s1 mg2 s2 gausin1
TRIALS=500  CHUNKS=4 TAG=trueT ./run_collection.sh mg2 s2 gausin1 mg1 s3 3b 3c 3d
```

Then link each `results/<date>_<TAG>_<potential>/avg_<trials>` folder to
`neural-ddft-pcm/data/lj_data/ref_<potential>_<TAG>_langevin_01/avg_<trials>`:

| Dataset name | Trials | Used for |
|---|---|---|
| `3a_full`, `s1_full`, `mg2_full`, `s2_full`, `gausin1_full` | 2000 | training and main evaluations |
| `<potential>_trueT` | 500 | further and unseen potentials, hard potentials 3b and 3d |

The report data (`ref_<potential>_langevin_01`, too cold, see below) is created with
mdext-ddft `v1.0-report`, as described in the README of that version.

## Corrections in v2.0

After the report, force sampling in MD (the per-bin internal force) showed that the momentum
balance of the data did not close. Four errors were found and fixed:

| Error | Effect | Fix |
|---|---|---|
| The MD field `vz` is the current J = n⟨v⟩, not the velocity | all "velocity" targets and metrics were J | `md_velocity: velocity` (v = J/n) |
| MD equilibration too cold (minimised start, weak thermostat) | data at T = 0.94 → 1.5 instead of 2 | mdext-ddft: strong thermostat during equilibration |
| Noise lost at LAMMPS run boundaries | T = 1.90 instead of 2 | mdext-ddft: corrected thermostat target |
| PCM outputs βF_exc; the solver used it as F_exc | adiabatic excess force too small by k_BT = 2 | `pcm_kT_scaling: true` |

The viscosity was re-measured at the correct temperature: η = 0.912 ± 0.076 (Green–Kubo,
mdext-ddft README). The evaluation now also uses the final checkpoint of a run, never an
intermediate one. With the corrections, the PCM-only model reproduces the late-time (static)
MD profiles, and what remains for the learned force is dynamic.

## Reproducing the final results (v2.0)

The manifests [`experiments/final.yaml`](ddft/experiments/final.yaml) and
[`final_hard.yaml`](ddft/experiments/final_hard.yaml) (3b and 3d at dt = 5·10⁻⁵) list every
model with its trainer and every table row. Model names: `T1` end-to-end, `T2` force labels,
`T3` mixed loss, `PFT` power-functional net, `Z1` Zimmermann-type full-force net, `inputs/`
input-channel ablation. All commands run in `ddft/`.

```bash
M=experiments/final.yaml
python scripts/reproduce/evaluate.py --manifest $M --jobs 8            # from models/final (no training)
python scripts/reproduce/tables.py   --manifest $M                     # all tables (--tables e2e_self ...)
python scripts/reproduce/evaluate.py --manifest experiments/final_hard.yaml --jobs 4
python scripts/figures/talk_figures.py --out results/figures           # bar charts, RMSE(t), force maps
python scripts/figures/diagrams.py --out results/figures               # training and solver diagrams
scripts/figures/make_videos.sh results/videos                          # profile videos (needs ffmpeg)
```

Full pipeline from the MD data:

```bash
python scripts/reproduce/train.py --manifest $M --only 'T2/*' 'PFT/*' --jobs 4   # label models, minutes each (CPU)
python scripts/reproduce/train.py --manifest $M --jobs 3                         # end-to-end and mixed, ~1 h each (GPU)
python scripts/reproduce/evaluate.py --manifest $M --models trained --jobs 8
```

- `train.py` picks the trainer per model (`trainer: labels` or `zimmermann`, default end-to-end)
  and first exports the label files that the mixed-loss models need.
- The density weight w_ρ of each end-to-end config is the ratio loss_v / loss_ρ after one epoch
  of a probe run with w_ρ = 1 (12–17 for these potentials; 27.7 for the 500-trial gausin1).
- **Reproducibility of retraining:** end-to-end training is not bit-wise deterministic on a GPU.
  23 of the label models (the sampled-label models and the first inverted-label models) were
  trained with an earlier revision of `train_label_supervised.py` (no gradient clipping, last
  instead of best held-out state). Retraining one of them with the current script
  (`T2/3a_full_labels_min`) gives slightly different weights but the same result (Δρ / Δv
  −51.2 % / −45.2 % vs −51.2 % / −45.1 %). The shipped checkpoints reproduce every number exactly.
- **Further analysis:** `scripts/labels/superadiabatic_from_md.py` (measured superadiabatic
  force, inverted labels, nets on MD frames), `pft_domain_analysis.py` (integrability of a
  learned force), `zimmermann_static_check.py`, `scripts/analysis/`.

**Revised report (v2): sources of its tables and figures** (`M=experiments/final.yaml`, `F=models/final`):

| Report | How to reproduce |
|---|---|
| Table 2 (end-to-end: self, joint 4, zero-shot) | `tables.py --manifest $M --tables e2e_self e2e_joint e2e_zero_shot` |
| Table 4 (input channels) | `tables.py --manifest $M --tables channels` |
| Table 5 (labels vs end-to-end), mixed loss, smoothing | `tables.py --manifest $M --tables supervision mixed smoothing` |
| Table 6 (label generalisation), leave-one-out | `tables.py --manifest $M --tables labels_generalisation_full more_potentials labels_generalisation` |
| Table 7 (output forms) | `tables.py --manifest $M --tables output_forms` |
| Steep potentials 3b, 3d | `tables.py --manifest experiments/final_hard.yaml` |
| Figures (kT effect, RMSE over time, profiles, force maps, current split, 3b/3d time step) | `python scripts/reproduce/figures.py --manifest $M --out_dir results/final/figures` |
| Table 3 (learned vs measured force), static sum rule, PCM slope with/without kT, local temperature | `python scripts/labels/superadiabatic_from_md.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 --out results/final/analysis/superadiabatic_3a_full_nets --nets $F/T1/3a_full_min.ckpt $F/T1/3a_full_min_seed43.ckpt $F/T1/3a_full_min_seed44.ckpt $F/T1/joint4_full_min.ckpt $F/T1/joint4_full_min_seed43.ckpt $F/T2/3a_full_labels_inverted_min.ckpt` (s1: `ref_s1_full…`, nets `T1/s1_full_min[_seed43]`, `T1/joint4_full_min[_seed43]`, `T2/s1_full_labels_inverted_min`); plot: `python scripts/analysis/fsup_vs_measured.py --analysis_dir results/final/analysis` |
| Integrability (Jacobian asymmetry) of the vector and PFT nets | `python scripts/labels/pft_domain_analysis.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 --sup $F/T2/3a_full_labels_inverted_min.ckpt --pft $F/PFT/3a_full_inverted.ckpt --out results/final/analysis/pft_domain_3a --frames 2:400:20` |
| Viscosity η = 0.912 ± 0.076 | mdext-ddft README, "Viscosity (Green-Kubo)" |

## Reproducing the submitted report (v1.0)

These steps need the MD data of the report protocol (mdext-ddft `v1.0-report`). All commands
run in `ddft/`. The manifest [`experiments/report.yaml`](ddft/experiments/report.yaml)
lists:
- every model, with its training config and seed;
- every table, with each row's model, target potential, friction and time step.

Every reported value is the relative change of the trajectory RMSE vs. the PCM-only model on
the same data, Δ = (RMSE_model − RMSE_PCM) / RMSE_PCM; negative is better.

### Quick: from the included models (CPU, no training)

```bash
python scripts/reproduce/evaluate.py --dry_run    # lists the 69 evaluations
python scripts/reproduce/evaluate.py --jobs 8     # runs them, resumable
python scripts/reproduce/tables.py                # all tables (Markdown; --latex for LaTeX)
python scripts/reproduce/figures.py               # all figures -> results/report/figures/
```

- **Runtime:** one evaluation simulates 4τ (40,000 solver steps) and takes about 20–30 min on
  one CPU core, so 69 evaluations take about 3–4 h with `--jobs 8`.
- **Subsets:** `--tables self inputs` runs only the evaluations of those tables. `figures.py`
  only needs the 3a evaluations (`--tables self`) and the PCM-only runs listed under
  `figures_extra`.
- **Outputs:** `results/report/eval/<model>/<target>/` and `results/report/eval/baseline/<target>/`.

### Full: from MD data to tables

```bash
python scripts/reproduce/train.py --jobs 3          # 24 models, about 45-60 min each on a GPU
python scripts/reproduce/evaluate.py --models trained --jobs 8
python scripts/reproduce/tables.py && python scripts/reproduce/figures.py
```

`train.py --only 'density_weighted/*'` trains a subset. Training is not bit-wise
deterministic on a GPU, so retrained models give slightly different numbers.

### Report sections and where they come from

| Report | How to reproduce |
|---|---|
| Tables 1–6, Sec. 6.3 and 6.6, alternative outputs | `tables.py` (manifest tables `self`, `loss_balance`, `zero_shot`, `friction`, `inputs`, `multi_potential`, `alternative_outputs`) |
| Figures 1–5 and appendix figures | `figures.py` |
| Hyperparameters, potential table | `configs/report/*.yaml`, mdext-ddft `examples/lj/potentials.py` |
| Numerical validation: PhiFlow vs. pseudo-spectral vs. py-pde | see below |
| Continuity check (integrator error with MD velocity) | `python scripts/tools/continuity_diagnostic.py --help` |
| Viscosity η = 0.81 ± 0.07 (report; corrected: 0.912 ± 0.076) | mdext-ddft README, "Viscosity (Green-Kubo)" |

**Numerical validation (3-solver comparison):** run the PCM-only model with the pseudo-spectral
solver (see the [goddard-ddft README](https://github.com/Sidlertime/goddard-ddft#reproducing-the-results))
and with py-pde, then compare with the PhiFlow baseline:

```bash
python legacy/scripts/evaluation/pypde_eval.py --run_id pypde_3a --type c2 --gamma 0.1 --eta 0.6944 \
    --dt 1e-4 --md_path ../data/lj_data/ref_3a_langevin_01/avg_2000
python scripts/evaluation/compare_runs.py --md 3a --out results/comparisons/3a_solvers \
    --runs results/report/eval/baseline/3a:PhiFlow \
           ../../goddard/results/<date>_psm_3a_01:pseudo-spectral \
           results/<date>_pypde_3a_01:py-pde
```

### Differences to the submitted report

- **Frame pairing.** The evaluations start from MD frame 0 and save at t = 0.01, 0.02, … τ.
  The report compared the i-th saved prediction with MD frame i, i.e. one frame (0.01τ) too
  early. The metrics now pair frames by time.
  - This shifts all relative changes by 0.1–1.5 percentage points; no conclusion changes.
  - `tables.py --report_pairing` reproduces the report values exactly.
- **Table 6 (4-potential model).** Its evaluations were stopped at t ≈ 3.66τ by the
  30-minute wall-clock limit of `phiflow_eval.py`, not by a divergence. The reproduction
  scripts use a 4 h limit and evaluate the full 4τ.
- **Alternative outputs.** The smoke tests trained for 10 epochs (the report states 20).

## Using the code for new experiments

- **More trials, other potentials or other frictions:** generate the data with mdext-ddft:
  - more trials: `TRIALS=5000 ./run_collection.sh 3a`;
  - a new potential: add a formula to `potentials.py`;
  - a new friction: `TDAMP=1/γ`.
  
  Link the result to `data/lj_data/ref_<name>[_gamma<γ>]_langevin_01/`, e.g. `_gamma02` for
  γ = 0.2. `paths.md_dir(name, gamma)` then finds it.
- **Train a model:** copy `configs/final/inputs_3a_min.yaml`, set `md_paths`, `run_id`,
  `gamma` and `loss_weight_rho`. Measure the density weight with a one-epoch probe at
  w_ρ = 1 and use w_ρ = loss_v / loss_ρ of that epoch (`training_log.csv`).

  ```bash
  python scripts/training/train_phiflow.py --config my_config.yaml --out_dir results/my_model --pcm_kT_scaling
  ```

  Force-label training is much faster and more stable on one potential:
  `python scripts/labels/train_label_supervised.py --md <md_dir> --labels inverted --model_kwargs '{"use_grad": false}' --out results/my_labels`.

- **Evaluate any model on any data:** use the training config for the input channels and
  physics:

  ```bash
  python scripts/evaluation/phiflow_eval.py --config my_config.yaml --model_mode hybrid \
      --sup_model_path results/my_model/checkpoints/hybrid_epoch_080.ckpt --pcm_kT_scaling \
      --md_path ../data/lj_data/ref_s2_trueT_langevin_01/avg_500 --eta 0.9121 --out_dir results/my_eval
  python scripts/evaluation/phiflow_eval.py --model_mode equilibrium --eta 0.9121 --pcm_kT_scaling \
      --md_path ../data/lj_data/ref_s2_trueT_langevin_01/avg_500 --out_dir results/pcm_s2
  python scripts/evaluation/compare_runs.py --md s2 --runs results/pcm_s2:"PCM only" results/my_eval:hybrid \
      --out results/comparisons/s2 --movie
  ```

  Δ values: `neural_ddft.utils.metrics.relative_change(model_dir, baseline_dir, md_dir, md_velocity="velocity")`.
- **Limits of the explicit solver:** the viscosity term limits the time step to
  dt ≲ dz² m ρ_min / (2η) ≈ 5.4·10⁻⁴ ρ_min (η = 0.912). dt = 10⁻⁴ is fine for 3a; with the
  kT-scaled PCM force, 3b needs dt = 5·10⁻⁵ (3b and 3d are evaluated at it, `experiments/final_hard.yaml`).

## Overdamped DDFT (original PR-E article)

The original overdamped solvers of Ram et al. are kept in `ddft/legacy/` (they use py-pde).
Download and unzip the BD data from [Zenodo](https://doi.org/10.5281/zenodo.17116150) into
`data/`, then from `ddft/`:

```bash
python legacy/scripts/evaluation/ddft_neural_closed.py --md_path ../data/g1-closed-dz100/avg_5000
python legacy/scripts/evaluation/ddft_neural_open.py --md_path ../data/irmof1-open-dz32/avg_500
```

- **Other functionals:** `--type c1` uses the c1 model, and `ddft_fmt.py` the FMT functional.
- **Grids:** the closed script uses dz = 1/100 and dt = 10⁻⁴, the open script dz = 1/32 and
  dt = 10⁻³.
- **BD data generation:** `bd/` (`lj_closed.py`, `lj_open.py`, needs LAMMPS).
- **Figures of the article:** `scripts/plot_fig*.py`.

## Numerical method

The PhiFlow solver (`ddft/src/neural_ddft/physics/phiflow_pde.py`) integrates the planar
underdamped DDFT on a periodic box of 10σ with 320 grid points (dz = σ/32) and dt = 10⁻⁴τ:

1. **Staggered grid:** ρ at cell centres, v at cell faces.
2. **Semi-implicit Euler:** the continuity equation is updated first. Pressure, viscosity and
   internal force in the momentum update then use the new density.
3. **Semi-Lagrangian advection** of v.
4. **Artificial diffusion** in the continuity equation, flux −½ dz |v| ∂_z ρ, against numerical
   oscillations at steep density gradients. A density floor of 10⁻⁶ is also applied.
5. **PCM force** f_eq = −k_BT ∂_z δ(βF_exc)/δρ with `pcm_kT_scaling` (v2.0); without it the
   network output βF_exc is used as F_exc, as in the report.

Training unrolls this solver for 100 substeps per MD frame (frames are 0.01τ apart) over
windows of 1–10 frames and backpropagates through all steps.

## Citation and attribution

- Original method and code: K. Ram, J. Dijkman, R. van Roij, J.-W. van de Meent, B. Ensing,
  M. Welling, D. Cremers, *Learned Free-Energy Functionals from Pair-Correlation Matching for
  Dynamical Density Functional Theory*, Phys. Rev. E (2025),
  [doi:10.1103/22fd-ykkb](https://doi.org/10.1103/22fd-ykkb),
  [arXiv:2505.09543](https://arxiv.org/abs/2505.09543).
- PCM functional: J. Dijkman et al., *Learning Neural Free-Energy Functionals with
  Pair-Correlation Matching*, Phys. Rev. Lett. 134, 056103 (2025).
- Underdamped DDFT: A. J. Archer, J. Chem. Phys. 130, 014509 (2009).
- Underdamped extension: J.-P. Sindermann, IDP report, Technical University of Munich (2026).

See [NOTICE.md](NOTICE.md) for licensing and attribution. Parts of the code and documentation
were written with the help of AI assistants (Anthropic Claude, Google Gemini).

## Acknowledgements

[mdext](https://github.com/shankar1729/mdext) ·
[PhiFlow](https://github.com/tum-pbs/PhiFlow) ·
[py-pde](https://github.com/zwicker-group/py-pde) ·
[neural-free-energy-1d](https://github.com/jacobusdijkman/neural-free-energy-1d) ·
[PyDFTlj](https://github.com/elvissoares/PyDFTlj)
