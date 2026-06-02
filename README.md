# Architecture-Dependent INR Transfer

This repository is the code-and-artifacts bundle for the current
architecture-dependent transfer study in implicit neural representations
(INRs). It keeps the runnable experiment scripts, cached experiment outputs,
generated figures, and the latest saved Navier-Stokes checkpoints needed to
reproduce the current experiment pipeline.

Paper drafts, LaTeX build outputs, audit renders, and local notes are
intentionally kept out of Git.

## What Is Tracked

- experiment runners used by the current study pipeline
- saved JSON summaries and cached outputs for the reported experiments
- regenerated paper figures under `figures/`
- Navier-Stokes checkpoints and CFD cache files

## Main Entry Points

- `main.py`: lightweight runner alias
- `run_revision_experiments.py`: main batch runner for combined experiment manifests
- `generate_figures.py`: regenerate paper figures from saved outputs

## Core Scripts

- `run_revision_experiments.py`
- `experiment_multiseed.py`
- `experiment_architecture_comparison.py`
- `experiment_2d_elliptic.py`
- `experiment_2d_sigma_ablation.py`
- `experiment_2d_fairness_sweeps.py`
- `experiment_cross_architecture_diagnostics.py`
- `experiment_scaling_law_architectures.py`
- `experiment_ns.py`
- `experiment_pde_transfer.py`
- `experiment_rescue.py`
- `experiment_1d.py`
- `seed_utils.py`
- `generate_figures.py`

## Included Artifacts

- `figures/`
- `experiments/multiseed/`
- `experiments/fairness_sweeps_2d/`
- `experiments/sigma_ablation_2d/`
- `experiments/scaling_law_architectures/`
- `experiments/cross_arch_diagnostics_20260313_195524/`
- `experiments/2d_elliptic/`
- `experiments/revision_runs/20260314_124750/`
- `experiments/ns/`
- `experiments/pde_transfer/`

## Optional PDE Suite

`experiment_pde_transfer.py` adds heat, viscous Burgers, and focusing cubic
NLS transfer experiments for the same SIREN, ReLU, and Fourier-feature
families.

Use your Python environment with the project dependencies installed:

```powershell
<python> experiment_pde_transfer.py --profile smoke --pdes heat burgers nls
<python> experiment_pde_transfer.py --profile quick --pdes heat burgers nls
```

Additional control runs for the PDE suite:

```powershell
<python> experiment_pde_transfer.py --profile quick --pdes heat burgers nls --matched-optimizer-control --fourier-feature-ablation --save-curves --output-suffix extended_controls
<python> experiment_pde_transfer.py --profile quick --pdes heat burgers nls --fourier-sigma-sweep --fourier-sigmas 0.5 1 2 5 10 --matched-optimizer-control --fourier-feature-ablation --output-suffix sigma_controls
```

These options add matched-learning-rate scratch baselines, Fourier
projection-matrix reuse ablations, saved target-phase loss curves, and
Fourier sigma sweeps for the PDE benchmarks.

## Navier-Stokes Controls

The Navier-Stokes script supports an optional shuffled-weight source control
as a stronger null than the alternate-Re source:

```powershell
<python> experiment_ns.py --experiment pilot --t-pre 5000 --t-ft 1000 --shuffled-control
<python> experiment_ns.py --experiment full --shuffled-control
```

To include the PDE suite in a combined manifest without rerunning the legacy
analytic experiments:

```powershell
<python> run_revision_experiments.py --quick --with-pde-suite --pde-profile smoke --skip-1d --skip-2d --skip-sigma --skip-diagnostics --skip-scaling
```

To include the extended PDE controls in a combined manifest:

```powershell
<python> run_revision_experiments.py --quick --with-pde-suite --with-pde-fourier-sigma-sweep --pde-profile smoke --pde-matched-optimizer-control --pde-fourier-feature-ablation --pde-save-curves --skip-1d --skip-2d --skip-sigma --skip-diagnostics --skip-scaling
```

## Saved Weights

The only persisted model weights in the current project are the steady
Navier-Stokes checkpoints in:

- `experiments/ns/checkpoints/`

The matching cavity cache files live in:

- `experiments/ns/cfd_cache/`

## Usage Notes

- Run scripts from the repository root to preserve the expected relative
  paths.
- The tracked repository is meant to be the canonical code bundle, not the
  full manuscript workspace.
- If you keep local paper sources under `papers/`, they are intentionally
  ignored by Git in this repo.
