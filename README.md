## Architecture-Dependent INR Transfer

This folder is a curated cleanup of the former `Neural Hilbert` workspace.
It keeps the files needed for the current paper, the current revision
pipeline, the generated figures, the saved experiment summaries, and the
latest saved model checkpoints.

### Main entry points

- Paper source: `main_final.tex`
- Formatting reference: `template.tex`
- Clean runner alias: `main.py`
- Main experiment runner: `run_revision_experiments.py`
- Figure regeneration: `generate_figures.py`

### Included code

The top level keeps the runnable scripts used by the current revision
pipeline:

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

### Included artifacts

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

### Optional PDE suite

`experiment_pde_transfer.py` adds heat, viscous Burgers, and nonlinear focusing
NLS transfer experiments for the same SIREN/ReLU/Fourier architecture families.
Run with the conda GPU environment:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile smoke --pdes heat burgers nls
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls
```

Reviewer-response controls for the PDE suite:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls --matched-optimizer-control --fourier-feature-ablation --save-curves --output-suffix reviewer_controls
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls --fourier-sigma-sweep --fourier-sigmas 0.5 1 2 5 10 --matched-optimizer-control --fourier-feature-ablation --output-suffix reviewer_sigma
```

These add matched-learning-rate scratch baselines, Fourier projection-matrix
reuse ablations, target-phase loss curves, and Fourier sigma sweeps for the
heat/Burgers/NLS benchmarks.

The Navier-Stokes script also has an optional shuffled-weight source control
for a stronger null than the alternate-Re source:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_ns.py --experiment pilot --t-pre 5000 --t-ft 1000 --shuffled-control
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_ns.py --experiment full --shuffled-control
```

To include it in a revision manifest without rerunning the legacy experiments:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' run_revision_experiments.py --quick --with-pde-suite --pde-profile smoke --skip-1d --skip-2d --skip-sigma --skip-diagnostics --skip-scaling
```

To include the reviewer-response PDE controls in a manifest:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' run_revision_experiments.py --quick --with-pde-suite --with-pde-fourier-sigma-sweep --pde-profile smoke --pde-matched-optimizer-control --pde-fourier-feature-ablation --pde-save-curves --skip-1d --skip-2d --skip-sigma --skip-diagnostics --skip-scaling
```

### Latest saved weights

The only persisted model weights in the current project are the steady
Navier-Stokes checkpoints in:

- `experiments/ns/checkpoints/`

This directory contains the latest saved `.pt` files copied from the source
workspace, along with the matching cavity cache files in:

- `experiments/ns/cfd_cache/`

### Notes

- This cleanup does not rename the live original workspace in place. It
  creates a new canonical bundle folder instead.
- Relative paths were preserved on purpose, so run scripts from inside this
  folder if you want them to behave exactly like the source workspace.
