# Quick Start Guide

> **Manuscript**: The current paper is **main_final.tex**. Ignore `main_revised.tex` (deprecated).

## Running the Experiments

### 1. Multi-seed pipeline (recommended for publication-quality results)
```bash
# Architecture comparison: 10 seeds, bootstrap CIs, Wilcoxon test
python experiment_multiseed.py --experiment arch

# 2D transfer: 10 seeds
python experiment_multiseed.py --experiment 2d

# Both
python experiment_multiseed.py --experiment all
```

### 2. Individual experiments (single-seed, for exploration)
```bash
python experiment_architecture_comparison.py   # 1D architecture comparison
python experiment_2d_elliptic.py               # 2D transfer + random control
python experiment_scaling_law.py               # Scaling law (H0: slope=1 test)
python experiment_critical_control.py          # CKA with independent seeds
```

### 3. Optional PDE suite
Use the conda GPU Python directly on this machine:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile smoke --pdes heat burgers nls
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls
```

Reviewer-response PDE controls:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile smoke --pdes heat burgers nls --matched-optimizer-control --fourier-feature-ablation --save-curves --output-suffix reviewer_controls_smoke
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls --matched-optimizer-control --fourier-feature-ablation --save-curves --output-suffix reviewer_controls
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_pde_transfer.py --profile quick --pdes heat burgers nls --fourier-sigma-sweep --fourier-sigmas 0.5 1 2 5 10 --matched-optimizer-control --fourier-feature-ablation --output-suffix reviewer_sigma
```

Optional NS shuffled-weight null:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_ns.py --experiment pilot --t-pre 5000 --t-ft 1000 --shuffled-control
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' experiment_ns.py --experiment full --shuffled-control
```

This suite covers:

- heat equation with closed-form Fourier reference solution,
- viscous Burgers with pseudo-spectral RK4 reference solver,
- nonlinear focusing cubic NLS with split-step Fourier reference solver.

To attach the PDE-suite outputs to a revision manifest:

```powershell
& 'C:\Users\58dya\anaconda3\envs\gpu\python.exe' run_revision_experiments.py --quick --with-pde-suite --pde-profile smoke --skip-1d --skip-2d --skip-sigma --skip-diagnostics --skip-scaling
```

### 4. Generate figures
```bash
python generate_figures.py
```

## Understanding the Output

### Statistical Output Format

The new multi-run system provides:

```
Transfer Advantage:
  Geometric: 17.4x
  95% CI: [12.3, 23.5]
  Std: 3.2
  
  Random: 7.1x
  95% CI: [5.8, 8.9]
  Std: 0.9
```

**Key improvement**: Bootstrap confidence intervals are more robust than standard errors for ratio statistics like transfer advantage.

### Verdict Categories

The fixed verdict analysis uses:

- **[PASS]**: Strong geometric specificity (>2× effect + statistical significance)
- **[PARTIAL]**: Moderate effect (1.5-2× or significant but not both)
- **[INFO]**: No significant difference detected

## Key Fixes Summary

| Issue | Before | After |
|-------|--------|-------|
| **WP Distance** | `\|log(t1/t2)\|` (wrong) | `(√3/2π)\|log(log(t1)/log(t2))\|` (correct) |
| **Sharpness** | Average sensitivity | Hessian spectral norm λ_max |
| **Random Seeds** | Same seed for source/target | Different seeds (independent) |
| **Statistics** | Mean ± SE | Bootstrap 95% CI |
| **Verdict** | Arbitrary thresholds | Effect size + significance |

## Troubleshooting

### CUDA Out of Memory
The Hessian spectral norm computation can use significant memory. If you get OOM:
- Reduce `n_iter` in `compute_hessian_spectral_norm()` (default: 30)
- Reduce batch size in training configs

### Slow Execution
- Use `--experiments rescue` only for the main result
- Reduce `--n_runs` to 3 for faster iteration
- Run on GPU (set `device: cuda` in config)

### Reproducing Results
All experiments use deterministic seeds:
- Run 1: seed = 42
- Run 2: seed = 42 + 7919 = 7961
- Run 3: seed = 42 + 2×7919 = 15880
- etc.

## Expected Results

Based on the corrected code, you should see:

1. **Architecture comparison** (1D): Fourier Features best absolute transfer; SIREN transfers strongly on both geometric and random; ReLU/Fourier show sharp geometric/random separation. Exact numbers depend on seed.
2. **2D transfer**: Substantial (>10×) in all three directions once the fine-tuning path is correct.
3. **Scaling law**: Fitted slope ≈ 0.02, far from predicted 1.0 (H₀: slope=1 rejected at p < 10⁻⁶).
4. **Static diagnostics** (SIREN only): PR and Hessian sharpness do not cleanly separate geometric from random targets.
