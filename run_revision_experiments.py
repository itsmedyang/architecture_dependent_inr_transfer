"""
run_revision_experiments.py
===========================
Master runner for the revision experiments added after review.

This script exists to answer a practical need: rerun the new revision-facing
experiments without having to remember a long sequence of commands.

By default it runs:
1. 1D architecture multiseed
2. 2D architecture multiseed
3. 2D Fourier sigma ablation with random controls
4. Cross-architecture diagnostics
5. Cross-architecture scaling-law audit

The first two regenerate the saved multiseed JSONs with the new curve-aware
metrics. The latter three produce the genuinely new reviewer-facing experiments.
Optional flags add the family-fairness sweeps requested in review:
SIREN omega/init-scale sweeps and ReLU width/depth/fine-tune-LR sweeps.
PDE-specific flags add matched optimizer controls, Fourier feature-map reuse
ablations, saved target-phase curves, and Fourier sigma sweeps.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "experiments" / "revision_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
FAIRNESS_SWEEP_PATHS = {
    "siren_omega": ROOT / "experiments" / "fairness_sweeps_2d" / "siren_omega_sweep.json",
    "siren_init_scale": ROOT / "experiments" / "fairness_sweeps_2d" / "siren_init_scale_sweep.json",
    "relu_width": ROOT / "experiments" / "fairness_sweeps_2d" / "relu_width_sweep.json",
    "relu_depth": ROOT / "experiments" / "fairness_sweeps_2d" / "relu_depth_sweep.json",
    "relu_ftlr": ROOT / "experiments" / "fairness_sweeps_2d" / "relu_ftlr_sweep.json",
}


def rel(path: str | Path) -> str:
    return Path(path).as_posix()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def latest_optional_file(pattern: str, exclude_contains: tuple[str, ...] = ()) -> Path | None:
    matches = sorted(
        path for path in ROOT.glob(pattern) if not any(token in path.name for token in exclude_contains)
    )
    return matches[-1] if matches else None


def summarize_variant_sweep(sweep: dict) -> dict:
    return {
        arch_name: {
            "macro_geometric_mean": vals.get("macro_geometric", {}).get("mean"),
            "macro_random_mean": vals.get("macro_random", {}).get("mean"),
            "macro_ratio_mean": vals.get("macro_ratio", {}).get("mean"),
            "macro_curve_geometric_mean": vals.get("macro_curve_geometric", {}).get("mean"),
            "macro_curve_random_mean": vals.get("macro_curve_random", {}).get("mean"),
        }
        for arch_name, vals in sweep.get("summary", {}).items()
    }


def build_manifest(
    timestamp: str,
    arch_1d: dict | None,
    arch_2d: dict | None,
    sigma_ablation: dict | None,
    pde_transfer: dict | None,
    pde_sigma_sweep: dict | None,
    fairness_sweeps: dict | None,
    cross_arch: dict | None,
    scaling_arch: dict | None,
) -> dict:
    files = {}
    headline_metrics = {}

    if arch_1d is not None:
        files["architecture_multiseed"] = "experiments/multiseed/architecture_multiseed.json"
        headline_metrics["architecture_1d"] = {
            arch_name: {
                "geometric_mean": vals["geometric"]["mean"],
                "random_mean": vals["random"]["mean"],
                "geometric_curve_mean": vals.get("geometric_curve", {}).get("mean"),
                "random_curve_mean": vals.get("random_curve", {}).get("mean"),
                "wilcoxon_p": vals["wilcoxon_greater"]["p"],
            }
            for arch_name, vals in arch_1d.get("summary", {}).items()
        }

    if arch_2d is not None:
        files["architecture_2d_multiseed"] = "experiments/multiseed/2d_architecture_multiseed.json"
        headline_metrics["architecture_2d"] = {
            arch_name: {
                direction: {
                    "geometric_mean": vals["geometric"]["mean"],
                    "random_mean": vals["random"]["mean"],
                    "curve_geometric_mean": vals.get("curve_geometric", {}).get("mean"),
                    "curve_random_mean": vals.get("curve_random", {}).get("mean"),
                    "wilcoxon_p": vals["wilcoxon_greater"]["p"],
                }
                for direction, vals in direction_summary.items()
            }
            for arch_name, direction_summary in arch_2d.get("summary", {}).items()
        }

    if sigma_ablation is not None:
        files["sigma_ablation_2d"] = "experiments/sigma_ablation_2d/2d_sigma_ablation.json"
        headline_metrics["sigma_ablation_2d"] = sigma_ablation.get("summary", {})

    if pde_transfer is not None:
        profile_name = pde_transfer.get("profile", {}).get("name", "unknown")
        pde_files = pde_transfer.get("files", {})
        files["pde_transfer"] = pde_files.get(
            "results_json", f"experiments/pde_transfer/pde_transfer_{profile_name}.json"
        )
        files["pde_transfer_summary"] = pde_files.get(
            "summary_svg", f"experiments/pde_transfer/pde_transfer_{profile_name}.svg"
        )
        headline_metrics["pde_transfer"] = {
            pde_name: {
                arch_name: {
                    "macro_geometric_mean": vals.get("macro", {})
                    .get("geometric_advantage", {})
                    .get("mean"),
                    "macro_control_mean": vals.get("macro", {})
                    .get("control_advantage", {})
                    .get("mean"),
                    "macro_specificity_mean": vals.get("macro", {})
                    .get("specificity_ratio", {})
                    .get("mean"),
                    "wilcoxon_p": vals.get("macro", {})
                    .get("wilcoxon_geometric_gt_control", {})
                    .get("p"),
                }
                for arch_name, vals in pde_summary.items()
            }
            for pde_name, pde_summary in pde_transfer.get("summary", {}).items()
        }

    if pde_sigma_sweep is not None:
        pde_sigma_files = pde_sigma_sweep.get("files", {})
        files["pde_fourier_sigma_sweep"] = pde_sigma_files.get(
            "results_json", "experiments/pde_transfer/pde_fourier_sigma_unknown.json"
        )
        headline_metrics["pde_fourier_sigma_sweep"] = pde_sigma_sweep.get(
            "summary_by_sigma", {}
        )

    if fairness_sweeps:
        headline_metrics["fairness_sweeps_2d"] = {}
        for key, sweep in fairness_sweeps.items():
            if key in FAIRNESS_SWEEP_PATHS:
                files[f"{key}_sweep_2d"] = FAIRNESS_SWEEP_PATHS[key].relative_to(ROOT).as_posix()
            headline_metrics["fairness_sweeps_2d"][key] = summarize_variant_sweep(sweep)

    if cross_arch is not None:
        files["cross_arch_diagnostics_json"] = rel(cross_arch["files"]["results_json"])
        files["cross_arch_diagnostics_cka_plot"] = rel(cross_arch["files"]["cka_plot"])
        headline_metrics["cross_arch_diagnostics"] = {
            "participation_ratio": cross_arch.get("participation_ratio", {}),
            "sharpness": cross_arch.get("sharpness", {}),
            "cka": cross_arch.get("cka", {}),
        }

    if scaling_arch is not None:
        files["scaling_law_architectures_json"] = "experiments/scaling_law_architectures/scaling_law_architectures.json"
        files["scaling_law_architectures_plot"] = "experiments/scaling_law_architectures/scaling_law_architectures.png"
        headline_metrics["scaling_law_architectures"] = {
            arch_name: {
                "slope": vals["fit"]["slope"],
                "slope_err": vals["fit"]["slope_err"],
                "r_squared": vals["fit"]["r_squared"],
                "p_value_slope1": vals["fit"]["p_value_slope1"],
                "theory_rejected": vals["fit"]["theory_rejected"],
            }
            for arch_name, vals in scaling_arch.get("architectures", {}).items()
        }

    return {
        "timestamp": timestamp,
        "root": str(ROOT.as_posix()),
        "files": files,
        "headline_metrics": headline_metrics,
        "provenance": {
            "source": "run_revision_experiments",
            "description": "Master runner for reviewer-facing revision experiments",
        },
    }


def save_manifest(run_dir: Path, manifest: dict) -> Path:
    out = run_dir / "manifest.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out


def build_from_saved(timestamp: str) -> tuple[Path, dict]:
    run_dir = RUNS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    arch_1d_path = ROOT / "experiments" / "multiseed" / "architecture_multiseed.json"
    arch_2d_path = ROOT / "experiments" / "multiseed" / "2d_architecture_multiseed.json"
    sigma_path = ROOT / "experiments" / "sigma_ablation_2d" / "2d_sigma_ablation.json"
    pde_path = latest_optional_file(
        "experiments/pde_transfer/pde_transfer_*.json", exclude_contains=("fourier_sigma",)
    )
    pde_sigma_path = latest_optional_file("experiments/pde_transfer/pde_fourier_sigma_*.json")
    fairness_paths = {key: path for key, path in FAIRNESS_SWEEP_PATHS.items() if path.exists()}
    cross_arch_path = latest_optional_file("experiments/cross_arch_diagnostics_*/results.json")
    scaling_arch_path = ROOT / "experiments" / "scaling_law_architectures" / "scaling_law_architectures.json"

    manifest = build_manifest(
        timestamp=timestamp,
        arch_1d=load_json(arch_1d_path) if arch_1d_path.exists() else None,
        arch_2d=load_json(arch_2d_path) if arch_2d_path.exists() else None,
        sigma_ablation=load_json(sigma_path) if sigma_path.exists() else None,
        pde_transfer=load_json(pde_path) if pde_path is not None else None,
        pde_sigma_sweep=load_json(pde_sigma_path) if pde_sigma_path is not None else None,
        fairness_sweeps={key: load_json(path) for key, path in fairness_paths.items()} or None,
        cross_arch=load_json(cross_arch_path) if cross_arch_path is not None else None,
        scaling_arch=load_json(scaling_arch_path) if scaling_arch_path.exists() else None,
    )
    manifest["provenance"]["source"] = "run_revision_experiments.build_from_saved"
    manifest["provenance"]["description"] = "Revision manifest rebuilt from saved experiment artifacts"
    manifest_path = save_manifest(run_dir, manifest)
    return manifest_path, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-saved", action="store_true", help="Rebuild a revision manifest from saved outputs")
    parser.add_argument("--timestamp", default=None, help="Timestamp for the revision manifest directory")
    parser.add_argument("--quick", action="store_true", help="Use a short smoke-test profile")
    parser.add_argument("--skip-1d", action="store_true", help="Skip 1D architecture multiseed")
    parser.add_argument("--skip-2d", action="store_true", help="Skip 2D architecture multiseed")
    parser.add_argument("--skip-sigma", action="store_true", help="Skip the 2D Fourier sigma ablation")
    parser.add_argument("--skip-diagnostics", action="store_true", help="Skip cross-architecture diagnostics")
    parser.add_argument("--skip-scaling", action="store_true", help="Skip the cross-architecture scaling-law audit")
    parser.add_argument("--with-pde-suite", action="store_true", help="Run optional heat/Burgers/NLS PDE transfer suite")
    parser.add_argument("--pde-profile", choices=["smoke", "quick", "paper"], default=None)
    parser.add_argument("--pdes", choices=["heat", "burgers", "nls"], nargs="+", default=None)
    parser.add_argument(
        "--pde-fourier-sigma",
        type=float,
        default=10.0,
        help="Fourier feature scale for the ordinary PDE suite.",
    )
    parser.add_argument(
        "--pde-matched-optimizer-control",
        action="store_true",
        help="Add PDE scratch baselines using the fine-tuning learning rate.",
    )
    parser.add_argument(
        "--pde-fourier-feature-ablation",
        action="store_true",
        help="Add PDE Fourier B-reuse/weight-reuse ablations.",
    )
    parser.add_argument(
        "--pde-save-curves",
        action="store_true",
        help="Save target-phase mini-batch loss curves for PDE experiments.",
    )
    parser.add_argument(
        "--with-pde-fourier-sigma-sweep",
        action="store_true",
        help="Run Fourier-only sigma sweeps on the PDE suite.",
    )
    parser.add_argument("--pde-fourier-sigmas", type=float, nargs="+", default=None)
    parser.add_argument("--with-fairness", action="store_true", help="Run all optional reviewer-facing fairness sweeps")
    parser.add_argument("--with-siren-sweep", action="store_true", help="Run the optional 2D SIREN omega_0 and init-scale sweeps")
    parser.add_argument("--with-relu-sweeps", action="store_true", help="Run the optional 2D ReLU width/depth/ft-lr sweeps")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--sigmas", type=float, nargs="+", default=None)
    parser.add_argument("--omegas", type=float, nargs="+", default=None)
    parser.add_argument("--siren-init-scales", type=float, nargs="+", default=None)
    parser.add_argument("--relu-widths", type=int, nargs="+", default=None)
    parser.add_argument("--relu-depths", type=int, nargs="+", default=None)
    parser.add_argument("--relu-ft-lrs", type=float, nargs="+", default=None)
    args = parser.parse_args()

    if args.from_saved:
        timestamp = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        manifest_path, manifest = build_from_saved(timestamp)
        print("=" * 72)
        print("REVISION MANIFEST REBUILT FROM SAVED ARTIFACTS")
        print("=" * 72)
        print(f"Manifest: {manifest_path}")
        for key, value in manifest["files"].items():
            print(f"  {key}: {value}")
        return manifest

    from experiment_multiseed import SEEDS, run_architecture_multiseed, run_2d_architecture_multiseed
    from experiment_2d_sigma_ablation import run_sigma_ablation
    from experiment_cross_architecture_diagnostics import main as run_cross_arch_diagnostics
    from experiment_scaling_law_architectures import run_scaling_architectures, save_results as save_scaling_arch_results
    from experiment_2d_fairness_sweeps import run_fairness_sweeps
    from experiment_pde_transfer import run_pde_fourier_sigma_sweep, run_pde_suite

    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds
    if seeds is None:
        seeds = SEEDS[:3] if args.quick else SEEDS
    sigmas = args.sigmas
    if sigmas is None:
        sigmas = [1.0, 10.0] if args.quick else [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    omegas = args.omegas
    if omegas is None:
        omegas = [20.0, 30.0, 50.0] if args.quick else [10.0, 20.0, 30.0, 50.0, 100.0]
    siren_init_scales = args.siren_init_scales
    if siren_init_scales is None:
        siren_init_scales = [0.5, 1.0, 2.0]
    relu_widths = args.relu_widths
    if relu_widths is None:
        relu_widths = [64, 128] if args.quick else [64, 128, 256]
    relu_depths = args.relu_depths
    if relu_depths is None:
        relu_depths = [2, 3, 4] if args.quick else [2, 3, 4, 5]
    relu_ft_lrs = args.relu_ft_lrs
    if relu_ft_lrs is None:
        relu_ft_lrs = [1e-4, 3e-4] if args.quick else [3e-5, 1e-4, 3e-4]
    pde_profile = args.pde_profile or ("smoke" if args.quick else "quick")
    pdes = args.pdes or ["heat", "burgers", "nls"]
    pde_fourier_sigmas = args.pde_fourier_sigmas
    if pde_fourier_sigmas is None:
        pde_fourier_sigmas = [1.0, 10.0] if args.quick else [0.5, 1.0, 2.0, 5.0, 10.0]
    pde_output_suffix = None
    if (
        args.pde_matched_optimizer_control
        or args.pde_fourier_feature_ablation
        or args.pde_save_curves
        or args.pde_fourier_sigma != 10.0
    ):
        pde_output_suffix = "reviewer_controls"
    run_siren_sweep = args.with_fairness or args.with_siren_sweep
    run_relu_sweeps = args.with_fairness or args.with_relu_sweeps

    print("=" * 72)
    print("REVISION EXPERIMENT PIPELINE")
    print("=" * 72)
    print(f"Output manifest dir: {run_dir}")
    print(f"Seeds: {seeds}")
    print(f"Sigmas: {sigmas}")
    if run_siren_sweep:
        print(f"SIREN omegas: {omegas}")
        print(f"SIREN init scales: {siren_init_scales}")
    if run_relu_sweeps:
        print(f"ReLU widths: {relu_widths}")
        print(f"ReLU depths: {relu_depths}")
        print(f"ReLU ft lrs: {relu_ft_lrs}")
    if args.with_pde_suite:
        print(f"PDE suite profile: {pde_profile}")
        print(f"PDE suite families: {pdes}")
        print(f"PDE Fourier sigma: {args.pde_fourier_sigma:g}")
    if args.with_pde_fourier_sigma_sweep:
        print(f"PDE Fourier sigma sweep profile: {pde_profile}")
        print(f"PDE Fourier sigma sweep families: {pdes}")
        print(f"PDE Fourier sigmas: {pde_fourier_sigmas}")
    if args.pde_matched_optimizer_control:
        print("PDE matched optimizer control: enabled")
    if args.pde_fourier_feature_ablation:
        print("PDE Fourier feature-map ablation: enabled")

    arch_1d = None
    arch_2d = None
    sigma_ablation = None
    pde_transfer = None
    pde_sigma_sweep = None
    fairness_sweeps = {}
    cross_arch = None
    scaling_arch = None

    step = 1
    total = (
        5
        - int(args.skip_1d)
        - int(args.skip_2d)
        - int(args.skip_sigma)
        - int(args.skip_diagnostics)
        - int(args.skip_scaling)
        + int(args.with_pde_suite)
        + int(args.with_pde_fourier_sigma_sweep)
        + int(run_siren_sweep)
        + int(run_relu_sweeps)
    )

    if not args.skip_1d:
        print(f"\n[{step}/{total}] 1D architecture multiseed")
        arch_1d = run_architecture_multiseed(seeds)
        step += 1

    if not args.skip_2d:
        print(f"\n[{step}/{total}] 2D architecture multiseed")
        arch_2d = run_2d_architecture_multiseed(seeds)
        step += 1

    if not args.skip_sigma:
        print(f"\n[{step}/{total}] 2D Fourier sigma ablation with random controls")
        sigma_ablation = run_sigma_ablation(seeds=seeds, sigmas=sigmas)
        step += 1

    if args.with_pde_suite:
        print(f"\n[{step}/{total}] Heat/Burgers/NLS PDE transfer suite")
        pde_transfer = run_pde_suite(
            pdes=pdes,
            seeds=seeds if pde_profile != "smoke" else seeds[:1],
            profile_name=pde_profile,
            fourier_sigma=args.pde_fourier_sigma,
            matched_optimizer_control=args.pde_matched_optimizer_control,
            fourier_feature_ablation=args.pde_fourier_feature_ablation,
            save_curves=args.pde_save_curves,
            output_suffix=pde_output_suffix,
        )
        step += 1

    if args.with_pde_fourier_sigma_sweep:
        print(f"\n[{step}/{total}] PDE Fourier sigma sweep")
        pde_sigma_sweep = run_pde_fourier_sigma_sweep(
            pdes=pdes,
            sigmas=pde_fourier_sigmas,
            seeds=seeds if pde_profile != "smoke" else seeds[:1],
            profile_name=pde_profile,
            matched_optimizer_control=args.pde_matched_optimizer_control,
            fourier_feature_ablation=args.pde_fourier_feature_ablation,
            save_curves=args.pde_save_curves,
            output_suffix="reviewer_sigma",
        )
        step += 1

    if run_siren_sweep:
        print(f"\n[{step}/{total}] 2D SIREN fairness sweeps")
        fairness_sweeps.update(
            run_fairness_sweeps(
                seeds=seeds,
                omegas=omegas,
                init_scales=siren_init_scales,
                pre_epochs=300 if args.quick else 1500,
                ft_epochs=100 if args.quick else 300,
                run_siren=True,
                run_siren_init=True,
                run_relu_width=False,
                run_relu_depth=False,
                run_relu_ftlr=False,
            )
        )
        step += 1

    if run_relu_sweeps:
        print(f"\n[{step}/{total}] 2D ReLU fairness sweeps")
        fairness_sweeps.update(
            run_fairness_sweeps(
                seeds=seeds,
                widths=relu_widths,
                depths=relu_depths,
                ft_lrs=relu_ft_lrs,
                pre_epochs=300 if args.quick else 1500,
                ft_epochs=100 if args.quick else 300,
                run_siren=False,
                run_siren_init=False,
                run_relu_width=True,
                run_relu_depth=True,
                run_relu_ftlr=True,
            )
        )
        step += 1

    if not args.skip_diagnostics:
        print(f"\n[{step}/{total}] Cross-architecture diagnostics")
        cross_arch = run_cross_arch_diagnostics(
            base_seed=42,
            sharpness_seeds=3 if args.quick else 5,
            pr_epochs=300 if args.quick else 1500,
            sharpness_epochs=300 if args.quick else 1500,
            cka_epochs=300 if args.quick else 1500,
        )
        step += 1

    if not args.skip_scaling:
        print(f"\n[{step}/{total}] Cross-architecture scaling-law audit")
        scaling_arch = run_scaling_architectures(
            seeds=seeds[:3],
            delta_ts=[0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2],
            t_source=0.5,
            pre_epochs=300 if args.quick else 1500,
            ft_epochs=100 if args.quick else 300,
        )
        scaling_arch, _ = save_scaling_arch_results(scaling_arch)

    manifest = build_manifest(
        timestamp=timestamp,
        arch_1d=arch_1d,
        arch_2d=arch_2d,
        sigma_ablation=sigma_ablation,
        pde_transfer=pde_transfer,
        pde_sigma_sweep=pde_sigma_sweep,
        fairness_sweeps=fairness_sweeps or None,
        cross_arch=cross_arch,
        scaling_arch=scaling_arch,
    )
    manifest_path = save_manifest(run_dir, manifest)

    print("\n" + "=" * 72)
    print("REVISION PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Manifest: {manifest_path}")
    for key, value in manifest["files"].items():
        print(f"  {key}: {value}")

    return manifest


if __name__ == "__main__":
    main()
