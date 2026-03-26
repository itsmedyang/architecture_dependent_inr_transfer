"""
experiment_2d_fairness_sweeps.py
================================
Reviewer-facing 2D family sweeps for SIREN and ReLU.

These sweeps reuse the same 2D geometric-vs-random protocol as the main
architecture comparison and the Fourier sigma ablation, but vary one family
hyperparameter at a time so that within-family best-effort transfer can be
audited rather than inferred from a single default configuration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path("experiments") / "fairness_sweeps_2d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SIREN_OMEGAS = [10.0, 20.0, 30.0, 50.0, 100.0]
DEFAULT_SIREN_INIT_SCALES = [0.5, 1.0, 2.0]
DEFAULT_RELU_WIDTHS = [64, 128, 256]
DEFAULT_RELU_DEPTHS = [2, 3, 4, 5]
DEFAULT_RELU_FT_LRS = [3e-5, 1e-4, 3e-4]


def make_siren_omega_variants(omegas, hidden=128, depth=3):
    from experiment_architecture_comparison import SIREN
    from experiment_2d_sigma_ablation import make_variant

    return [
        make_variant(
            f"SIREN ω0={omega:g}",
            lambda omega=omega: SIREN(hidden=hidden, depth=depth, first_omega_0=omega),
            family="SIREN",
            metadata={
                "sweep": "siren_first_omega_0",
                "first_omega_0": float(omega),
                "hidden": int(hidden),
                "depth": int(depth),
            },
        )
        for omega in omegas
    ]


def make_siren_init_scale_variants(init_scales, hidden=128, depth=3, first_omega_0=30.0):
    from experiment_architecture_comparison import SIREN
    from experiment_2d_sigma_ablation import make_variant

    return [
        make_variant(
            f"SIREN init={scale:g}",
            lambda scale=scale: SIREN(
                hidden=hidden,
                depth=depth,
                first_omega_0=first_omega_0,
                first_init_scale=scale,
                hidden_init_scale=scale,
                final_init_scale=scale,
            ),
            family="SIREN",
            metadata={
                "sweep": "siren_init_scale",
                "first_omega_0": float(first_omega_0),
                "init_scale": float(scale),
                "hidden": int(hidden),
                "depth": int(depth),
            },
        )
        for scale in init_scales
    ]


def make_relu_width_variants(widths, depth=3):
    from experiment_architecture_comparison import ReLU_MLP
    from experiment_2d_sigma_ablation import make_variant

    return [
        make_variant(
            f"ReLU width={width}",
            lambda width=width: ReLU_MLP(hidden=width, depth=depth),
            family="ReLU MLP",
            metadata={
                "sweep": "relu_width",
                "hidden": int(width),
                "depth": int(depth),
            },
        )
        for width in widths
    ]


def make_relu_depth_variants(depths, hidden=128):
    from experiment_architecture_comparison import ReLU_MLP
    from experiment_2d_sigma_ablation import make_variant

    return [
        make_variant(
            f"ReLU depth={depth}",
            lambda depth=depth: ReLU_MLP(hidden=hidden, depth=depth),
            family="ReLU MLP",
            metadata={
                "sweep": "relu_depth",
                "hidden": int(hidden),
                "depth": int(depth),
            },
        )
        for depth in depths
    ]


def make_relu_ftlr_variants(ft_lrs, hidden=128, depth=3):
    from experiment_architecture_comparison import ReLU_MLP
    from experiment_2d_sigma_ablation import make_variant

    return [
        make_variant(
            f"ReLU ft-lr={ft_lr:g}",
            lambda hidden=hidden, depth=depth: ReLU_MLP(hidden=hidden, depth=depth),
            family="ReLU MLP",
            train={"ft_lr": float(ft_lr)},
            metadata={
                "sweep": "relu_ft_lr",
                "hidden": int(hidden),
                "depth": int(depth),
                "ft_lr": float(ft_lr),
            },
        )
        for ft_lr in ft_lrs
    ]


def run_siren_omega_sweep(seeds, omegas=None, pre_epochs=1500, ft_epochs=300):
    from experiment_2d_sigma_ablation import run_variant_ablation

    omegas = DEFAULT_SIREN_OMEGAS if omegas is None else omegas
    return run_variant_ablation(
        seeds=seeds,
        variants=make_siren_omega_variants(omegas),
        out_dir=OUT_DIR,
        outfile_name="siren_omega_sweep.json",
        comparison="2D SIREN first-layer omega_0 sweep with independent-seed random controls",
        source_label="experiment_2d_fairness_sweeps.run_siren_omega_sweep",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={"omegas": [float(omega) for omega in omegas]},
    )


def run_siren_init_scale_sweep(seeds, init_scales=None, pre_epochs=1500, ft_epochs=300):
    from experiment_2d_sigma_ablation import run_variant_ablation

    init_scales = DEFAULT_SIREN_INIT_SCALES if init_scales is None else init_scales
    return run_variant_ablation(
        seeds=seeds,
        variants=make_siren_init_scale_variants(init_scales),
        out_dir=OUT_DIR,
        outfile_name="siren_init_scale_sweep.json",
        comparison="2D SIREN initialization-scale sweep with independent-seed random controls",
        source_label="experiment_2d_fairness_sweeps.run_siren_init_scale_sweep",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={"init_scales": [float(scale) for scale in init_scales]},
    )


def run_relu_width_sweep(seeds, widths=None, pre_epochs=1500, ft_epochs=300):
    from experiment_2d_sigma_ablation import run_variant_ablation

    widths = DEFAULT_RELU_WIDTHS if widths is None else widths
    return run_variant_ablation(
        seeds=seeds,
        variants=make_relu_width_variants(widths),
        out_dir=OUT_DIR,
        outfile_name="relu_width_sweep.json",
        comparison="2D ReLU width sweep with independent-seed random controls",
        source_label="experiment_2d_fairness_sweeps.run_relu_width_sweep",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={"widths": [int(width) for width in widths]},
    )


def run_relu_depth_sweep(seeds, depths=None, pre_epochs=1500, ft_epochs=300):
    from experiment_2d_sigma_ablation import run_variant_ablation

    depths = DEFAULT_RELU_DEPTHS if depths is None else depths
    return run_variant_ablation(
        seeds=seeds,
        variants=make_relu_depth_variants(depths),
        out_dir=OUT_DIR,
        outfile_name="relu_depth_sweep.json",
        comparison="2D ReLU depth sweep with independent-seed random controls",
        source_label="experiment_2d_fairness_sweeps.run_relu_depth_sweep",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={"depths": [int(depth) for depth in depths]},
    )


def run_relu_ftlr_sweep(seeds, ft_lrs=None, pre_epochs=1500, ft_epochs=300):
    from experiment_2d_sigma_ablation import run_variant_ablation

    ft_lrs = DEFAULT_RELU_FT_LRS if ft_lrs is None else ft_lrs
    return run_variant_ablation(
        seeds=seeds,
        variants=make_relu_ftlr_variants(ft_lrs),
        out_dir=OUT_DIR,
        outfile_name="relu_ftlr_sweep.json",
        comparison="2D ReLU fine-tuning learning-rate sweep with independent-seed random controls",
        source_label="experiment_2d_fairness_sweeps.run_relu_ftlr_sweep",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={"ft_lrs": [float(ft_lr) for ft_lr in ft_lrs]},
    )


def run_fairness_sweeps(
    seeds,
    *,
    omegas=None,
    init_scales=None,
    widths=None,
    depths=None,
    ft_lrs=None,
    pre_epochs=1500,
    ft_epochs=300,
    run_siren=True,
    run_siren_init=None,
    run_relu_width=True,
    run_relu_depth=True,
    run_relu_ftlr=True,
):
    if run_siren_init is None:
        run_siren_init = run_siren

    outputs = {}
    if run_siren:
        outputs["siren_omega"] = run_siren_omega_sweep(
            seeds=seeds,
            omegas=omegas,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
        )
    if run_siren_init:
        outputs["siren_init_scale"] = run_siren_init_scale_sweep(
            seeds=seeds,
            init_scales=init_scales,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
        )
    if run_relu_width:
        outputs["relu_width"] = run_relu_width_sweep(
            seeds=seeds,
            widths=widths,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
        )
    if run_relu_depth:
        outputs["relu_depth"] = run_relu_depth_sweep(
            seeds=seeds,
            depths=depths,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
        )
    if run_relu_ftlr:
        outputs["relu_ftlr"] = run_relu_ftlr_sweep(
            seeds=seeds,
            ft_lrs=ft_lrs,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
        )
    return outputs


def main():
    from experiment_2d_sigma_ablation import _print_summary
    from experiment_multiseed import SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--omegas", type=float, nargs="+", default=DEFAULT_SIREN_OMEGAS)
    parser.add_argument("--siren-init-scales", type=float, nargs="+", default=DEFAULT_SIREN_INIT_SCALES)
    parser.add_argument("--relu-widths", type=int, nargs="+", default=DEFAULT_RELU_WIDTHS)
    parser.add_argument("--relu-depths", type=int, nargs="+", default=DEFAULT_RELU_DEPTHS)
    parser.add_argument("--relu-ft-lrs", type=float, nargs="+", default=DEFAULT_RELU_FT_LRS)
    parser.add_argument("--pre-epochs", type=int, default=1500)
    parser.add_argument("--ft-epochs", type=int, default=300)
    parser.add_argument("--skip-siren", action="store_true")
    parser.add_argument("--skip-relu-width", action="store_true")
    parser.add_argument("--skip-relu-depth", action="store_true")
    parser.add_argument("--skip-relu-ftlr", action="store_true")
    args = parser.parse_args()

    print("=" * 72)
    print(f"2D FAIRNESS SWEEPS WITH RANDOM CONTROLS ({len(args.seeds)} seeds)")
    print("=" * 72)
    outputs = run_fairness_sweeps(
        seeds=args.seeds,
        omegas=args.omegas,
        init_scales=args.siren_init_scales,
        widths=args.relu_widths,
        depths=args.relu_depths,
        ft_lrs=args.relu_ft_lrs,
        pre_epochs=args.pre_epochs,
        ft_epochs=args.ft_epochs,
        run_siren=not args.skip_siren,
        run_siren_init=not args.skip_siren,
        run_relu_width=not args.skip_relu_width,
        run_relu_depth=not args.skip_relu_depth,
        run_relu_ftlr=not args.skip_relu_ftlr,
    )

    for key, out in outputs.items():
        print(f"\n=== {key} ===")
        _print_summary(out)


if __name__ == "__main__":
    main()
