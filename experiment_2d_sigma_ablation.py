"""
experiment_2d_sigma_ablation.py
===============================
2D Fourier-feature scale ablation with the same geometric-vs-random protocol
used in the main architecture sweep.

This experiment is intentionally narrower than the full architecture sweep:
it fixes the architecture family to SIREN plus Fourier-feature MLPs at
different bandwidths sigma, then asks two questions.

1. Does changing sigma alter absolute geometric transfer?
2. Does the resulting transfer remain specific under independent-seed random
   controls?

The implementation mirrors experiment_multiseed.run_2d_architecture_multiseed
so that the ablation is numerically comparable to the main 2D results.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path("experiments") / "sigma_ablation_2d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TRAIN_CFG = {
    "pre_lr": 1e-3,
    "ft_lr": 1e-4,
    "scratch_lr": 1e-3,
}


def make_variant(name, factory, family=None, train=None, metadata=None):
    train_cfg = dict(DEFAULT_TRAIN_CFG)
    if train is not None:
        train_cfg.update(train)
    return {
        "name": name,
        "family": family or name,
        "factory": factory,
        "train": train_cfg,
        "metadata": metadata or {},
    }


def _normalize_variants(variants):
    normalized = []
    for variant in variants:
        norm = dict(variant)
        norm["train"] = dict(DEFAULT_TRAIN_CFG, **variant.get("train", {}))
        norm["metadata"] = dict(variant.get("metadata", {}))
        normalized.append(norm)
    return normalized


def _variant_specs_for_json(variants):
    return [
        {
            "name": variant["name"],
            "family": variant["family"],
            "train": dict(variant["train"]),
            "metadata": dict(variant.get("metadata", {})),
        }
        for variant in variants
    ]


def make_architectures(sigmas, include_siren=True):
    from experiment_architecture_comparison import FourierFeatureNet, SIREN

    variants = []
    if include_siren:
        variants.append(
            make_variant(
                "SIREN",
                lambda: SIREN(),
                family="SIREN",
                metadata={"first_omega_0": 30.0, "hidden": 128, "depth": 3},
            )
        )
    for sigma in sigmas:
        variants.append(
            make_variant(
                f"Fourier σ={sigma:g}",
                lambda sigma=sigma: FourierFeatureNet(sigma=sigma),
                family="Fourier Features",
                metadata={"sigma": float(sigma), "hidden": 128, "depth": 3},
            )
        )
    return variants


def pairwise_tests(raw, seeds, variants, directions, key):
    from scipy import stats as sp_stats

    names = [variant["name"] for variant in variants]
    comparisons = {}
    for direction in list(directions) + ["macro_mean"]:
        comparisons[direction] = {}
        for i, name_a in enumerate(names):
            for name_b in names[i + 1:]:
                if direction == "macro_mean":
                    vals_a = [
                        np.mean([raw[str(s)][name_a][d][key] for d in directions])
                        for s in seeds
                    ]
                    vals_b = [
                        np.mean([raw[str(s)][name_b][d][key] for d in directions])
                        for s in seeds
                    ]
                else:
                    vals_a = [raw[str(s)][name_a][direction][key] for s in seeds]
                    vals_b = [raw[str(s)][name_b][direction][key] for s in seeds]
                diffs = [a - b for a, b in zip(vals_a, vals_b)]
                if len(set(diffs)) > 1:
                    stat, p = sp_stats.wilcoxon(vals_a, vals_b, alternative="two-sided")
                    comparisons[direction][f"{name_a} vs {name_b}"] = {
                        "statistic": float(stat),
                        "p": float(p),
                        "mean_diff": float(np.mean(np.array(vals_a) - np.array(vals_b))),
                    }
                else:
                    comparisons[direction][f"{name_a} vs {name_b}"] = {
                        "statistic": float("nan"),
                        "p": float("nan"),
                        "mean_diff": 0.0,
                    }
    return comparisons


def summarize_ablation(raw, seeds, variants, directions):
    from scipy import stats as sp_stats
    from experiment_multiseed import summarize

    summary = {}
    metric_keys = ("geometric", "random", "ratio", "curve_geometric", "curve_random")

    for variant in variants:
        arch_name = variant["name"]
        summary[arch_name] = {}
        for direction in directions:
            geo_vals = [raw[str(seed)][arch_name][direction]["geometric"] for seed in seeds]
            rnd_vals = [raw[str(seed)][arch_name][direction]["random"] for seed in seeds]
            ratio_vals = [raw[str(seed)][arch_name][direction]["ratio"] for seed in seeds]
            geo_curve_vals = [raw[str(seed)][arch_name][direction]["curve_geometric"] for seed in seeds]
            rnd_curve_vals = [raw[str(seed)][arch_name][direction]["curve_random"] for seed in seeds]
            diffs = [g - r for g, r in zip(geo_vals, rnd_vals)]
            if len(set(diffs)) > 1:
                stat, p = sp_stats.wilcoxon(geo_vals, rnd_vals, alternative="greater")
            else:
                stat, p = float("nan"), float("nan")
            summary[arch_name][direction] = {
                "geometric": summarize(geo_vals),
                "random": summarize(rnd_vals),
                "curve_geometric": summarize(geo_curve_vals),
                "curve_random": summarize(rnd_curve_vals),
                "ratio": summarize(ratio_vals),
                "wilcoxon_greater": {"statistic": float(stat), "p": float(p)},
            }

        for key in metric_keys:
            macro_vals = [
                float(np.mean([raw[str(seed)][arch_name][direction][key] for direction in directions]))
                for seed in seeds
            ]
            summary[arch_name][f"macro_{key}"] = summarize(macro_vals)

    return summary


def run_variant_ablation(
    seeds,
    variants,
    *,
    out_dir,
    outfile_name,
    comparison,
    source_label,
    pre_epochs=1500,
    ft_epochs=300,
    extra_metadata=None,
):
    from experiment_architecture_comparison import train_model as train_arch_model
    from experiment_2d_elliptic import SOURCE_2D, TARGETS_2D, geometric_target_2d, random_target_2d
    from experiment_multiseed import (
        build_target_dataset,
        compute_curve_metrics,
        set_all_seeds,
    )

    variants = _normalize_variants(variants)
    directions = list(TARGETS_2D.keys())
    out_dir.mkdir(parents=True, exist_ok=True)

    source_geo_x, source_geo_y = build_target_dataset(geometric_target_2d(*SOURCE_2D))
    raw = {}

    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        raw[str(seed)] = {}
        source_rnd_x, source_rnd_y = build_target_dataset(random_target_2d(*SOURCE_2D, seed=seed))

        for arch_idx, variant in enumerate(variants):
            arch_name = variant["name"]
            model_factory = variant["factory"]
            train_cfg = variant["train"]

            print(f"\nArchitecture: {arch_name}")
            set_all_seeds(seed + arch_idx * 10000)
            geo_source_model = model_factory().to(source_geo_x.device)
            train_arch_model(
                geo_source_model,
                source_geo_x,
                source_geo_y,
                epochs=pre_epochs,
                lr=train_cfg["pre_lr"],
            )

            set_all_seeds(seed + arch_idx * 10000 + 2000)
            rnd_source_model = model_factory().to(source_rnd_x.device)
            train_arch_model(
                rnd_source_model,
                source_rnd_x,
                source_rnd_y,
                epochs=pre_epochs,
                lr=train_cfg["pre_lr"],
            )

            raw[str(seed)][arch_name] = {}

            for dir_idx, (direction, point) in enumerate(TARGETS_2D.items()):
                geo_x, geo_y = build_target_dataset(geometric_target_2d(*point))
                geo_transfer_model = copy.deepcopy(geo_source_model)
                geo_losses_transfer = train_arch_model(
                    geo_transfer_model,
                    geo_x,
                    geo_y,
                    epochs=ft_epochs,
                    lr=train_cfg["ft_lr"],
                )
                set_all_seeds(seed + arch_idx * 10000 + 1000 + dir_idx)
                geo_scratch_model = model_factory().to(geo_x.device)
                geo_losses_scratch = train_arch_model(
                    geo_scratch_model,
                    geo_x,
                    geo_y,
                    epochs=ft_epochs,
                    lr=train_cfg["scratch_lr"],
                )
                geo_advantage = geo_losses_scratch[-1] / (geo_losses_transfer[-1] + 1e-10)
                geo_curve = compute_curve_metrics(geo_losses_transfer, geo_losses_scratch)["curve_advantage"]

                random_target_seed = seed + 10000 + dir_idx
                rnd_x, rnd_y = build_target_dataset(random_target_2d(*point, seed=random_target_seed))
                rnd_transfer_model = copy.deepcopy(rnd_source_model)
                rnd_losses_transfer = train_arch_model(
                    rnd_transfer_model,
                    rnd_x,
                    rnd_y,
                    epochs=ft_epochs,
                    lr=train_cfg["ft_lr"],
                )
                set_all_seeds(seed + arch_idx * 10000 + 4000 + dir_idx)
                rnd_scratch_model = model_factory().to(rnd_x.device)
                rnd_losses_scratch = train_arch_model(
                    rnd_scratch_model,
                    rnd_x,
                    rnd_y,
                    epochs=ft_epochs,
                    lr=train_cfg["scratch_lr"],
                )
                rnd_advantage = rnd_losses_scratch[-1] / (rnd_losses_transfer[-1] + 1e-10)
                rnd_curve = compute_curve_metrics(rnd_losses_transfer, rnd_losses_scratch)["curve_advantage"]
                ratio = geo_advantage / (rnd_advantage + 1e-10)

                raw[str(seed)][arch_name][direction] = {
                    "geometric": float(geo_advantage),
                    "random": float(rnd_advantage),
                    "curve_geometric": float(geo_curve),
                    "curve_random": float(rnd_curve),
                    "ratio": float(ratio),
                    "random_source_seed": int(seed),
                    "random_target_seed": int(random_target_seed),
                    "losses": {
                        "geometric": {
                            "transfer_final": float(geo_losses_transfer[-1]),
                            "scratch_final": float(geo_losses_scratch[-1]),
                        },
                        "random": {
                            "transfer_final": float(rnd_losses_transfer[-1]),
                            "scratch_final": float(rnd_losses_scratch[-1]),
                        },
                    },
                }
                print(
                    f"  {direction}: geo={geo_advantage:.2f}x "
                    f"rnd={rnd_advantage:.2f}x ratio={ratio:.2f}x"
                )

    summary = summarize_ablation(raw, seeds, variants, directions)

    out = {
        "seeds": [int(seed) for seed in seeds],
        "architectures": [variant["name"] for variant in variants],
        "variants": _variant_specs_for_json(variants),
        "source": list(SOURCE_2D),
        "targets": {k: list(v) for k, v in TARGETS_2D.items()},
        "raw": raw,
        "summary": summary,
        "pairwise_geometric": pairwise_tests(raw, seeds, variants, directions, "geometric"),
        "pairwise_random": pairwise_tests(raw, seeds, variants, directions, "random"),
        "pairwise_ratio": pairwise_tests(raw, seeds, variants, directions, "ratio"),
        "pairwise_curve_geometric": pairwise_tests(raw, seeds, variants, directions, "curve_geometric"),
        "pairwise_curve_random": pairwise_tests(raw, seeds, variants, directions, "curve_random"),
        "provenance": {
            "source": source_label,
            "comparison": comparison,
            "pre_epochs": int(pre_epochs),
            "ft_epochs": int(ft_epochs),
            "random_seed_rule": "source seed=s; target seed=s+10000+direction_index",
            "ci": "bootstrap percentile 95% CI for the mean",
            "wilcoxon": "paired signed-rank test, alternative geometric > random within architecture",
            "curve_metric": "exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps))) over the fine-tuning horizon",
        },
    }
    if extra_metadata:
        out["provenance"].update(extra_metadata)

    outfile = out_dir / outfile_name
    out["files"] = {"json": str(outfile.as_posix())}
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


def run_sigma_ablation(seeds, sigmas, pre_epochs=1500, ft_epochs=300, include_siren=True):
    variants = make_architectures(sigmas, include_siren=include_siren)
    return run_variant_ablation(
        seeds=seeds,
        variants=variants,
        out_dir=OUT_DIR,
        outfile_name="2d_sigma_ablation.json",
        comparison="2D Fourier sigma ablation with independent-seed random controls",
        source_label="experiment_2d_sigma_ablation.run_sigma_ablation",
        pre_epochs=pre_epochs,
        ft_epochs=ft_epochs,
        extra_metadata={
            "sigmas": [float(sigma) for sigma in sigmas],
            "include_siren_reference": bool(include_siren),
        },
    )


def _print_summary(out):
    directions = ["dx_only", "dy_only", "both"]
    print("\nSummary:")
    for arch_name, stats_dict in out["summary"].items():
        macro_geo = stats_dict["macro_geometric"]
        macro_rnd = stats_dict["macro_random"]
        print(
            f"{arch_name:15s} "
            f"geo {macro_geo['mean']:.2f}x [{macro_geo['ci95'][0]:.2f}, {macro_geo['ci95'][1]:.2f}] "
            f"rnd {macro_rnd['mean']:.2f}x [{macro_rnd['ci95'][0]:.2f}, {macro_rnd['ci95'][1]:.2f}]"
        )
        for direction in directions:
            s = stats_dict[direction]
            print(
                f"  {direction:8s} "
                f"geo {s['geometric']['mean']:.2f}x "
                f"rnd {s['random']['mean']:.2f}x "
                f"p={s['wilcoxon_greater']['p']:.4f}"
            )


def main():
    from experiment_multiseed import SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--pre-epochs", type=int, default=1500)
    parser.add_argument("--ft-epochs", type=int, default=300)
    parser.add_argument("--no-siren", action="store_true", help="Exclude the SIREN reference model")
    args = parser.parse_args()

    print("=" * 72)
    print(f"2D FOURIER SIGMA ABLATION WITH RANDOM CONTROLS ({len(args.seeds)} seeds)")
    print("=" * 72)
    out = run_sigma_ablation(
        seeds=args.seeds,
        sigmas=args.sigmas,
        pre_epochs=args.pre_epochs,
        ft_epochs=args.ft_epochs,
        include_siren=not args.no_siren,
    )
    _print_summary(out)


if __name__ == "__main__":
    main()
