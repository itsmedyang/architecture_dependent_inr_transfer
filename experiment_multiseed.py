"""
experiment_multiseed.py
=======================
Proper multi-seed pipeline for architecture comparison and 2D transfer.
Produces bootstrap 95% CIs and Wilcoxon signed-rank tests.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sp_stats

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("experiments") / "multiseed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 7961, 15880, 314, 2718, 1618, 8086, 5555, 9999, 31415]
N_BOOTSTRAP = 10000


def bootstrap_ci(values, n_boot=N_BOOTSTRAP, alpha=0.05):
    """Compute bootstrap percentile 95% CI for the mean."""
    arr = np.array(values, dtype=float)
    n = len(arr)
    rng = np.random.default_rng(0)
    boot_means = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def summarize(values):
    arr = np.array(values, dtype=float)
    lo, hi = bootstrap_ci(values)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "std": std,
        "ci95": [lo, hi],
        "n": len(values),
        "values": [float(v) for v in values],
    }


def compute_curve_metrics(losses_transfer, losses_scratch, eps=1e-12):
    """
    Curve-aware transfer metrics on a shared training horizon.

    The main paper uses the final-loss ratio L_scratch(T) / L_transfer(T).
    Here we add a curve-level analogue:

        A_curve = exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps)))

    This is the geometric mean over epochs of the pointwise loss ratio, so it
    measures whole-trajectory dominance rather than only the terminal epoch.
    """
    transfer = np.asarray(losses_transfer, dtype=float)
    scratch = np.asarray(losses_scratch, dtype=float)
    if transfer.shape != scratch.shape:
        raise ValueError("transfer and scratch histories must have the same length")

    log_gap = np.log(scratch + eps) - np.log(transfer + eps)
    curve_advantage = float(np.exp(log_gap.mean()))

    scratch_final = float(scratch[-1])
    hit = np.flatnonzero(transfer <= scratch_final)
    epoch_to_scratch_final = int(hit[0] + 1) if hit.size else None
    speedup_to_scratch_final = (
        float(len(transfer) / epoch_to_scratch_final) if epoch_to_scratch_final is not None else 0.0
    )

    return {
        "curve_advantage": curve_advantage,
        "mean_log_gap": float(log_gap.mean()),
        "epoch_to_scratch_final": epoch_to_scratch_final,
        "speedup_to_scratch_final": speedup_to_scratch_final,
    }


def pairwise_wilcoxon(raw, seeds, architectures, key):
    """Paired two-sided Wilcoxon tests between architectures."""
    comparisons = {}
    for i, (name_a, _) in enumerate(architectures):
        for name_b, _ in architectures[i + 1:]:
            vals_a = [raw[str(s)][name_a][key] for s in seeds]
            vals_b = [raw[str(s)][name_b][key] for s in seeds]
            diffs = [a - b for a, b in zip(vals_a, vals_b)]
            if len(set(diffs)) > 1:
                stat, p = sp_stats.wilcoxon(vals_a, vals_b, alternative="two-sided")
                comparisons[f"{name_a} vs {name_b}"] = {
                    "statistic": float(stat),
                    "p": float(p),
                    "mean_diff": float(np.mean(np.array(vals_a) - np.array(vals_b))),
                }
            else:
                comparisons[f"{name_a} vs {name_b}"] = {
                    "statistic": float("nan"),
                    "p": float("nan"),
                    "mean_diff": 0.0,
                }
    return comparisons


def set_all_seeds(seed):
    """Set NumPy/Torch seeds for deterministic model initialization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_target_dataset(target_fn, n_samples=500):
    """Sample a target function on the fixed 1D grid used throughout the repo."""
    x = torch.linspace(-1, 1, n_samples).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        y = target_fn(x)
    return x, y


def summarize_2d_architecture_results(raw, seeds, architectures, directions):
    """Summarize nested architecture/direction transfer results."""
    summary = {}
    for arch_name, _ in architectures:
        summary[arch_name] = {}
        for direction in directions:
            geo_vals = [raw[str(s)][arch_name][direction]["geometric"] for s in seeds]
            rnd_vals = [raw[str(s)][arch_name][direction]["random"] for s in seeds]
            ratio_vals = [raw[str(s)][arch_name][direction]["ratio"] for s in seeds]
            geo_curve_vals = [raw[str(s)][arch_name][direction]["curve_geometric"] for s in seeds]
            rnd_curve_vals = [raw[str(s)][arch_name][direction]["curve_random"] for s in seeds]
            diffs = [g - r for g, r in zip(geo_vals, rnd_vals)]
            if len(set(diffs)) > 1:
                wilcox_stat, wilcox_p = sp_stats.wilcoxon(geo_vals, rnd_vals, alternative="greater")
            else:
                wilcox_stat, wilcox_p = float("nan"), float("nan")

            summary[arch_name][direction] = {
                "geometric": summarize(geo_vals),
                "random": summarize(rnd_vals),
                "curve_geometric": summarize(geo_curve_vals),
                "curve_random": summarize(rnd_curve_vals),
                "ratio": summarize(ratio_vals),
                "wilcoxon_greater": {"statistic": float(wilcox_stat), "p": float(wilcox_p)},
            }

    return summary


def pairwise_2d_architecture_tests(raw, seeds, architectures, directions, key):
    """Paired two-sided Wilcoxon tests between architectures for each 2D direction."""
    comparisons = {}
    for direction in directions:
        comparisons[direction] = {}
        for i, (name_a, _) in enumerate(architectures):
            for name_b, _ in architectures[i + 1:]:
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


# ── Architecture comparison ──────────────────────────────────────────

def run_architecture_multiseed(seeds=None):
    """Run architecture comparison over many seeds."""
    from experiment_architecture_comparison import (
        FourierFeatureNet, ReLU_MLP, SIREN, run_full_comparison,
    )

    seeds = seeds or SEEDS
    architectures = [
        ("SIREN", SIREN),
        ("ReLU MLP", ReLU_MLP),
        ("Fourier Features", FourierFeatureNet),
    ]

    raw = {}
    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        results = run_full_comparison(architectures, seed=seed)
        raw[str(seed)] = {
            name: {
                "geometric": float(vals["geometric"]["advantage"]),
                "random": float(vals["random"]["advantage"]),
                "geometric_curve_advantage": float(
                    compute_curve_metrics(
                        vals["geometric"]["losses_ft"], vals["geometric"]["losses_scratch"]
                    )["curve_advantage"]
                ),
                "random_curve_advantage": float(
                    compute_curve_metrics(
                        vals["random"]["losses_ft"], vals["random"]["losses_scratch"]
                    )["curve_advantage"]
                ),
            }
            for name, vals in results.items()
        }

    summary = {}
    for name, _ in architectures:
        geo = [raw[str(s)][name]["geometric"] for s in seeds]
        rnd = [raw[str(s)][name]["random"] for s in seeds]
        geo_curve = [raw[str(s)][name]["geometric_curve_advantage"] for s in seeds]
        rnd_curve = [raw[str(s)][name]["random_curve_advantage"] for s in seeds]
        ratio = [g / r for g, r in zip(geo, rnd)]

        # Wilcoxon signed-rank: geometric > random?
        diffs = [g - r for g, r in zip(geo, rnd)]
        if len(set(diffs)) > 1:
            wilcox_stat, wilcox_p = sp_stats.wilcoxon(geo, rnd, alternative="greater")
        else:
            wilcox_stat, wilcox_p = float("nan"), float("nan")

        summary[name] = {
            "geometric": summarize(geo),
            "random": summarize(rnd),
            "geometric_curve": summarize(geo_curve),
            "random_curve": summarize(rnd_curve),
            "ratio": summarize(ratio),
            "wilcoxon_greater": {"statistic": float(wilcox_stat), "p": float(wilcox_p)},
        }

    out = {
        "seeds": seeds,
        "raw": raw,
        "summary": summary,
        "pairwise_geometric": pairwise_wilcoxon(raw, seeds, architectures, "geometric"),
        "pairwise_random": pairwise_wilcoxon(raw, seeds, architectures, "random"),
        "provenance": {
            "source": "experiment_multiseed.run_architecture_multiseed",
            "comparison": "t=0.5 -> t=0.55",
            "n_bootstrap": N_BOOTSTRAP,
            "ci": "bootstrap percentile 95% CI for the mean",
            "wilcoxon": "paired signed-rank test",
            "curve_metric": "exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps))) over the fine-tuning horizon",
        },
    }
    outfile = OUT_DIR / "architecture_multiseed.json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


# ── 2D transfer ──────────────────────────────────────────────────────

def run_2d_multiseed(seeds=None):
    """Run 2D transfer over many seeds."""
    from experiment_2d_elliptic import SOURCE_2D, TARGETS_2D, geometric_target_2d, train_model

    seeds = seeds or SEEDS

    raw = {}
    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        model_source, _ = train_model(geometric_target_2d(*SOURCE_2D), epochs=1500, seed=seed)
        raw[str(seed)] = {}
        for idx, (label, point) in enumerate(TARGETS_2D.items()):
            target_fn = geometric_target_2d(*point)
            model_transfer = copy.deepcopy(model_source)
            _, losses_transfer = train_model(
                target_fn, model=model_transfer, epochs=300, lr=1e-4, seed=seed + 100 + idx
            )
            _, losses_scratch = train_model(
                target_fn, epochs=300, lr=1e-3, seed=seed + 1000 + idx
            )
            advantage = losses_scratch[-1] / (losses_transfer[-1] + 1e-10)
            raw[str(seed)][label] = {
                "advantage": float(advantage),
                "curve_advantage": float(
                    compute_curve_metrics(losses_transfer, losses_scratch)["curve_advantage"]
                ),
                "transfer_final_loss": float(losses_transfer[-1]),
                "scratch_final_loss": float(losses_scratch[-1]),
            }
            print(f"  {label}: {advantage:.2f}x")

    summary = {}
    for label in TARGETS_2D:
        vals = [raw[str(s)][label]["advantage"] for s in seeds]
        curve_vals = [raw[str(s)][label]["curve_advantage"] for s in seeds]
        summary[label] = summarize(vals)
        summary[label]["curve_advantage"] = summarize(curve_vals)

    out = {
        "seeds": seeds,
        "architecture": "SIREN",
        "source": SOURCE_2D,
        "targets": {k: list(v) for k, v in TARGETS_2D.items()},
        "raw": raw,
        "summary": summary,
        "provenance": {
            "source": "experiment_multiseed.run_2d_multiseed",
            "comparison": "corrected geometric 2D transfer only",
            "n_bootstrap": N_BOOTSTRAP,
            "ci": "bootstrap percentile 95% CI for the mean",
            "curve_metric": "exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps))) over the fine-tuning horizon",
        },
    }
    outfile = OUT_DIR / "2d_multiseed.json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


def run_2d_random_multiseed(seeds=None):
    """Run multiseed 2D geometric-vs-random specificity for the SIREN pipeline."""
    from experiment_2d_elliptic import (
        SOURCE_2D,
        TARGETS_2D,
        geometric_target_2d,
        random_target_2d,
        train_model,
    )

    seeds = seeds or SEEDS
    raw = {}

    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        geo_source_model, _ = train_model(geometric_target_2d(*SOURCE_2D), epochs=1500, seed=seed)
        rnd_source_model, _ = train_model(
            random_target_2d(*SOURCE_2D, seed=seed),
            epochs=1500,
            seed=seed + 2000,
        )
        raw[str(seed)] = {}

        for idx, (label, point) in enumerate(TARGETS_2D.items()):
            geo_target_fn = geometric_target_2d(*point)
            geo_transfer_model = copy.deepcopy(geo_source_model)
            _, geo_losses_transfer = train_model(
                geo_target_fn,
                model=geo_transfer_model,
                epochs=300,
                lr=1e-4,
                seed=seed + 100 + idx,
            )
            _, geo_losses_scratch = train_model(
                geo_target_fn,
                epochs=300,
                lr=1e-3,
                seed=seed + 1000 + idx,
            )
            geo_advantage = geo_losses_scratch[-1] / (geo_losses_transfer[-1] + 1e-10)

            random_target_seed = seed + 10000 + idx
            rnd_target_fn = random_target_2d(*point, seed=random_target_seed)
            rnd_transfer_model = copy.deepcopy(rnd_source_model)
            _, rnd_losses_transfer = train_model(
                rnd_target_fn,
                model=rnd_transfer_model,
                epochs=300,
                lr=1e-4,
                seed=seed + 3000 + idx,
            )
            _, rnd_losses_scratch = train_model(
                rnd_target_fn,
                epochs=300,
                lr=1e-3,
                seed=seed + 4000 + idx,
            )
            rnd_advantage = rnd_losses_scratch[-1] / (rnd_losses_transfer[-1] + 1e-10)
            ratio = geo_advantage / (rnd_advantage + 1e-10)

            raw[str(seed)][label] = {
                "geometric": float(geo_advantage),
                "random": float(rnd_advantage),
                "ratio": float(ratio),
                "curve_geometric": float(
                    compute_curve_metrics(geo_losses_transfer, geo_losses_scratch)["curve_advantage"]
                ),
                "curve_random": float(
                    compute_curve_metrics(rnd_losses_transfer, rnd_losses_scratch)["curve_advantage"]
                ),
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
                f"  {label}: geo={geo_advantage:.2f}x  rnd={rnd_advantage:.2f}x  "
                f"ratio={ratio:.2f}x"
            )

    summary = {}
    for label in TARGETS_2D:
        geo_vals = [raw[str(s)][label]["geometric"] for s in seeds]
        rnd_vals = [raw[str(s)][label]["random"] for s in seeds]
        ratio_vals = [raw[str(s)][label]["ratio"] for s in seeds]
        geo_curve_vals = [raw[str(s)][label]["curve_geometric"] for s in seeds]
        rnd_curve_vals = [raw[str(s)][label]["curve_random"] for s in seeds]
        diffs = [g - r for g, r in zip(geo_vals, rnd_vals)]
        if len(set(diffs)) > 1:
            wilcox_stat, wilcox_p = sp_stats.wilcoxon(geo_vals, rnd_vals, alternative="greater")
        else:
            wilcox_stat, wilcox_p = float("nan"), float("nan")

        summary[label] = {
            "geometric": summarize(geo_vals),
            "random": summarize(rnd_vals),
            "curve_geometric": summarize(geo_curve_vals),
            "curve_random": summarize(rnd_curve_vals),
            "ratio": summarize(ratio_vals),
            "wilcoxon_greater": {"statistic": float(wilcox_stat), "p": float(wilcox_p)},
        }

    out = {
        "seeds": seeds,
        "architecture": "SIREN",
        "source": list(SOURCE_2D),
        "targets": {k: list(v) for k, v in TARGETS_2D.items()},
        "raw": raw,
        "summary": summary,
        "provenance": {
            "source": "experiment_multiseed.run_2d_random_multiseed",
            "comparison": "2D geometric vs independent-seed random transfer for SIREN",
            "n_bootstrap": N_BOOTSTRAP,
            "ci": "bootstrap percentile 95% CI for the mean",
            "wilcoxon": "paired signed-rank test, alternative geometric > random",
            "random_seed_rule": "source seed=s; target seed=s+10000+direction_index",
            "curve_metric": "exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps))) over the fine-tuning horizon",
        },
    }
    outfile = OUT_DIR / "2d_random_multiseed.json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


def run_2d_architecture_multiseed(seeds=None):
    """Run a full 2D geometric-vs-random sweep for SIREN, ReLU, and Fourier."""
    from experiment_2d_elliptic import SOURCE_2D, TARGETS_2D, geometric_target_2d, random_target_2d
    from experiment_architecture_comparison import FourierFeatureNet, ReLU_MLP, SIREN, train_model as train_arch_model

    seeds = seeds or SEEDS
    architectures = [
        ("SIREN", SIREN),
        ("ReLU MLP", ReLU_MLP),
        ("Fourier Features", FourierFeatureNet),
    ]

    source_geo_x, source_geo_y = build_target_dataset(geometric_target_2d(*SOURCE_2D))
    raw = {}

    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        raw[str(seed)] = {}
        source_rnd_x, source_rnd_y = build_target_dataset(random_target_2d(*SOURCE_2D, seed=seed))

        for arch_idx, (arch_name, model_class) in enumerate(architectures):
            print(f"\nArchitecture: {arch_name}")

            set_all_seeds(seed + arch_idx * 10000)
            geo_source_model = model_class().to(DEVICE)
            train_arch_model(geo_source_model, source_geo_x, source_geo_y, epochs=1500, lr=1e-3)

            set_all_seeds(seed + arch_idx * 10000 + 2000)
            rnd_source_model = model_class().to(DEVICE)
            train_arch_model(rnd_source_model, source_rnd_x, source_rnd_y, epochs=1500, lr=1e-3)

            raw[str(seed)][arch_name] = {}

            for dir_idx, (direction, point) in enumerate(TARGETS_2D.items()):
                geo_x, geo_y = build_target_dataset(geometric_target_2d(*point))
                geo_transfer_model = copy.deepcopy(geo_source_model)
                geo_losses_transfer = train_arch_model(
                    geo_transfer_model,
                    geo_x,
                    geo_y,
                    epochs=300,
                    lr=1e-4,
                )
                set_all_seeds(seed + arch_idx * 10000 + 1000 + dir_idx)
                geo_scratch_model = model_class().to(DEVICE)
                geo_losses_scratch = train_arch_model(
                    geo_scratch_model,
                    geo_x,
                    geo_y,
                    epochs=300,
                    lr=1e-3,
                )
                geo_advantage = geo_losses_scratch[-1] / (geo_losses_transfer[-1] + 1e-10)

                random_target_seed = seed + 10000 + dir_idx
                rnd_x, rnd_y = build_target_dataset(random_target_2d(*point, seed=random_target_seed))
                rnd_transfer_model = copy.deepcopy(rnd_source_model)
                rnd_losses_transfer = train_arch_model(
                    rnd_transfer_model,
                    rnd_x,
                    rnd_y,
                    epochs=300,
                    lr=1e-4,
                )
                set_all_seeds(seed + arch_idx * 10000 + 4000 + dir_idx)
                rnd_scratch_model = model_class().to(DEVICE)
                rnd_losses_scratch = train_arch_model(
                    rnd_scratch_model,
                    rnd_x,
                    rnd_y,
                    epochs=300,
                    lr=1e-3,
                )
                rnd_advantage = rnd_losses_scratch[-1] / (rnd_losses_transfer[-1] + 1e-10)
                ratio = geo_advantage / (rnd_advantage + 1e-10)

                raw[str(seed)][arch_name][direction] = {
                    "geometric": float(geo_advantage),
                    "random": float(rnd_advantage),
                    "ratio": float(ratio),
                    "curve_geometric": float(
                        compute_curve_metrics(geo_losses_transfer, geo_losses_scratch)["curve_advantage"]
                    ),
                    "curve_random": float(
                        compute_curve_metrics(rnd_losses_transfer, rnd_losses_scratch)["curve_advantage"]
                    ),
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
                    f"  {direction}: geo={geo_advantage:.2f}x  rnd={rnd_advantage:.2f}x  "
                    f"ratio={ratio:.2f}x"
                )

    summary = summarize_2d_architecture_results(raw, seeds, architectures, TARGETS_2D)

    out = {
        "seeds": seeds,
        "architectures": [name for name, _ in architectures],
        "source": list(SOURCE_2D),
        "targets": {k: list(v) for k, v in TARGETS_2D.items()},
        "raw": raw,
        "summary": summary,
        "pairwise_geometric": pairwise_2d_architecture_tests(
            raw, seeds, architectures, TARGETS_2D, "geometric"
        ),
        "pairwise_random": pairwise_2d_architecture_tests(
            raw, seeds, architectures, TARGETS_2D, "random"
        ),
        "pairwise_ratio": pairwise_2d_architecture_tests(
            raw, seeds, architectures, TARGETS_2D, "ratio"
        ),
        "provenance": {
            "source": "experiment_multiseed.run_2d_architecture_multiseed",
            "comparison": "2D geometric vs independent-seed random transfer for all architectures",
            "n_bootstrap": N_BOOTSTRAP,
            "ci": "bootstrap percentile 95% CI for the mean",
            "wilcoxon": "paired signed-rank test, alternative geometric > random within architecture",
            "random_seed_rule": "source seed=s; target seed=s+10000+direction_index",
            "curve_metric": "exp(mean_t log((L_scratch(t)+eps)/(L_transfer(t)+eps))) over the fine-tuning horizon",
        },
    }
    outfile = OUT_DIR / "2d_architecture_multiseed.json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


# ── CLI ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["arch", "2d", "2d_random", "2d_arch", "all"],
        default="all",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Override seed list (default: 10 seeds)")
    args = parser.parse_args()

    seeds = args.seeds or SEEDS

    if args.experiment in ("arch", "all"):
        print("=" * 70)
        print(f"ARCHITECTURE MULTI-SEED ({len(seeds)} seeds)")
        print("=" * 70)
        arch_out = run_architecture_multiseed(seeds)
        for name, s in arch_out["summary"].items():
            g = s["geometric"]
            r = s["random"]
            w = s["wilcoxon_greater"]
            print(
                f"{name:20s}  geo {g['mean']:.1f}x [{g['ci95'][0]:.1f}, {g['ci95'][1]:.1f}]  "
                f"rnd {r['mean']:.2f}x [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]  "
                f"Wilcoxon p={w['p']:.4f}"
            )
        print("Pairwise geometric tests (two-sided Wilcoxon):")
        for pair, stats_dict in arch_out["pairwise_geometric"].items():
            print(
                f"  {pair:34s} p={stats_dict['p']:.4f}  "
                f"mean diff={stats_dict['mean_diff']:.2f}x"
            )

    if args.experiment in ("2d", "all"):
        print("\n" + "=" * 70)
        print(f"2D TRANSFER MULTI-SEED ({len(seeds)} seeds)")
        print("=" * 70)
        td_out = run_2d_multiseed(seeds)
        for label, s in td_out["summary"].items():
            print(
                f"{label:10s}  mean {s['mean']:.1f}x  "
                f"95% CI [{s['ci95'][0]:.1f}, {s['ci95'][1]:.1f}]"
            )

    if args.experiment in ("2d_random", "all"):
        print("\n" + "=" * 70)
        print(f"2D RANDOM-CONTROL MULTI-SEED ({len(seeds)} seeds)")
        print("=" * 70)
        td_rnd_out = run_2d_random_multiseed(seeds)
        for label, s in td_rnd_out["summary"].items():
            g = s["geometric"]
            r = s["random"]
            ratio = s["ratio"]
            w = s["wilcoxon_greater"]
            print(
                f"{label:10s}  geo {g['mean']:.1f}x [{g['ci95'][0]:.1f}, {g['ci95'][1]:.1f}]  "
                f"rnd {r['mean']:.1f}x [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]  "
                f"ratio {ratio['mean']:.2f}x [{ratio['ci95'][0]:.2f}, {ratio['ci95'][1]:.2f}]  "
                f"Wilcoxon p={w['p']:.4f}"
            )

    if args.experiment in ("2d_arch", "all"):
        print("\n" + "=" * 70)
        print(f"2D ARCHITECTURE SPECIFICITY MULTI-SEED ({len(seeds)} seeds)")
        print("=" * 70)
        td_arch_out = run_2d_architecture_multiseed(seeds)
        for arch_name, direction_summary in td_arch_out["summary"].items():
            print(f"\n{arch_name}:")
            for direction, stats_dict in direction_summary.items():
                g = stats_dict["geometric"]
                r = stats_dict["random"]
                ratio = stats_dict["ratio"]
                w = stats_dict["wilcoxon_greater"]
                print(
                    f"  {direction:8s}  geo {g['mean']:.1f}x [{g['ci95'][0]:.1f}, {g['ci95'][1]:.1f}]  "
                    f"rnd {r['mean']:.1f}x [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]  "
                    f"ratio {ratio['mean']:.2f}x [{ratio['ci95'][0]:.2f}, {ratio['ci95'][1]:.2f}]  "
                    f"Wilcoxon p={w['p']:.4f}"
                )
