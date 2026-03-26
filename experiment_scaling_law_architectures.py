"""
experiment_scaling_law_architectures.py
======================================
Cross-architecture scaling-law audit for the 1D toy transfer setting.

The original scaling-law script probes only SIREN. This companion experiment
repeats the same regression for SIREN, ReLU MLP, and Fourier Features using
the exact 1D transfer protocol from experiment_architecture_comparison.py.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from experiment_architecture_comparison import (
    DEVICE,
    FourierFeatureNet,
    ReLU_MLP,
    SIREN,
    get_geometric_data,
    train_model,
)

OUT_DIR = Path("experiments") / "scaling_law_architectures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARCHITECTURES = [
    ("SIREN", SIREN),
    ("ReLU MLP", ReLU_MLP),
    ("Fourier Features", FourierFeatureNet),
]


def set_all_seeds(seed):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_transfer_advantage(model_class, t_source, t_target, seed, pre_epochs=1500, ft_epochs=300):
    model = model_class().to(DEVICE)
    x_s, y_s = get_geometric_data(t_source)
    train_model(model, x_s, y_s, epochs=pre_epochs, lr=1e-3)

    model_ft = copy.deepcopy(model)
    x_t, y_t = get_geometric_data(t_target)
    losses_ft = train_model(model_ft, x_t, y_t, epochs=ft_epochs, lr=1e-4)

    set_all_seeds(seed + 1000)
    model_scratch = model_class().to(DEVICE)
    losses_scratch = train_model(model_scratch, x_t, y_t, epochs=ft_epochs, lr=1e-3)
    return float(losses_scratch[-1] / (losses_ft[-1] + 1e-10))


def fit_scaling(delta_ts, advantages):
    log_inv_dt2 = np.log10(1.0 / np.asarray(delta_ts, dtype=float) ** 2)
    log_adv = np.log10(np.asarray(advantages, dtype=float))
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_inv_dt2, log_adv)
    n_pts = len(log_inv_dt2)
    t_stat_theory = (slope - 1.0) / std_err if std_err > 0 else float("inf")
    t_dist = stats.t(df=n_pts - 2)
    p_value_theory = float(2.0 * t_dist.sf(abs(t_stat_theory)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_value**2),
        "slope_err": float(std_err),
        "p_value_slope0": float(p_value),
        "p_value_slope1": p_value_theory,
        "t_stat_slope1": float(t_stat_theory),
        "theory_rejected": bool(p_value_theory < 0.05),
        "log_inv_dt2": [float(x) for x in log_inv_dt2],
        "log_adv": [float(x) for x in log_adv],
    }


def run_scaling_architectures(seeds, delta_ts, t_source=0.5, pre_epochs=1500, ft_epochs=300):
    out = {
        "device": DEVICE,
        "t_source": float(t_source),
        "delta_ts": [float(dt) for dt in delta_ts],
        "seeds": [int(seed) for seed in seeds],
        "architectures": {},
        "provenance": {
            "source": "experiment_scaling_law_architectures.run_scaling_architectures",
            "description": "Cross-architecture scaling-law test in the 1D toy transfer setting",
            "pre_epochs": int(pre_epochs),
            "ft_epochs": int(ft_epochs),
        },
    }

    for arch_name, model_class in ARCHITECTURES:
        print(f"\n{'=' * 70}\nSCALING LAW: {arch_name}\n{'=' * 70}")
        raw = {}
        mean_advantages = []
        for dt in delta_ts:
            t_target = t_source + dt
            advs = []
            for seed in seeds:
                set_all_seeds(seed)
                adv = compute_transfer_advantage(
                    model_class=model_class,
                    t_source=t_source,
                    t_target=t_target,
                    seed=seed,
                    pre_epochs=pre_epochs,
                    ft_epochs=ft_epochs,
                )
                advs.append(float(adv))
            raw[f"{dt:g}"] = {
                "t_target": float(t_target),
                "advantages": advs,
                "mean_advantage": float(np.mean(advs)),
                "std_advantage": float(np.std(advs, ddof=1)) if len(advs) > 1 else 0.0,
            }
            mean_advantages.append(float(np.mean(advs)))
            print(f"dt={dt:.3f}  mean={np.mean(advs):.3f}x  std={np.std(advs, ddof=1) if len(advs) > 1 else 0.0:.3f}")

        fit = fit_scaling(delta_ts, mean_advantages)
        out["architectures"][arch_name] = {
            "raw": raw,
            "mean_advantages": mean_advantages,
            "fit": fit,
        }

    return out


def plot_results(results, outfile):
    arch_names = list(results["architectures"].keys())
    delta_ts = np.asarray(results["delta_ts"], dtype=float)
    fig, axes = plt.subplots(1, len(arch_names), figsize=(5 * len(arch_names), 4), squeeze=False)

    for ax, arch_name in zip(axes[0], arch_names):
        fit = results["architectures"][arch_name]["fit"]
        mean_advantages = np.asarray(results["architectures"][arch_name]["mean_advantages"], dtype=float)
        log_inv_dt2 = np.asarray(fit["log_inv_dt2"], dtype=float)
        log_adv = np.asarray(fit["log_adv"], dtype=float)

        ax.scatter(log_inv_dt2, log_adv, s=55, zorder=3)
        x_fit = np.linspace(log_inv_dt2.min(), log_inv_dt2.max(), 100)
        y_fit = fit["slope"] * x_fit + fit["intercept"]
        ax.plot(x_fit, y_fit, "r--", linewidth=2, label=f"slope={fit['slope']:.2f}±{fit['slope_err']:.2f}")
        ax.set_title(f"{arch_name}\n$R^2$={fit['r_squared']:.2f}, p$_{{slope=1}}$={fit['p_value_slope1']:.2e}")
        ax.set_xlabel(r"$\log_{10}(1/\Delta t^2)$")
        ax.set_ylabel(r"$\log_{10}(A_{\mathrm{transfer}})$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(outfile, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_results(results):
    figure_path = OUT_DIR / "scaling_law_architectures.png"
    plot_results(results, figure_path)
    results = dict(results)
    results["figure"] = str(figure_path.as_posix())
    json_path = OUT_DIR / "scaling_law_architectures.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results, json_path


def main():
    from experiment_multiseed import SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS[:3])
    parser.add_argument("--delta-ts", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2])
    parser.add_argument("--t-source", type=float, default=0.5)
    parser.add_argument("--pre-epochs", type=int, default=1500)
    parser.add_argument("--ft-epochs", type=int, default=300)
    args = parser.parse_args()

    print("=" * 72)
    print("CROSS-ARCHITECTURE SCALING-LAW TEST")
    print("=" * 72)
    results = run_scaling_architectures(
        seeds=args.seeds,
        delta_ts=args.delta_ts,
        t_source=args.t_source,
        pre_epochs=args.pre_epochs,
        ft_epochs=args.ft_epochs,
    )
    results, json_path = save_results(results)
    print(f"\nSaved: {json_path}")
    return results


if __name__ == "__main__":
    main()
