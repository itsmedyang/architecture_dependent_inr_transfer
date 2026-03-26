"""
experiment_cross_architecture_diagnostics.py
===========================================
Cross-architecture diagnostics for the 1D toy family.

This script extends the original SIREN-only diagnostics to all three
architectures used in the paper:

1. Activation-cloud participation ratio
2. Hessian spectral norm sharpness
3. CKA-based geometric-vs-random control under independent seeds

The goal is not to replace the published SIREN-only numbers, but to answer the
reviewer question of whether the "weak diagnostics" conclusion persists across
architectures.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import numpy as np
import scipy.stats
import torch
from sklearn.decomposition import PCA

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from experiment_architecture_comparison import (
    DEVICE,
    FourierFeatureNet,
    ReLU_MLP,
    SIREN,
    get_geometric_data,
    get_random_data,
    train_model,
)
from experiment_rescue import compute_hessian_spectral_norm

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path("experiments") / f"cross_arch_diagnostics_{TIMESTAMP}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARCHITECTURES = [
    ("SIREN", lambda: SIREN().to(DEVICE)),
    ("ReLU MLP", lambda: ReLU_MLP().to(DEVICE)),
    ("Fourier Features", lambda: FourierFeatureNet().to(DEVICE)),
]


def set_all_seeds(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_penultimate(model, x):
    """Return penultimate activations for all architecture classes."""
    with torch.no_grad():
        if isinstance(model, FourierFeatureNet):
            proj = x @ model.B.to(x.device)
            h = torch.cat(
                [torch.sin(2.0 * math.pi * proj), torch.cos(2.0 * math.pi * proj)],
                dim=-1,
            )
            layers = list(model.net.children())[:-1]
        else:
            h = x
            layers = list(model.net)[:-1]
        for layer in layers:
            h = layer(h)
        return h.cpu().numpy()


def _pr_stats_from_cloud(reps):
    reps = np.asarray(reps, dtype=np.float64)
    pca = PCA().fit(reps)
    ev = pca.explained_variance_ratio_
    ev = ev[ev > 1e-15]
    if ev.size == 0:
        return {"pr": 0.0, "dim90": 0}
    dim90 = int(np.searchsorted(np.cumsum(ev), 0.9) + 1)
    pr = float(1.0 / np.sum(ev**2))
    return {"pr": pr, "dim90": dim90}


def run_participation_ratio(base_seed=42, t_values=None, n_spatial=500, epochs=1500):
    t_values = np.linspace(0.1, 1.5, 20) if t_values is None else np.asarray(t_values, dtype=float)
    x_fixed = torch.linspace(-1, 1, n_spatial).unsqueeze(1).to(DEVICE)

    results = {}
    for arch_name, make_model in ARCHITECTURES:
        print(f"\n[PR] {arch_name}")
        results[arch_name] = {}
        for target_kind in ("geometric", "random"):
            reps_all = []
            reps_mean = []
            for idx, t in enumerate(t_values):
                seed = base_seed + idx * 7919
                set_all_seeds(seed)
                model = make_model()
                if target_kind == "geometric":
                    x, y = get_geometric_data(float(t))
                else:
                    x, y = get_random_data(float(t), seed=seed)
                train_model(model, x, y, epochs=epochs, lr=1e-3)
                reps = extract_penultimate(model, x_fixed)
                reps_all.append(reps)
                reps_mean.append(reps.mean(axis=0))

            cloud_stats = _pr_stats_from_cloud(np.concatenate(reps_all, axis=0))
            manifold_stats = _pr_stats_from_cloud(np.asarray(reps_mean))
            results[arch_name][target_kind] = {
                "activation_cloud_pr": cloud_stats["pr"],
                "activation_cloud_dim90": cloud_stats["dim90"],
                "t_manifold_pr": manifold_stats["pr"],
                "t_manifold_dim90": manifold_stats["dim90"],
            }
    return {
        "t_values": [float(t) for t in t_values],
        "n_spatial": int(n_spatial),
        "epochs": int(epochs),
        "results": results,
    }


def run_sharpness(base_seed=42, n_seeds=5, t=0.5, epochs=1500):
    seeds = [base_seed + i * 7919 for i in range(n_seeds)]
    out = {}
    for arch_name, make_model in ARCHITECTURES:
        print(f"\n[Sharpness] {arch_name}")
        geo_vals, rnd_vals = [], []
        for seed in seeds:
            set_all_seeds(seed)
            model_geo = make_model()
            x_g, y_g = get_geometric_data(t)
            train_model(model_geo, x_g, y_g, epochs=epochs, lr=1e-3)
            geo_vals.append(compute_hessian_spectral_norm(model_geo, x_g, y_g, n_iter=30))

            set_all_seeds(seed)
            model_rnd = make_model()
            x_r, y_r = get_random_data(t, seed=seed)
            train_model(model_rnd, x_r, y_r, epochs=epochs, lr=1e-3)
            rnd_vals.append(compute_hessian_spectral_norm(model_rnd, x_r, y_r, n_iter=30))

        geo_arr = np.asarray(geo_vals, dtype=float)
        rnd_arr = np.asarray(rnd_vals, dtype=float)
        p_val = float(scipy.stats.ttest_ind(geo_arr, rnd_arr, alternative="less").pvalue)
        out[arch_name] = {
            "seeds": [int(s) for s in seeds],
            "geometric_values": [float(v) for v in geo_arr],
            "random_values": [float(v) for v in rnd_arr],
            "sharp_geo": float(geo_arr.mean()),
            "sharp_rand": float(rnd_arr.mean()),
            "sharp_geo_se": float(geo_arr.std(ddof=1) / np.sqrt(len(geo_arr))),
            "sharp_rand_se": float(rnd_arr.std(ddof=1) / np.sqrt(len(rnd_arr))),
            "p_val": p_val,
        }
    return {"t": float(t), "epochs": int(epochs), "results": out}


def cka_similarity(H_i, H_j):
    k = H_i.shape[0]
    center = np.eye(k) - np.ones((k, k)) / k
    Hi = center @ H_i
    Hj = center @ H_j
    num = np.linalg.norm(Hi.T @ Hj, "fro") ** 2
    denom = np.linalg.norm(Hi.T @ Hi, "fro") * np.linalg.norm(Hj.T @ Hj, "fro")
    return float(num / (denom + 1e-30))


def cka_distance(model_i, model_j, x_probe):
    Hi = extract_penultimate(model_i, x_probe)
    Hj = extract_penultimate(model_j, x_probe)
    return 1.0 - cka_similarity(Hi, Hj)


def upper_tri(D):
    return D[np.triu_indices(D.shape[0], k=1)]


def mantel_test(D_model, D_param, n_perm=1000):
    vm = upper_tri(D_model)
    vp = upper_tri(D_param)
    if np.std(vm) < 1e-30 or np.std(vp) < 1e-30:
        return {"rho": 0.0, "p_value": 1.0}
    rho_obs, _ = scipy.stats.spearmanr(vm, vp)
    count = 0
    n = D_model.shape[0]
    for _ in range(n_perm):
        perm = np.random.permutation(n)
        r, _ = scipy.stats.spearmanr(vm, upper_tri(D_param[np.ix_(perm, perm)]))
        if r >= rho_obs:
            count += 1
    return {"rho": float(rho_obs), "p_value": float((count + 1) / (n_perm + 1))}


def triplet_accuracy(t_values, D, tol=1e-8):
    n = len(t_values)
    correct = total = 0
    t_values = np.asarray(t_values, dtype=float)
    for i in range(n):
        for j in range(n):
            for k in range(j + 1, n):
                if i == j or i == k:
                    continue
                dt = abs(np.log(t_values[i] / t_values[j])) - abs(np.log(t_values[i] / t_values[k]))
                dd = D[i, j] - D[i, k]
                if abs(dt) < tol or abs(dd) < tol:
                    continue
                if (dt > 0) == (dd > 0):
                    correct += 1
                total += 1
    return float(correct / max(total, 1))


def run_cka_suite(base_seed=42, t_grid=None, epochs=1500, n_perm=1000):
    t_grid = np.linspace(0.05, 2.0, 15) if t_grid is None else np.asarray(t_grid, dtype=float)
    x_probe = torch.linspace(-1, 1, 500).unsqueeze(1).to(DEVICE)

    conditions = [
        ("geometric_indep", "geometric", "independent"),
        ("random_indep", "random", "independent"),
        ("geometric_shared", "geometric", "shared"),
    ]

    out = {}
    for arch_name, make_model in ARCHITECTURES:
        print(f"\n[CKA] {arch_name}")
        out[arch_name] = {}
        for condition_name, target_kind, seed_mode in conditions:
            models = []
            for idx, t in enumerate(t_grid):
                init_seed = base_seed if seed_mode == "shared" else base_seed + idx * 7919
                set_all_seeds(init_seed)
                model = make_model()
                if target_kind == "geometric":
                    x, y = get_geometric_data(float(t))
                else:
                    x, y = get_random_data(float(t), seed=init_seed)
                train_model(model, x, y, epochs=epochs, lr=1e-3)
                models.append(model)

            n = len(models)
            D_cka = np.zeros((n, n), dtype=float)
            D_param = np.zeros((n, n), dtype=float)
            for i in range(n):
                for j in range(i + 1, n):
                    D_cka[i, j] = D_cka[j, i] = cka_distance(models[i], models[j], x_probe)
                    D_param[i, j] = D_param[j, i] = abs(np.log(float(t_grid[i]) / float(t_grid[j])))

            mt = mantel_test(D_cka, D_param, n_perm=n_perm)
            out[arch_name][condition_name] = {
                "rho": mt["rho"],
                "p": mt["p_value"],
                "triplet": triplet_accuracy(t_grid, D_cka),
            }
    return {"t_grid": [float(t) for t in t_grid], "epochs": int(epochs), "results": out}


def plot_cka_results(cka_results, outfile):
    arch_names = list(cka_results["results"].keys())
    conditions = ["geometric_indep", "random_indep", "geometric_shared"]
    x = np.arange(len(arch_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for idx, condition in enumerate(conditions):
        vals = [cka_results["results"][arch][condition]["rho"] for arch in arch_names]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=condition.replace("_", " "))

    ax.set_xticks(x)
    ax.set_xticklabels(arch_names)
    ax.set_ylabel("Spearman rho vs log-parameter distance")
    ax.set_title("Cross-architecture CKA critical control")
    ax.axhline(0.0, color="k", linewidth=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def main(base_seed=42, sharpness_seeds=5, pr_epochs=1500, sharpness_epochs=1500, cka_epochs=1500):
    print("=" * 72)
    print("CROSS-ARCHITECTURE DIAGNOSTICS")
    print("=" * 72)
    print(f"Device: {DEVICE}")
    print(f"Output: {OUT_DIR}")
    t0 = time.time()

    pr_results = run_participation_ratio(base_seed=base_seed, epochs=pr_epochs)
    sharpness_results = run_sharpness(base_seed=base_seed, n_seeds=sharpness_seeds, epochs=sharpness_epochs)
    cka_results = run_cka_suite(base_seed=base_seed, epochs=cka_epochs)
    plot_cka_results(cka_results, OUT_DIR / "cka_summary.png")

    elapsed = (time.time() - t0) / 60.0
    results = {
        "device": DEVICE,
        "base_seed": int(base_seed),
        "sharpness_n_seeds": int(sharpness_seeds),
        "participation_ratio": pr_results,
        "sharpness": sharpness_results,
        "cka": cka_results,
        "runtime_minutes": float(elapsed),
        "files": {
            "results_json": str((OUT_DIR / "results.json").as_posix()),
            "cka_plot": str((OUT_DIR / "cka_summary.png").as_posix()),
        },
        "provenance": {
            "source": "experiment_cross_architecture_diagnostics.main",
            "description": "Cross-architecture PR, sharpness, and CKA diagnostics for the 1D toy family",
        },
    }
    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_DIR / 'results.json'}")
    return results


if __name__ == "__main__":
    main()
