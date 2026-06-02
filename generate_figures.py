"""
generate_figures.py
===================
Generate figures for the paper from actual experimental data.

This module generates figures by:
1. First attempting to load data from experiment CSV outputs
2. Running experiments if cached data doesn't exist
3. Saving data provenance information with each figure
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import warnings

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)
MULTISEED_DIR = Path("experiments") / "multiseed"

# Cache for experiment results
_results_cache = {}


def heat_kernel_coeffs_2d(x, y, n):
    """Compute heat kernel coefficient: c_n = exp(-π n² y) cos(2π n x)."""
    return np.exp(-np.pi * n**2 * y) * np.cos(2 * np.pi * n * x)


def run_architecture_comparison():
    """Run architecture comparison experiment and return results."""
    print("  Running architecture comparison experiment...")
    
    # Import here to avoid circular dependencies
    from experiment_architecture_comparison import (
        SIREN, ReLU_MLP, FourierFeatureNet, 
        get_geometric_data, get_random_data, train_model
    )
    import torch
    import copy
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    t_source, t_target = 0.5, 0.55
    pre_epochs, ft_epochs = 1500, 300
    
    results = {'geometric': {}, 'random': {}}
    
    for arch_name, model_class in [
        ('SIREN', SIREN), 
        ('ReLU MLP', ReLU_MLP), 
        ('Fourier Features', FourierFeatureNet)
    ]:
        torch.manual_seed(42)
        np.random.seed(42)
        
        # Geometric targets
        model_base = model_class().to(DEVICE)
        x_s, y_s = get_geometric_data(t_source)
        train_model(model_base, x_s, y_s, epochs=pre_epochs)
        
        model_ft = copy.deepcopy(model_base)
        x_t, y_t = get_geometric_data(t_target)
        losses_ft = train_model(model_ft, x_t, y_t, epochs=ft_epochs, lr=1e-4)
        
        model_scratch = model_class().to(DEVICE)
        losses_scratch = train_model(model_scratch, x_t, y_t, epochs=ft_epochs, lr=1e-3)
        
        results['geometric'][arch_name] = losses_scratch[-1] / (losses_ft[-1] + 1e-10)
        
        # Random targets - use independent seeds
        torch.manual_seed(42)
        model_base_r = model_class().to(DEVICE)
        x_s_r, y_s_r = get_random_data(t_source, seed=42)
        train_model(model_base_r, x_s_r, y_s_r, epochs=pre_epochs)
        
        model_ft_r = copy.deepcopy(model_base_r)
        x_t_r, y_t_r = get_random_data(t_target, seed=10042)  # Independent seed
        losses_ft_r = train_model(model_ft_r, x_t_r, y_t_r, epochs=ft_epochs, lr=1e-4)
        
        model_scratch_r = model_class().to(DEVICE)
        losses_scratch_r = train_model(model_scratch_r, x_t_r, y_t_r, epochs=ft_epochs, lr=1e-3)
        
        results['random'][arch_name] = losses_scratch_r[-1] / (losses_ft_r[-1] + 1e-10)
    
    return results


def load_or_run_architecture_data():
    """Load cached results or run experiment."""
    cache_file = OUT_DIR / "data_architecture.json"
    
    if cache_file.exists():
        print("  Loading cached architecture data...")
        with open(cache_file, 'r') as f:
            data = json.load(f)
        if data.get('STALE'):
            print("  Cache is stale, re-running...")
        else:
            return data
    
    results = run_architecture_comparison()
    
    # Save cache with metadata
    data = {
        'geometric': results['geometric'],
        'random': results['random'],
        'provenance': {
            'source': 'experiment_architecture_comparison',
            't_source': 0.5,
            't_target': 0.55,
            'pre_epochs': 1500,
            'ft_epochs': 300,
            'seed': 42
        }
    }
    
    with open(cache_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    return data


def load_architecture_multiseed_data():
    """Load architecture multiseed results, or run the multiseed pipeline."""
    multiseed_file = MULTISEED_DIR / "architecture_multiseed.json"
    if multiseed_file.exists():
        with open(multiseed_file, "r") as f:
            return json.load(f)

    print("  Running multiseed architecture experiment...")
    from experiment_multiseed import run_architecture_multiseed

    return run_architecture_multiseed()


def run_scaling_law_experiment(quick=False):
    """Run scaling law experiment.
    
    Parameters
    ----------
    quick : bool
        If True, use fewer seeds and fewer delta_t points for faster execution
    """
    print(f"  Running scaling law experiment (quick={quick})...")
    
    from experiment_scaling_law import compute_transfer_advantage
    import torch
    import scipy.stats
    
    t_source = 0.5
    
    if quick:
        delta_ts = [0.02, 0.05, 0.1, 0.2]  # Fewer points
        seeds = [42]  # Single seed
        print("    (Quick mode: fewer points and single seed)")
    else:
        delta_ts = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
        seeds = [42, 7961, 15880]
    
    advantages = []
    for dt in delta_ts:
        advs = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            adv = compute_transfer_advantage(t_source, t_source + dt, 
                                              pre_epochs=1000 if quick else 1500,
                                              ft_epochs=200 if quick else 300)
            advs.append(adv)
        advantages.append(np.mean(advs))
        print(f"    dt={dt:.3f}: A={advantages[-1]:.1f}x")
    
    log_inv_dt2 = np.log10(1.0 / np.array(delta_ts)**2)
    log_adv = np.log10(advantages)
    
    slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(log_inv_dt2, log_adv)
    
    # Correct test: H₀ is slope=1, not slope=0
    n_pts = len(log_inv_dt2)
    from scipy.stats import t as t_dist
    t_stat_theory = (slope - 1.0) / std_err if std_err > 0 else float('inf')
    p_value_theory = 2.0 * t_dist.sf(abs(t_stat_theory), df=n_pts - 2)

    print(f"    Fitted slope: {slope:.3f} (expected: 1.0)")
    print(f"    R² = {r_value**2:.3f}")
    print(f"    p (H₀: slope=1) = {p_value_theory:.2e}")
    
    return {
        'delta_ts': delta_ts,
        'advantages': advantages,
        'slope': slope,
        'intercept': intercept,
        'r_squared': r_value**2,
        'p_value_slope0': p_value,
        'p_value_slope1': p_value_theory,
        'std_err': std_err
    }


def load_or_run_scaling_data(quick=False):
    """Load cached scaling law results or run experiment."""
    cache_file = OUT_DIR / "data_scaling.json"
    
    if cache_file.exists():
        print("  Loading cached scaling law data...")
        with open(cache_file, 'r') as f:
            data = json.load(f)
        if "p_value_slope1" in data:
            return data
        print("  Cached scaling data missing slope=1 test, re-running...")
    
    results = run_scaling_law_experiment(quick=quick)
    
    data = {
        **results,
        'provenance': {
            'source': 'experiment_scaling_law',
            'n_seeds': 1 if quick else 3,
            'description': 'A_transfer ~ 1/dt^2 scaling test',
            'quick_mode': quick
        }
    }
    
    with open(cache_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    return data


def run_2d_experiment():
    """Run 2D transfer experiment."""
    print("  Running 2D transfer experiment...")
    
    from experiment_2d_elliptic import (
        heat_kernel_coeffs_2d, SIREN, train_model
    )
    import torch
    import copy
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    def get_target_fn(tau_real, tau_imag):
        def target_fn(x):
            c = heat_kernel_coeffs_2d(tau_real, tau_imag)
            return c[0] * torch.cos(2*np.pi*x) + c[1] * torch.cos(4*np.pi*x) + c[2] * torch.cos(6*np.pi*x)
        return target_fn
    
    source = (0.0, 0.5)
    targets = [
        (0.1, 0.5, 'dx_only'),
        (0.0, 0.6, 'dy_only'),
        (0.1, 0.6, 'both'),
    ]
    
    # Train source model
    torch.manual_seed(42)
    model_source, _ = train_model(get_target_fn(*source), epochs=1500)
    
    results = {}
    for tx, ty, label in targets:
        target_fn = get_target_fn(tx, ty)
        
        # Transfer
        model_transfer = copy.deepcopy(model_source)
        _, losses_transfer = train_model(target_fn, model=model_transfer, epochs=300, lr=1e-4)
        
        # Scratch
        model_scratch, losses_scratch = train_model(target_fn, epochs=300, lr=1e-3)
        
        advantage = losses_scratch[-1] / (losses_transfer[-1] + 1e-10)
        results[label] = advantage
    
    return results


def load_or_run_2d_data():
    """Load cached 2D results or run experiment."""
    cache_file = OUT_DIR / "data_2d.json"
    
    if cache_file.exists():
        print("  Loading cached 2D data...")
        with open(cache_file, 'r') as f:
            data = json.load(f)
        # Skip stale caches
        if data.get('STALE') or data.get('dx_only') is None:
            print("  Cache is stale, re-running...")
        else:
            return data
    
    results = run_2d_experiment()
    
    data = {
        **results,
        'provenance': {
            'source': 'generate_figures.run_2d_experiment',
            'source_tau': [0.0, 0.5],
            'targets': {
                'dx_only': {'tau': [0.1, 0.5], 'advantage': results['dx_only']},
                'dy_only': {'tau': [0.0, 0.6], 'advantage': results['dy_only']},
                'both': {'tau': [0.1, 0.6], 'advantage': results['both']}
            },
            'note': 'Transfer uses copy.deepcopy of source model fine-tuned with lr=1e-4'
        }
    }
    
    with open(cache_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    return data


def load_2d_multiseed_data():
    """Load 2D multiseed geometric transfer results, or run the multiseed pipeline."""
    multiseed_file = MULTISEED_DIR / "2d_multiseed.json"
    if multiseed_file.exists():
        with open(multiseed_file, "r") as f:
            return json.load(f)

    print("  Running multiseed 2D experiment...")
    from experiment_multiseed import run_2d_multiseed

    return run_2d_multiseed()


def load_2d_random_multiseed_data():
    """Load 2D multiseed geometric-vs-random results, or run the multiseed pipeline."""
    multiseed_file = MULTISEED_DIR / "2d_random_multiseed.json"
    if multiseed_file.exists():
        with open(multiseed_file, "r") as f:
            return json.load(f)

    print("  Running multiseed 2D random-control experiment...")
    from experiment_multiseed import run_2d_random_multiseed

    return run_2d_random_multiseed()


def load_2d_architecture_multiseed_data():
    """Load the 2D all-architecture geometric-vs-random sweep."""
    multiseed_file = MULTISEED_DIR / "2d_architecture_multiseed.json"
    if multiseed_file.exists():
        with open(multiseed_file, "r") as f:
            return json.load(f)

    print("  Running multiseed 2D all-architecture experiment...")
    from experiment_multiseed import run_2d_architecture_multiseed

    return run_2d_architecture_multiseed()


def figure_2d_surface():
    """Figure: 2D surface Phi(x,y) -> (c1,c2,c3)."""
    print("Generating Figure: 2D surface...")
    
    x_vals = np.linspace(-0.5, 0.5, 50)
    y_vals = np.linspace(0.1, 2.0, 50)
    X, Y = np.meshgrid(x_vals, y_vals)
    
    C1 = heat_kernel_coeffs_2d(X, Y, 1)
    C2 = heat_kernel_coeffs_2d(X, Y, 2)
    C3 = heat_kernel_coeffs_2d(X, Y, 3)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(C1, C2, C3, facecolors=plt.cm.viridis(Y/Y.max()),
                          alpha=0.8, edgecolor='none')
    
    ax.set_xlabel('$c_1$', fontsize=12)
    ax.set_ylabel('$c_2$', fontsize=12)
    ax.set_zlabel('$c_3$', fontsize=12)
    ax.set_title('Surface: $\\Phi(x,y) \\mapsto (c_1, c_2, c_3)$', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig_2d_surface.png', dpi=150, bbox_inches='tight')
    
    # Save metadata
    metadata = {
        'figure': '2d_surface',
        'x_range': [-0.5, 0.5],
        'y_range': [0.1, 2.0],
        'grid_size': 50,
        'description': 'Heat kernel coefficient surface visualization'
    }
    with open(OUT_DIR / 'fig_2d_surface_meta.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Saved: {OUT_DIR / 'fig_2d_surface.png'}")
    plt.close()


def figure_architecture_comparison():
    """Figure: Architecture comparison from multiseed data."""
    print("Generating Figure: Architecture comparison...")
    
    data = load_architecture_multiseed_data()

    architectures = ['SIREN', 'ReLU MLP', 'Fourier Features']
    summary = data["summary"]
    geometric = [summary[a]["geometric"]["mean"] for a in architectures]
    random = [summary[a]["random"]["mean"] for a in architectures]
    geometric_yerr = np.array([
        [summary[a]["geometric"]["mean"] - summary[a]["geometric"]["ci95"][0] for a in architectures],
        [summary[a]["geometric"]["ci95"][1] - summary[a]["geometric"]["mean"] for a in architectures],
    ])
    random_yerr = np.array([
        [summary[a]["random"]["mean"] - summary[a]["random"]["ci95"][0] for a in architectures],
        [summary[a]["random"]["ci95"][1] - summary[a]["random"]["mean"] for a in architectures],
    ])

    x = np.arange(len(architectures))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)

    panels = [
        (axes[0], geometric, geometric_yerr, 'steelblue', 'Geometric transfer'),
        (axes[1], random, random_yerr, 'coral', 'Random-control transfer'),
    ]
    for ax, values, yerr, color, title in panels:
        bars = ax.bar(
            x,
            values,
            color=color,
            edgecolor='black',
            linewidth=1.2,
            yerr=yerr,
            capsize=5,
        )
        ax.set_title(title, fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(architectures, rotation=10)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, values):
            ax.annotate(
                f'{val:.1f}×',
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center',
                va='bottom',
                fontsize=10,
            )

    axes[0].set_ylabel('Transfer Advantage ($A_{transfer}$)', fontsize=12)
    axes[1].axhline(y=1.0, color='red', linestyle='--', alpha=0.6)
    axes[1].text(0.02, 1.02, '$A=1$', transform=axes[1].get_yaxis_transform(), fontsize=10)
    fig.suptitle('Architecture-Dependent Transfer Magnitude and Specificity (10 seeds)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig_architecture.png', dpi=150, bbox_inches='tight')
    
    # Save metadata
    metadata = {
        'figure': 'architecture_comparison',
        'data': data,
        'description': '10-seed architecture comparison with bootstrap 95% CIs for geometric and random-control transfer'
    }
    with open(OUT_DIR / 'fig_architecture_meta.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Saved: {OUT_DIR / 'fig_architecture.png'}")
    plt.close()


def figure_scaling_law(quick=False):
    """Figure: Scaling law test from actual data."""
    print("Generating Figure: Scaling law...")
    
    data = load_or_run_scaling_data(quick=quick)
    
    delta_ts = np.array(data['delta_ts'])
    advantages = np.array(data['advantages'])
    slope = data['slope']
    intercept = data['intercept']
    r_squared = data['r_squared']
    
    log_inv_dt2 = np.log10(1.0 / delta_ts**2)
    log_adv = np.log10(advantages)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Log-log plot
    ax1 = axes[0]
    ax1.scatter(log_inv_dt2, log_adv, s=100, color='steelblue', zorder=3, label='Data')
    
    x_fit = np.linspace(log_inv_dt2.min(), log_inv_dt2.max(), 100)
    y_fit = slope * x_fit + intercept
    ax1.plot(x_fit, y_fit, 'r--', linewidth=2, 
            label=f'Fit: slope={slope:.2f} (expected: 1.0)')
    
    # Theoretical line
    y_theory = 1.0 * x_fit + (log_adv[0] - 1.0 * log_inv_dt2[0])
    ax1.plot(x_fit, y_theory, 'g:', linewidth=2, alpha=0.7, label='Theory: slope=1.0')
    
    ax1.set_xlabel('$\\log_{10}(1/\\Delta t^2)$', fontsize=12)
    ax1.set_ylabel('$\\log_{10}(A_{transfer})$', fontsize=12)
    ax1.set_title('Scaling Law Test: $A \\sim 1/\\Delta t^2$ ?', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Raw data
    ax2 = axes[1]
    ax2.plot(delta_ts, advantages, 'o-', color='steelblue', 
            linewidth=2, markersize=8)
    ax2.set_xlabel('$\\Delta t$ (parameter distance)', fontsize=12)
    ax2.set_ylabel('Transfer Advantage $A_{transfer}$', fontsize=12)
    ax2.set_title(f'Transfer vs Distance ($R^2 = {r_squared:.2f}$)', fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    # Text box
    textstr = 'Theory predicts: $A \\propto 1/\\Delta t^2$\n'
    textstr += f'Fitted slope: {slope:.2f}\\n'
    textstr += f'$R^2 = {r_squared:.2f}$\\n'
    textstr += '$\\Rightarrow$ Theory FAILS'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig_scaling.png', dpi=150, bbox_inches='tight')
    
    # Save metadata
    metadata = {
        'figure': 'scaling_law',
        'data': data,
        'conclusion': 'Theory fails: slope deviates significantly from 1.0'
    }
    with open(OUT_DIR / 'fig_scaling_meta.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Saved: {OUT_DIR / 'fig_scaling.png'}")
    plt.close()


def figure_2d_transfer_collapse():
    """Figure: 1D vs two-parameter-family structured transfer comparison."""
    print("Generating Figure: 1D vs two-parameter-family transfer comparison...")

    arch_data = load_architecture_multiseed_data()
    try:
        data_2d_specificity = load_2d_random_multiseed_data()
        data_2d = {k: v["geometric"] for k, v in data_2d_specificity["summary"].items()}
        conclusion = (
            "2D geometric transfer remains substantial in the paired geometric-vs-random "
            "SIREN sweep; specificity is weak when matched against random controls."
        )
    except Exception:
        data_2d_geometric = load_2d_multiseed_data()
        data_2d = data_2d_geometric["summary"]
        conclusion = (
            "Corrected geometric 2D transfer remains substantial across 10 seeds; "
            "specificity requires separate random-control evaluation."
        )

    categories = ['1D\n(SIREN)', '1D\n(Fourier)', '2-param\n(x only)', '2-param\n(y only)', '2-param\n(both)']
    means = [
        arch_data['summary']['SIREN']['geometric']['mean'],
        arch_data['summary']['Fourier Features']['geometric']['mean'],
        data_2d['dx_only']['mean'],
        data_2d['dy_only']['mean'],
        data_2d['both']['mean'],
    ]
    cis = [
        arch_data['summary']['SIREN']['geometric']['ci95'],
        arch_data['summary']['Fourier Features']['geometric']['ci95'],
        data_2d['dx_only']['ci95'],
        data_2d['dy_only']['ci95'],
        data_2d['both']['ci95'],
    ]
    yerr = np.array([
        [m - ci[0] for m, ci in zip(means, cis)],
        [ci[1] - m for m, ci in zip(means, cis)],
    ])
    colors = ['steelblue', 'mediumseagreen', 'coral', 'coral', 'coral']

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        categories,
        means,
        color=colors,
        edgecolor='black',
        linewidth=1.5,
        yerr=yerr,
        capsize=5,
    )
    ax.set_ylabel('Transfer Advantage ($A_{transfer}$)', fontsize=12)
    ax.set_title('Structured Transfer in 1D and Two-Parameter Family (10 seeds)', fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='No advantage')
    ax.legend()

    for bar, val in zip(bars, means):
        height = bar.get_height()
        ax.annotate(
            f'{val:.1f}×',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha='center',
            va='bottom',
            fontsize=10,
        )
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig_2d_collapse.png', dpi=150, bbox_inches='tight')
    
    # Save metadata
    metadata = {
        'figure': '2d_transfer_comparison',
        'data_1d': {
            'SIREN': arch_data['summary']['SIREN']['geometric'],
            'Fourier': arch_data['summary']['Fourier Features']['geometric'],
        },
        'data_2d': data_2d,
        'conclusion': conclusion,
    }
    with open(OUT_DIR / 'fig_2d_collapse_meta.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Saved: {OUT_DIR / 'fig_2d_collapse.png'}")
    plt.close()


def figure_2d_specificity():
    """Figure: two-parameter-family structured-vs-random transfer comparison."""
    print("Generating Figure: two-parameter-family specificity comparison...")

    try:
        data = load_2d_architecture_multiseed_data()
        architectures = ["SIREN", "ReLU MLP", "Fourier Features"]
        title = "Two-Parameter 1D Family: Structured vs Random Transfer by Architecture (10 seeds)"
        description = "Two-parameter 1D family structured-vs-random transfer comparison with bootstrap 95% CIs"
        use_all_arch = True
    except Exception:
        data = load_2d_random_multiseed_data()
        architectures = ["SIREN"]
        title = "Two-Parameter 1D Family: Structured vs Random Transfer (SIREN, 10 seeds)"
        description = "Two-parameter 1D family structured-vs-random transfer comparison with bootstrap 95% CIs"
        use_all_arch = False

    directions = ["dx_only", "dy_only", "both"]
    labels = ["x only", "y only", "both"]
    width = 0.36
    fig, axes = plt.subplots(1, len(architectures), figsize=(5.2 * len(architectures), 5.5))
    if len(architectures) == 1:
        axes = [axes]

    for ax, arch_name in zip(axes, architectures):
        summary = data["summary"][arch_name] if use_all_arch else data["summary"]
        geometric = [summary[d]["geometric"]["mean"] for d in directions]
        random = [summary[d]["random"]["mean"] for d in directions]
        geometric_yerr = np.array([
            [summary[d]["geometric"]["mean"] - summary[d]["geometric"]["ci95"][0] for d in directions],
            [summary[d]["geometric"]["ci95"][1] - summary[d]["geometric"]["mean"] for d in directions],
        ])
        random_yerr = np.array([
            [summary[d]["random"]["mean"] - summary[d]["random"]["ci95"][0] for d in directions],
            [summary[d]["random"]["ci95"][1] - summary[d]["random"]["mean"] for d in directions],
        ])

        x = np.arange(len(directions))
        bars_geo = ax.bar(
            x - width / 2,
            geometric,
            width=width,
            color="steelblue",
            edgecolor="black",
            linewidth=1.2,
            yerr=geometric_yerr,
            capsize=5,
            label="Structured target",
        )
        bars_rnd = ax.bar(
            x + width / 2,
            random,
            width=width,
            color="coral",
            edgecolor="black",
            linewidth=1.2,
            yerr=random_yerr,
            capsize=5,
            label="Random control",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Transfer Advantage ($A_{transfer}$)", fontsize=12)
        ax.set_title(arch_name, fontsize=13)
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.6)

        for bars, values in ((bars_geo, geometric), (bars_rnd, random)):
            for bar, value in zip(bars, values):
                ax.annotate(
                    f"{value:.1f}×",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    handles, labels_for_legend = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_for_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(title, fontsize=15, y=1.05)

    plt.tight_layout(rect=(0, 0, 1, 0.86))
    plt.savefig(OUT_DIR / "fig_2d_specificity.png", dpi=150, bbox_inches="tight")

    metadata = {
        "figure": "2d_specificity",
        "data": data,
        "description": description,
    }
    with open(OUT_DIR / "fig_2d_specificity_meta.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Saved: {OUT_DIR / 'fig_2d_specificity.png'}")
    plt.close()


def generate_all_figures(use_cached=True, quick=False):
    """Generate all figures for the paper.
    
    Parameters
    ----------
    use_cached : bool
        If True, use cached data if available. If False, re-run all experiments.
    quick : bool
        If True, run experiments in quick mode (fewer epochs/seeds).
    """
    print("="*60)
    print("GENERATING PAPER FIGURES")
    print("="*60)
    print(f"Output: {OUT_DIR}")
    
    if not use_cached:
        # Clear cache
        for f in OUT_DIR.glob("data_*.json"):
            f.unlink()
        print("Cache cleared. Running all experiments...")
    
    if quick:
        print("QUICK MODE: Using fewer epochs and seeds for faster generation.")
    
    figure_2d_surface()
    figure_architecture_comparison()
    figure_scaling_law(quick=quick)
    figure_2d_transfer_collapse()
    figure_2d_specificity()
    
    print("\n" + "="*60)
    print("All figures generated!")
    print("Data provenance saved in 'figures/*_meta.json' files.")
    print("="*60)


if __name__ == "__main__":
    generate_all_figures()
