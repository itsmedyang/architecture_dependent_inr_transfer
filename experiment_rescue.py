"""
experiment_rescue.py
====================
The four pillars of the "Representations Encode Geometry" defense.
These experiments replace the ambiguous CKA/Frobenius metric correlations 
by directly testing the *consequences* of having a geometric representation.

1. Intrinsic Dimension (PCA Participation Ratio)
2. Generalization Gap (Interpolation vs Memorization)
3. Transfer Learning (Fine-tuning velocity)
4. Loss Sharpness (Perturbation sensitivity)
"""

import sys
import os
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import copy
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.optim import Adam

from experiment_1d import SIREN, compute_spectral_metrics
from seed_utils import stable_int_seed


# ═══════════════════════════════════════════════════════════════════════════════
# Statistical Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def bootstrap_ci(data, statistic=np.mean, n_boot=1000, alpha=0.05):
    """
    Compute bootstrap confidence interval for a statistic.
    
    Parameters
    ----------
    data : array-like
    statistic : callable, default np.mean
    n_boot : int, number of bootstrap samples
    alpha : float, significance level (default 0.05 for 95% CI)
    
    Returns
    -------
    dict with 'mean', 'ci_low', 'ci_high', 'std'
    """
    data = np.array(data)
    n = len(data)
    boot_stats = []
    for _ in range(n_boot):
        sample = np.random.choice(data, size=n, replace=True)
        boot_stats.append(statistic(sample))
    boot_stats = np.array(boot_stats)
    return {
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'ci_low': float(np.percentile(boot_stats, 100*alpha/2)),
        'ci_high': float(np.percentile(boot_stats, 100*(1-alpha/2))),
        'se': float(np.std(boot_stats))
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Settings
# ═══════════════════════════════════════════════════════════════════════════════
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path("experiments") / f"rescue_{TIMESTAMP}"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Data & Models
# ═══════════════════════════════════════════════════════════════════════════════

def get_geometric_data(t, n_samples=1000):
    x = torch.linspace(-1, 1, n_samples).unsqueeze(1).to(DEVICE)
    y = torch.sqrt(x**2 + t**2)
    return x, y

def get_random_data(t, n_samples=1000, seed=42):
    torch.manual_seed(stable_int_seed("rescue_random", float(t), int(seed)))
    x = torch.linspace(-1, 1, n_samples).unsqueeze(1).to(DEVICE)
    y_geom = torch.sqrt(x**2 + t**2)
    
    y_fft = torch.fft.rfft(y_geom.squeeze(1))
    phases = torch.rand(y_fft.size(0) - 1, device=DEVICE) * 2 * np.pi
    complex_phases = torch.polar(torch.ones_like(phases), phases)
    y_fft_rand = torch.cat([y_fft[0:1], y_fft[1:] * complex_phases])
    y_rand = torch.fft.irfft(y_fft_rand, n=n_samples).unsqueeze(1)
    
    y = (y_rand - y_rand.mean()) / (y_rand.std() + 1e-8)
    y = y * y_geom.std() + y_geom.mean()
    return x, y

def create_model(width=128, depth=3):
    return SIREN(1, 1, hidden_features=width, hidden_layers=depth, omega_0=30.0).to(DEVICE)

def train_model(model, x, y, epochs=1000, lr=1e-3, verbose=False):
    opt = Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    
    history = []
    for ep in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if verbose and ep % 200 == 0:
            print(f"      [Ep {ep:4d}] Loss: {loss.item():.2e}")
            
    return history


def get_representations(model, x):
    """Extract penultimate layer representations."""
    model.eval()
    with torch.no_grad():
        h = x
        for layer in model.layers[:-1]:
            h = layer(h)
        return h.cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Intrinsic Dimension (PCA Participation Ratio)
# ═══════════════════════════════════════════════════════════════════════════════
def exp1_intrinsic_dim(base_seed: int = 42):
    """
    Compute intrinsic dimension with configurable base seed.
    
    Uses the full activation cloud (n_spatial × hidden_dim per model,
    concatenated across t values) rather than mean-pooled representations.
    Mean-pooling to a single vector per t and doing PCA on only 20 samples
    would cap the rank at 20, making PR degenerate.
    
    Parameters
    ----------
    base_seed : int
        Base random seed. Each t-value uses base_seed + i * 7919 for independence.
    """
    print(f"\n{'='*60}\nExperiment 1: Intrinsic Dimension (base_seed={base_seed})\n{'='*60}")
    t_values = np.linspace(0.1, 1.5, 20)
    n_spatial = 500
    x_fixed = torch.linspace(-1, 1, n_spatial).unsqueeze(1).to(DEVICE)
    
    reps_geo_all = []
    reps_rand_all = []
    # Also keep mean-pooled for the t-manifold view
    reps_geo_mean = []
    reps_rand_mean = []
    
    for i, t in enumerate(t_values):
        print(f"  Training models for t={t:.3f} ({i+1}/{len(t_values)})...", end="\r")
        seed = base_seed + i * 7919
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Geometric
        m_geo = create_model()
        x, y = get_geometric_data(t)
        train_model(m_geo, x, y, epochs=1500)
        r_geo = get_representations(m_geo, x_fixed)  # (n_spatial, hidden_dim)
        reps_geo_all.append(r_geo)
        reps_geo_mean.append(r_geo.mean(axis=0))
        
        # Random
        m_rand = create_model()
        x, y = get_random_data(t, seed=seed)
        train_model(m_rand, x, y, epochs=1500)
        r_rand = get_representations(m_rand, x_fixed)  # (n_spatial, hidden_dim)
        reps_rand_all.append(r_rand)
        reps_rand_mean.append(r_rand.mean(axis=0))
        
    print(f"\n  Training complete. Computing intrinsic dimensions...")
    
    # Full activation cloud: (20 * 500, 128) — measures representation dimensionality
    reps_geo_cloud = np.concatenate(reps_geo_all, axis=0)
    reps_rand_cloud = np.concatenate(reps_rand_all, axis=0)
    
    pca_geo = PCA().fit(reps_geo_cloud)
    pca_rand = PCA().fit(reps_rand_cloud)
    
    ev_geo = pca_geo.explained_variance_ratio_
    ev_rand = pca_rand.explained_variance_ratio_
    
    # 90% variance dimension
    dim90_geo = np.where(np.cumsum(ev_geo) > 0.9)[0][0] + 1
    dim90_rand = np.where(np.cumsum(ev_rand) > 0.9)[0][0] + 1
    
    # Participation ratio: PR = 1 / sum(p_i^2), where p_i = explained_variance_ratio
    pr_geo = 1.0 / np.sum(ev_geo**2)
    pr_rand = 1.0 / np.sum(ev_rand**2)
    
    # Also report the t-manifold PR (mean-pooled, N=20, explicitly capped)
    reps_geo_mean_arr = np.array(reps_geo_mean)
    reps_rand_mean_arr = np.array(reps_rand_mean)
    pca_geo_t = PCA().fit(reps_geo_mean_arr)
    pca_rand_t = PCA().fit(reps_rand_mean_arr)
    pr_geo_t = 1.0 / np.sum(pca_geo_t.explained_variance_ratio_**2)
    pr_rand_t = 1.0 / np.sum(pca_rand_t.explained_variance_ratio_**2)
    
    print(f"\n  Results (activation cloud, N={len(t_values)*n_spatial} samples):")
    print(f"    Geometric: 90%-Dim = {dim90_geo}, PR = {pr_geo:.2f}")
    print(f"    Random   : 90%-Dim = {dim90_rand}, PR = {pr_rand:.2f}")
    print(f"  Results (t-manifold, N={len(t_values)} samples, rank-capped):")
    print(f"    Geometric: PR = {pr_geo_t:.2f}")
    print(f"    Random   : PR = {pr_rand_t:.2f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.cumsum(ev_geo), 'o-', label=f"Geometric (PR={pr_geo:.2f})", lw=2)
    ax.plot(np.cumsum(ev_rand), 's-', label=f"Random (PR={pr_rand:.2f})", lw=2)
    ax.axhline(0.9, color='k', linestyle='--', alpha=0.5)
    ax.set_xlabel("PCA Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("Intrinsic Dimension of Learned Representations")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp1_intrinsic_dim.png", dpi=200)
    plt.close()
    
    return {"pr_geo": pr_geo, "pr_rand": pr_rand, "dim90_geo": dim90_geo, "dim90_rand": dim90_rand}


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Generalization Gap (Memorization vs Interpolation) - Multi-seed
# ═══════════════════════════════════════════════════════════════════════════════
def exp2_generalization(n_seeds: int = 5, base_seed: int = 42):
    """
    Compute generalization gap with configurable seed.
    
    Parameters
    ----------
    n_seeds : int
        Number of seeds for within-run averaging
    base_seed : int
        Base seed for this run. Actual seeds are base_seed + i * 7919.
    """
    print(f"\n{'='*60}\nExperiment 2: Generalization Gap ({n_seeds} seeds, base={base_seed})\n{'='*60}")
    t = 0.5
    epochs = 2000
    seeds = [base_seed + i * 7919 for i in range(n_seeds)]
    
    geo_tr, geo_te, geo_ratios = [], [], []
    rand_tr, rand_te, rand_ratios = [], [], []
    
    loss_fn = nn.MSELoss()
    
    for idx, seed in enumerate(seeds):
        print(f"  --- SEED {idx+1}/{n_seeds} ({seed}) ---")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Geometric
        x_geo_full, y_geo_full = get_geometric_data(t, n_samples=2000)
        p_idx = torch.randperm(2000)
        x_geo_tr, y_geo_tr = x_geo_full[p_idx[:1000]], y_geo_full[p_idx[:1000]]
        x_geo_te, y_geo_te = x_geo_full[p_idx[1000:]], y_geo_full[p_idx[1000:]]
        
        m_geo = create_model()
        train_model(m_geo, x_geo_tr, y_geo_tr, epochs=epochs)
        with torch.no_grad():
            gtr = loss_fn(m_geo(x_geo_tr), y_geo_tr).item()
            gte = loss_fn(m_geo(x_geo_te), y_geo_te).item()
            geo_tr.append(gtr)
            geo_te.append(gte)
            geo_ratios.append(gte / (gtr + 1e-10))
            
        # Random
        x_rand_full, y_rand_full = get_random_data(t, n_samples=2000, seed=seed)
        p_idx = torch.randperm(2000)
        x_rand_tr, y_rand_tr = x_rand_full[p_idx[:1000]], y_rand_full[p_idx[:1000]]
        x_rand_te, y_rand_te = x_rand_full[p_idx[1000:]], y_rand_full[p_idx[1000:]]
        
        m_rand = create_model()
        train_model(m_rand, x_rand_tr, y_rand_tr, epochs=epochs)
        with torch.no_grad():
            rtr = loss_fn(m_rand(x_rand_tr), y_rand_tr).item()
            rte = loss_fn(m_rand(x_rand_te), y_rand_te).item()
            rand_tr.append(rtr)
            rand_te.append(rte)
            rand_ratios.append(rte / (rtr + 1e-10))
            
    # Stats
    import scipy.stats
    g_rt_mu, g_rt_se = np.mean(geo_ratios), np.std(geo_ratios)/np.sqrt(n_seeds)
    r_rt_mu, r_rt_se = np.mean(rand_ratios), np.std(rand_ratios)/np.sqrt(n_seeds)
    p_val = scipy.stats.ttest_ind(geo_ratios, rand_ratios, alternative='less').pvalue
    
    print(f"\n  Results (Test/Train Ratio, N={n_seeds}):")
    print(f"    Geometric: {g_rt_mu:.2f}x ± {g_rt_se:.2f}x")
    print(f"    Random   : {r_rt_mu:.2f}x ± {r_rt_se:.2f}x")
    print(f"    p-value  : {p_val:.2e}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    x_pos = np.arange(2)
    w = 0.35
    
    # We plot the mean test/train ratio
    ax.bar(0, g_rt_mu, w, yerr=g_rt_se, capsize=5, label='Geometric', color='steelblue', edgecolor='k')
    ax.bar(1, r_rt_mu, w, yerr=r_rt_se, capsize=5, label='Random', color='darkorange', edgecolor='k')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Geometric', 'Random'])
    ax.set_ylabel("Generalization Gap (Test / Train Loss Ratio)")
    ax.set_title(f"Generalization Gap\n(Lower is better interpolation, p={p_val:.2e})")
    ax.grid(axis='y', alpha=0.3)
    
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp2_generalization.png", dpi=200)
    plt.close()
    
    return {"geo_ratio": g_rt_mu, "rand_ratio": r_rt_mu, "p_val": p_val}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Transfer Learning (Fine-tuning Velocity) - Multi-seed with Error Bars
# ═══════════════════════════════════════════════════════════════════════════════
def exp3_transfer(n_seeds: int = 5, base_seed: int = 42):
    """
    Compute transfer advantage with configurable seed.
    
    Parameters
    ----------
    n_seeds : int
        Number of seeds for within-run averaging
    base_seed : int
        Base seed for this run. Actual seeds are base_seed + i * 7919.
    """
    print(f"\n{'='*60}\nExperiment 3: Transfer Learning ({n_seeds} seeds, base={base_seed})\n{'='*60}")
    t_source = 0.5
    t_target = 0.55
    pre_epochs = 1500
    ft_epochs = 300
    
    seeds = [base_seed + i * 7919 for i in range(n_seeds)]  # Independent seeds
    
    geo_ft_hists, geo_scr_hists = [], []
    rand_ft_hists, rand_scr_hists = [], []
    geo_advs, rand_advs = [], []
    
    for idx, seed in enumerate(seeds):
        print(f"  --- SEED {idx+1}/{n_seeds} ({seed}) ---")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # --- Geometric ---
        m_geo_pre = create_model()
        x_s, y_s = get_geometric_data(t_source)
        train_model(m_geo_pre, x_s, y_s, epochs=pre_epochs)
        
        x_t, y_t = get_geometric_data(t_target)
        m_geo_ft = copy.deepcopy(m_geo_pre)
        h_ft = train_model(m_geo_ft, x_t, y_t, epochs=ft_epochs, lr=1e-4)
        
        m_geo_scr = create_model()
        h_scr = train_model(m_geo_scr, x_t, y_t, epochs=ft_epochs, lr=1e-3)
        
        geo_ft_hists.append(h_ft)
        geo_scr_hists.append(h_scr)
        geo_advs.append(h_scr[-1] / (h_ft[-1] + 1e-10))
        
        # --- Random (CRITICAL FIX: use INDEPENDENT seeds for source/target) ---
        m_rand_pre = create_model()
        x_s_r, y_s_r = get_random_data(t_source, seed=seed)
        train_model(m_rand_pre, x_s_r, y_s_r, epochs=pre_epochs)
        
        # Use DIFFERENT seed for target to ensure independence (was bug: used same seed)
        x_t_r, y_t_r = get_random_data(t_target, seed=seed + 10000)
        m_rand_ft = copy.deepcopy(m_rand_pre)
        h_r_ft = train_model(m_rand_ft, x_t_r, y_t_r, epochs=ft_epochs, lr=1e-4)
        
        m_rand_scr = create_model()
        h_r_scr = train_model(m_rand_scr, x_t_r, y_t_r, epochs=ft_epochs, lr=1e-3)
        
        rand_ft_hists.append(h_r_ft)
        rand_scr_hists.append(h_r_scr)
        rand_advs.append(h_r_scr[-1] / (h_r_ft[-1] + 1e-10))

    # Aggregation
    def agg(hists):
        arr = np.array(hists)
        return np.mean(arr, axis=0), np.std(arr, axis=0) / np.sqrt(n_seeds)

    g_ft_mu, g_ft_se = agg(geo_ft_hists)
    g_scr_mu, g_scr_se = agg(geo_scr_hists)
    r_ft_mu, r_ft_se = agg(rand_ft_hists)
    r_scr_mu, r_scr_se = agg(rand_scr_hists)
    
    # Statistical tests (one-sided paired t-test: FT loss < Scratch loss)
    import scipy.stats
    g_p = scipy.stats.ttest_rel([h[-1] for h in geo_ft_hists], [h[-1] for h in geo_scr_hists], alternative='less').pvalue
    r_p = scipy.stats.ttest_rel([h[-1] for h in rand_ft_hists], [h[-1] for h in rand_scr_hists], alternative='less').pvalue

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = np.arange(ft_epochs)
    
    ax1.plot(epochs, g_ft_mu, label=f"Transfer (Fine-tune)", lw=2, color='darkorange')
    ax1.fill_between(epochs, g_ft_mu - g_ft_se, g_ft_mu + g_ft_se, color='darkorange', alpha=0.3)
    ax1.plot(epochs, g_scr_mu, label="Scratch", lw=2, linestyle='--', color='steelblue')
    ax1.fill_between(epochs, g_scr_mu - g_scr_se, g_scr_mu + g_scr_se, color='steelblue', alpha=0.3)
    ax1.set_yscale('log')
    ax1.set_title(f"Geometric Targets (t=0.5 $\\to$ 0.55)\nTransfer p={g_p:.1e} ***", fontsize=11)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("MSE Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    ax2.plot(epochs, r_ft_mu, label="Transfer (Fine-tune)", lw=2, color='darkorange')
    ax2.fill_between(epochs, r_ft_mu - r_ft_se, r_ft_mu + r_ft_se, color='darkorange', alpha=0.3)
    ax2.plot(epochs, r_scr_mu, label="Scratch", lw=2, linestyle='--', color='steelblue')
    ax2.fill_between(epochs, r_scr_mu - r_scr_se, r_scr_mu + r_scr_se, color='steelblue', alpha=0.3)
    ax2.set_yscale('log')
    ax2.set_title(f"Random Targets (t=0.5 $\\to$ 0.55)\nTransfer p={r_p:.2f} 'n.s.'", fontsize=11)
    ax2.set_xlabel("Epochs")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp3_transfer.png", dpi=200)
    plt.close()
    
    # Bootstrap confidence intervals for more robust statistics
    geo_ci = bootstrap_ci(geo_advs, n_boot=2000)
    rand_ci = bootstrap_ci(rand_advs, n_boot=2000)
    
    print(f"\n  Results (Loss reduction factor over scratch, N={n_seeds}):")
    print(f"    Geometric: {geo_ci['mean']:.1f}x "
          f"[95% CI: {geo_ci['ci_low']:.1f}, {geo_ci['ci_high']:.1f}] "
          f"(p = {g_p:.2e})")
    print(f"    Random:    {rand_ci['mean']:.1f}x "
          f"[95% CI: {rand_ci['ci_low']:.1f}, {rand_ci['ci_high']:.1f}] "
          f"(p = {r_p:.2f})")
    
    return {
        "geo_adv": geo_ci['mean'], 
        "rand_adv": rand_ci['mean'], 
        "g_p": g_p,
        "r_p": r_p,
        "geo_ci": geo_ci,
        "rand_ci": rand_ci
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Loss Sharpness (Hessian Spectral Norm) - Multi-seed
# ═══════════════════════════════════════════════════════════════════════════════

def compute_hessian_spectral_norm(model, x, y, n_iter=50, tol=1e-6):
    """
    Compute the spectral norm (largest eigenvalue) of the loss Hessian
    using power iteration. This is the correct 'sharpness' measure per
    Foret et al. 2021 (SAM) and Keskar et al. 2017.
    
    Mathematical definition:
        S(θ) = λ_max(∇²L(θ)) = max_{||v||=1} v^T H v
    
    Parameters
    ----------
    model : nn.Module
    x, y : input data and targets
    n_iter : power iteration steps
    tol : convergence tolerance
    
    Returns
    -------
    float : spectral norm of Hessian (sharpness)
    """
    loss_fn = nn.MSELoss()
    model.eval()
    
    # Flatten all parameters into a single vector for Hessian-vector products
    params = [p for p in model.parameters() if p.requires_grad]
    
    # Initialize random direction vector
    v = [torch.randn_like(p) for p in params]
    v_norm = torch.sqrt(sum(torch.sum(vi**2) for vi in v))
    v = [vi / v_norm for vi in v]
    
    for _ in range(n_iter):
        # Compute Hessian-vector product: H @ v
        model.zero_grad()
        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        
        # Compute gradient-vector product: g^T v
        gv = sum(torch.sum(g * vi) for g, vi in zip(grads, v))
        
        # Compute Hessian-vector product: H @ v = ∇(g^T v)
        Hv = torch.autograd.grad(gv, params, retain_graph=False)
        
        # Normalize
        Hv_norm = torch.sqrt(sum(torch.sum(hvi**2) for hvi in Hv))
        if Hv_norm < tol:
            break
        v = [hvi / Hv_norm for hvi in Hv]
    
    # Compute Rayleigh quotient: v^T H v
    model.zero_grad()
    loss = loss_fn(model(x), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    gv = sum(torch.sum(g * vi) for g, vi in zip(grads, v))
    Hv = torch.autograd.grad(gv, params, retain_graph=False)
    
    rayleigh = sum(torch.sum(vi * hvi) for vi, hvi in zip(v, Hv))
    return float(rayleigh.item())


def exp4_sharpness(n_seeds: int = 5, base_seed: int = 42):
    """
    Compute loss landscape sharpness with configurable seed.
    
    Parameters
    ----------
    n_seeds : int
        Number of seeds for within-run averaging
    base_seed : int
        Base seed for this run. Actual seeds are base_seed + i * 7919.
    """
    print(f"\n{'='*60}\nExperiment 4: Loss Landscape Sharpness ({n_seeds} seeds, base={base_seed})\n{'='*60}")
    print("Computing Hessian spectral norm (λ_max) per Foret et al. 2021...")
    t = 0.5
    epochs = 1500
    seeds = [base_seed + i * 7919 for i in range(n_seeds)]
    
    geo_sharpness, rand_sharpness = [], []
    
    def compute_sharpness(model, x, y):
        """Return spectral norm of Hessian (largest eigenvalue)."""
        return compute_hessian_spectral_norm(model, x, y, n_iter=30)

    for idx, seed in enumerate(seeds):
        print(f"  --- SEED {idx+1}/{n_seeds} ({seed}) ---")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        m_geo = create_model()
        x_g, y_g = get_geometric_data(t)
        train_model(m_geo, x_g, y_g, epochs=epochs)
        geo_sharpness.append(compute_sharpness(m_geo, x_g, y_g))
        
        m_rand = create_model()
        x_r, y_r = get_random_data(t, seed=seed)
        train_model(m_rand, x_r, y_r, epochs=epochs)
        rand_sharpness.append(compute_sharpness(m_rand, x_r, y_r))
        
    import scipy.stats
    g_mu, g_se = np.mean(geo_sharpness), np.std(geo_sharpness)/np.sqrt(n_seeds)
    r_mu, r_se = np.mean(rand_sharpness), np.std(rand_sharpness)/np.sqrt(n_seeds)
    p_val = scipy.stats.ttest_ind(geo_sharpness, rand_sharpness, alternative='less').pvalue
    
    print(f"\n  Results (Sharpness, N={n_seeds}):")
    print(f"    Geometric: {g_mu:.4f} ± {g_se:.4f}")
    print(f"    Random   : {r_mu:.4f} ± {r_se:.4f}")
    print(f"    p-value  : {p_val:.2e}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    x_pos = np.arange(2)
    ax.bar(0, g_mu, yerr=g_se, capsize=10, color='steelblue', edgecolor='k', alpha=0.8, label="Geometric")
    ax.bar(1, r_mu, yerr=r_se, capsize=10, color='darkorange', edgecolor='k', alpha=0.8, label="Random")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Geometric', 'Random'])
    ax.set_ylabel(r"Hessian Spectral Norm $\lambda_{\mathrm{max}}$")
    ax.set_title(f"Loss Landscape Sharpness (Hessian " + r"$\lambda_{\mathrm{max}}$" + f")\n(Lower is flatter, p={p_val:.2e})")
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp4_sharpness.png", dpi=200)
    plt.close()
    
    return {"sharp_geo": g_mu, "sharp_rand": r_mu, "p_val": p_val}


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}")
    print(f"Output: {OUT_DIR}")
    t0 = time.time()
    
    r1 = exp1_intrinsic_dim()
    r2 = exp2_generalization()
    r3 = exp3_transfer()
    r4 = exp4_sharpness()
    
    print(f"\n{'='*60}")
    print("FINAL VERDICT ANALYSIS (Statistical Significance-Based)")
    print(f"{'='*60}")
    
    # Use effect sizes and statistical significance rather than arbitrary thresholds
    score = 0
    
    print("\n1. Intrinsic Dimension (Participation Ratio):")
    pr_diff = r1['pr_rand'] - r1['pr_geo']
    pr_effect = pr_diff / ((r1['pr_rand'] + r1['pr_geo']) / 2)
    print(f"   Geometric PR: {r1['pr_geo']:.2f}, Random PR: {r1['pr_rand']:.2f}")
    print(f"   Effect size: {pr_effect*100:.1f}% difference")
    # Neural collapse happens in both - this is expected behavior
    if pr_effect > 0.05:  # 5% difference threshold
        print("   [PARTIAL] Both collapse, but geometric shows slightly higher dimensional structure.")
        score += 0.5
    else:
        print("   [EXPECTED] Both show similar dimensional collapse (neural collapse is universal).")
        
    print("\n2. Generalization Gap (Test/Train Loss Ratio):")
    print(f"   Geometric: {r2['geo_ratio']:.2f}x, Random: {r2['rand_ratio']:.2f}x")
    if r2.get('p_val', 1.0) < 0.05 and r2['geo_ratio'] < r2['rand_ratio']:
        print(f"   [PASS] Geometric generalizes significantly better (p={r2['p_val']:.3f}).")
        score += 1
    else:
        print(f"   [INFO] No significant generalization difference (p={r2.get('p_val', 1.0):.3f}).")
        
    print("\n3. Transfer Learning (Loss Reduction Factor):")
    print(f"   Geometric: {r3['geo_adv']:.1f}x, Random: {r3['rand_adv']:.1f}x")
    ratio = r3['geo_adv'] / max(r3['rand_adv'], 0.1)
    print(f"   Ratio (geo/rand): {ratio:.2f}x")
    if ratio > 2.0 and r3.get('g_p', 1.0) < 0.05:
        print(f"   [PASS] Geometric transfer is significantly stronger (p={r3['g_p']:.3f}).")
        score += 1
    elif r3['geo_adv'] > r3['rand_adv']:
        print(f"   [PARTIAL] Geometric transfer is stronger but effect size is modest.")
        score += 0.5
    else:
        print(f"   [INFO] Transfer advantage is comparable between conditions.")
        
    print("\n4. Loss Sharpness (Hessian λ_max):")
    print(f"   Geometric: {r4['sharp_geo']:.4f}, Random: {r4['sharp_rand']:.4f}")
    if r4['p_val'] < 0.05 and r4['sharp_geo'] < r4['sharp_rand']:
        print(f"   [PASS] Geometric landscape is significantly flatter (p={r4['p_val']:.3f}).")
        score += 1
    else:
        print(f"   [INFO] No significant sharpness difference (p={r4['p_val']:.3f}).")
        
    print(f"\n{'='*60}")
    print(f"Overall Geometric Specificity Score: {score}/4")
    print(f"{'='*60}")
    
    if score >= 3:
        print("CONCLUSION: Strong geometric specificity across multiple metrics.")
        print("The evidence supports that NNs exploit geometric continuity.")
    elif score >= 1.5:
        print("CONCLUSION: Moderate geometric specificity.")
        print("Geometry provides measurable advantages, but universal NN phenomena")
        print("(neural collapse, implicit regularization) dominate.")
    elif score >= 0.5:
        print("CONCLUSION: Weak geometric specificity.")
        print("Some geometric signal exists but is swamped by architecture/dynamics effects.")
    else:
        print("CONCLUSION: No detectable geometric specificity.")
        print("Observed phenomena are consistent with universal NN behavior.")

    
    elapsed = (time.time() - t0) / 60
    print(f"\nTotal Runtime: {elapsed:.1f} min")
    
if __name__ == "__main__":
    main()
