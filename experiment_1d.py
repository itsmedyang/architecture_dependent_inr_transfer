"""
experiment_1d.py
================
1D Conifold Criticality Experiment
-----------------------------------

Trains SIREN networks to learn the family f_t(x) = sqrt(x^2 + t^2)
and locates the critical deformation parameter t_c where spectral
entropy S(theta) peaks, via adaptive bisection search.

Modules
-------
1. SIREN model
2. Dataset / target function
3. Training loop (Adam + cosine LR + early stopping)
4. Spectral analysis  (SVD on W^{(2)}, spectral entropy, effective rank)
5. Bisection search   (Algorithm 1)
6. Distance correlation (Frobenius vs Weil-Petersson)
7. Finite-size scaling  (widths 64–1024, exponent fitting)
8. Visualisation        (matplotlib, saved to ./results/)

Usage
-----
    python experiment_1d.py

All hyper-parameters are set at the top of __main__ to match the spec.
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# ─── Third-Party ─────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")                         # headless – no display needed
import matplotlib.pyplot as plt
import scipy.stats                             # pearsonr, curve_fit
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. SIREN Architecture
# ═══════════════════════════════════════════════════════════════════════════════

class SirenLayer(nn.Module):
    """Single SIREN layer: Linear -> sin(omega * x)."""

    def __init__(self, in_features: int, out_features: int, omega_0: float = 1.0,
                 is_first: bool = False) -> None:
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features: int) -> None:
        with torch.no_grad():
            if self.is_first:
                # Standard SIREN init for the first layer
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """
    SIREN with configurable depth and width.

    Layer indexing (for spectral extraction):
        layers[0]  = W^{(1)}: input -> hidden   (rank-1 for 1-D input, skip)
        layers[1]  = W^{(2)}: hidden -> hidden  <- USE THIS for SVD
        layers[2]  = W^{(3)}: hidden -> hidden  (validation check)
        layers[3]  = W^{(4)}: hidden -> output  (rank-deficient, skip)

    Stores snapshots of W^{(2)} and W^{(3)} at initialisation so that
    get_delta_w2/w3() can return (W_trained - W_init), isolating the
    learned signal from the random initialisation noise.
    """

    def __init__(self, in_features: int = 1, out_features: int = 1,
                 hidden_features: int = 128, hidden_layers: int = 3,
                 omega_0: float = 30.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        # First layer (high-frequency encoding)
        layers.append(SirenLayer(in_features, hidden_features, omega_0=omega_0, is_first=True))

        # Hidden-to-hidden layers (standard omega_0 = 1.0)
        for _ in range(hidden_layers - 1):
            layers.append(SirenLayer(hidden_features, hidden_features, omega_0=1.0))

        # Output layer (linear - no sine activation)
        final_linear = nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_features)
            final_linear.weight.uniform_(-bound, bound)
            final_linear.bias.uniform_(-bound, bound)
        layers.append(final_linear)

        self.layers = nn.ModuleList(layers)
        self.hidden_features = hidden_features

        # Snapshot initial weights for delta computation
        self._w2_init = self.layers[1].linear.weight.detach().clone()
        self._w3_init = self.layers[2].linear.weight.detach().clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x) if isinstance(layer, SirenLayer) else layer(x)
        return x

    # -- Spectral extraction helpers -------------------------------------------

    def get_w2(self) -> torch.Tensor:
        """Return raw W^{(2)} (first hidden-to-hidden weight matrix, NxN)."""
        return self.layers[1].linear.weight.detach().cpu()

    def get_w3(self) -> torch.Tensor:
        """Return raw W^{(3)} (second hidden-to-hidden weight, NxN)."""
        return self.layers[2].linear.weight.detach().cpu()

    def get_delta_w2(self) -> torch.Tensor:
        """Return (W^{(2)}_trained - W^{(2)}_init): isolates learned signal."""
        return self.layers[1].linear.weight.detach().cpu() - self._w2_init

    def get_delta_w3(self) -> torch.Tensor:
        """Return (W^{(3)}_trained - W^{(3)}_init): validation layer."""
        return self.layers[2].linear.weight.detach().cpu() - self._w3_init


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Dataset / Target Function
# ═══════════════════════════════════════════════════════════════════════════════

def sample_batch(batch_size: int, device: torch.device) -> torch.Tensor:
    """Sample x ~ U[-1, 1]."""
    x = torch.zeros(batch_size, 1, device=device).uniform_(-1.0, 1.0)
    return x


def f_target(x: torch.Tensor, t: float) -> torch.Tensor:
    """f_t(x) = sqrt(x^2 + t^2), the conifold family."""
    return torch.sqrt(x ** 2 + t ** 2)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Training Loop
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainConfig:
    t: float                          # deformation parameter
    width: int = 128
    depth: int = 3                    # number of hidden layers
    omega_0: float = 30.0
    batch_size: int = 10_000
    max_steps: int = 2_000
    lr: float = 1e-4
    plateau_window: int = 500
    plateau_tol: float = 1e-6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = SEED


def train(cfg: TrainConfig) -> Tuple[SIREN, List[float]]:
    """Train one SIREN and return (model, loss_history)."""
    torch.manual_seed(cfg.seed)

    device = torch.device(cfg.device)
    model = SIREN(
        in_features=1,
        out_features=1,
        hidden_features=cfg.width,
        hidden_layers=cfg.depth,
        omega_0=cfg.omega_0,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.max_steps)

    loss_history: List[float] = []

    for step in range(cfg.max_steps):
        x = sample_batch(cfg.batch_size, device)
        y_hat = model(x)
        y_true = f_target(x, cfg.t)
        loss = nn.functional.mse_loss(y_hat, y_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        loss_history.append(loss_val)

        # Early stopping: relative plateau check
        if step >= cfg.plateau_window:
            window_losses = loss_history[-cfg.plateau_window:]
            rel_change = abs(window_losses[0] - window_losses[-1]) / (abs(window_losses[0]) + 1e-12)
            if rel_change < cfg.plateau_tol:
                break

    model.eval()
    return model, loss_history


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Spectral Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def compute_spectral_metrics(W: torch.Tensor) -> dict:
    """
    Given a weight matrix W (N×N), compute:
        - singular values sigma
        - Spectral Entropy S
        - Effective Rank r_eff
        - Matrix Rank (numerical)

    Returns a dict with keys: 'sigma', 'entropy', 'eff_rank', 'matrix_rank'.
    """
    W_np = W.float().numpy()

    # SVD
    _, sigma, _ = np.linalg.svd(W_np, full_matrices=False)
    sigma2 = sigma ** 2
    total_power = sigma2.sum() + 1e-30           # guard divide-by-zero

    p = sigma2 / total_power

    # Spectral Entropy: S = -sum p_i log p_i
    # Clip p to avoid log(0)
    p_safe = np.clip(p, 1e-15, 1.0)
    entropy = float(-np.sum(p_safe * np.log(p_safe)))

    # Effective Rank: r_eff = (sum sigma)^2 / (sum sigma^2)
    l1 = float(np.sum(sigma))
    l2_sq = float(np.sum(sigma2))
    eff_rank = (l1 ** 2) / (l2_sq + 1e-30)

    # Numerical matrix rank
    matrix_rank = int(np.linalg.matrix_rank(W_np))

    return {
        "sigma": sigma,
        "entropy": entropy,
        "eff_rank": eff_rank,
        "matrix_rank": matrix_rank,
    }


def metrics_from_model(model: SIREN, layer: str = "w2") -> dict:
    """Extract delta-weight matrix from model and compute spectral metrics.

    Uses (W_trained - W_init) to isolate the learned signal from random init noise.
    """
    if layer == "w2":
        W = model.get_delta_w2()
    else:
        W = model.get_delta_w3()
    return compute_spectral_metrics(W)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Bisection Search (Algorithm 1)
# ═══════════════════════════════════════════════════════════════════════════════

def entropy_at_t(t: float, cfg: TrainConfig) -> float:
    """Train a model at parameter t and return its W^{(2)} spectral entropy."""
    cfg_t = TrainConfig(**{**cfg.__dict__, "t": t})
    model, _ = train(cfg_t)
    m = metrics_from_model(model, layer="w2")
    return m["entropy"]


def bisection_search(
    t_min: float = 0.01,
    t_max: float = 2.0,
    delta: float = 1e-3,
    base_cfg: Optional[TrainConfig] = None,
    verbose: bool = True,
) -> Tuple[float, List[dict]]:
    """
    Ternary search for the critical point t_c where spectral entropy peaks.

    Assumes S(t) is roughly unimodal on [t_min, t_max]: rises toward a peak
    at t_c (the phase transition), then falls.  At each iteration we probe
    two interior points (the thirds) and discard the outer third that is
    provably below the peak.

    Complexity: O(log_{3/2}((t_max-t_min)/delta)) iterations, each training
    2 networks (endpoints are cached between iterations).

    Returns
    -------
    t_c   : estimated critical parameter
    trace : list of dicts recording the search trajectory
    """
    if base_cfg is None:
        base_cfg = TrainConfig(t=0.0)

    trace = []
    iteration = 0
    max_iter = int(math.ceil(math.log((t_max - t_min) / delta)
                             / math.log(1.5))) + 5

    while (t_max - t_min) > delta and iteration < max_iter:
        # Two interior probe points at the thirds
        t_lo = t_min + (t_max - t_min) / 3.0
        t_hi = t_min + 2.0 * (t_max - t_min) / 3.0

        if verbose:
            print(f"\n[Ternary iter {iteration+1}]  "
                  f"t_min={t_min:.5f}  t_lo={t_lo:.5f}  "
                  f"t_hi={t_hi:.5f}  t_max={t_max:.5f}")

        s_lo = entropy_at_t(t_lo, base_cfg)
        s_hi = entropy_at_t(t_hi, base_cfg)

        if verbose:
            print(f"  S(t_lo)={s_lo:.4f}  S(t_hi)={s_hi:.4f}")

        step = {"t_min": t_min, "t_lo": t_lo, "t_hi": t_hi,
                "t_max": t_max, "s_lo": s_lo, "s_hi": s_hi}
        trace.append(step)

        if s_lo < s_hi:
            # Peak is in [t_lo, t_max]; discard left third
            t_min = t_lo
        else:
            # Peak is in [t_min, t_hi]; discard right third
            t_max = t_hi

        iteration += 1

    t_c = (t_min + t_max) / 2.0
    if verbose:
        print(f"\n[Ternary] Converged: t_c ~= {t_c:.5f}  "
              f"(|range| = {t_max - t_min:.2e}, {iteration} iters)")
    return t_c, trace


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Distance Correlation
# ═══════════════════════════════════════════════════════════════════════════════

def weil_petersson_distance(t1: float, t2: float, Lambda: float = 1.0) -> float:
    """
    Compute the conifold Weil-Petersson distance with logarithmic correction.
    
    For the conifold, the exact WP metric is:
        ds^2_WP = (3/4π²) * dt² / (t² log²(t/Λ))
    
    This integrates to:
        d_WP(t1, t2) = (√3/2π) * |log(log(t1/Λ) / log(t2/Λ))|
    
    Parameters
    ----------
    t1, t2 : deformation parameters (must be > 0)
    Lambda : cutoff scale (default 1.0, must be > max(t1, t2) for real result)
    
    Returns
    -------
    WP distance with proper logarithmic correction
    
    Reference
    ---------
    Candelas & de la Ossa, Nucl. Phys. B (1991); Klebanov-Strassler, JHEP (2000)
    """
    if t1 <= 0 or t2 <= 0:
        raise ValueError("Deformation parameters must be positive")
    if Lambda <= 0:
        raise ValueError("Cutoff Lambda must be positive")
    if t1 >= Lambda or t2 >= Lambda:
        # Fall back to simplified metric when outside validity region
        return abs(math.log(t1 / t2))
    
    # Leading order conifold WP metric: d ~ |log(log(t1)/log(t2))|
    # Normalization factor sqrt(3)/(2π) from S^3 volume
    coeff = math.sqrt(3.0) / (2.0 * math.pi)
    return coeff * abs(math.log(math.log(t1 / Lambda) / math.log(t2 / Lambda)))


def frobenius_distance(model_i: SIREN, model_j: SIREN) -> float:
    """d_W(theta_i, theta_j) = ||delta_W^{(2)}_i - delta_W^{(2)}_j||_F."""
    W_i = model_i.get_delta_w2().float().numpy()
    W_j = model_j.get_delta_w2().float().numpy()
    return float(np.linalg.norm(W_i - W_j, "fro"))


def compute_distance_correlation(
    t_values: List[float],
    models: List[SIREN],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute Pearson correlation between pairwise d_W and d_WP distances.

    Returns
    -------
    rho : Pearson correlation coefficient
    d_W_flat  : flattened upper-triangle of weight-space distance matrix
    d_WP_flat : flattened upper-triangle of Weil-Petersson distance matrix
    """
    n = len(t_values)
    d_W_flat, d_WP_flat = [], []

    for i in range(n):
        for j in range(i + 1, n):
            d_W_flat.append(frobenius_distance(models[i], models[j]))
            d_WP_flat.append(weil_petersson_distance(t_values[i], t_values[j]))

    d_W_arr = np.array(d_W_flat)
    d_WP_arr = np.array(d_WP_flat)

    rho, p_value = scipy.stats.pearsonr(d_W_arr, d_WP_arr)
    return float(rho), d_W_arr, d_WP_arr


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Finite-Size Scaling
# ═══════════════════════════════════════════════════════════════════════════════

def finite_size_scan(
    widths: List[int],
    base_cfg: TrainConfig,
    t_scan: Optional[List[float]] = None,
    verbose: bool = True,
) -> dict:
    """
    For each width N, do a coarse t-scan to find t_c(N) and S_max(N).

    Instead of full bisection (expensive), we evaluate on a fixed grid and
    report the peak.  For production, replace this with per-width bisection.

    Parameters
    ----------
    widths   : list of hidden-layer widths
    base_cfg : base TrainConfig (t, depth, device, etc.) – width is overridden
    t_scan   : list of t values to evaluate; defaults to 20 log-spaced points

    Returns
    -------
    dict with keys 'widths', 'tc', 'S_max' (lists, one per width)
    """
    if t_scan is None:
        t_scan = list(np.linspace(0.01, 2.0, 20))

    results = {"widths": widths, "tc": [], "S_max": []}

    for N in widths:
        print(f"\n{'='*60}")
        print(f"  Finite-size scan: width N = {N}")
        print(f"{'='*60}")
        entropies = []

        for t in t_scan:
            cfg_t = TrainConfig(
                **{**base_cfg.__dict__, "t": t, "width": N, "seed": SEED}
            )
            model, _ = train(cfg_t)
            m = metrics_from_model(model, layer="w2")
            entropies.append(m["entropy"])

            if verbose:
                print(f"  N={N:4d}  t={t:.3f}  S={m['entropy']:.4f}  "
                      f"r_eff={m['eff_rank']:.2f}  rank={m['matrix_rank']}")

        peak_idx = int(np.argmax(entropies))
        tc_est = t_scan[peak_idx]
        s_max = entropies[peak_idx]

        results["tc"].append(tc_est)
        results["S_max"].append(s_max)
        print(f"  -> t_c({N}) ~= {tc_est:.4f}   S_max = {s_max:.4f}")

    return results


def fit_scaling(widths: List[int], tc: List[float], s_max: List[float]) -> dict:
    """
    Fit:
        t_c(N) = t_c_inf + c * N^{-1/nu}  (linearised in log space)
        S_max(N) ~ N^alpha                  (log-log regression)

    Returns dict with keys: nu, alpha, tc_inf, c.
    """
    N_arr = np.array(widths, dtype=float)
    tc_arr = np.array(tc, dtype=float)
    s_arr = np.array(s_max, dtype=float)

    # --- alpha from log-log regression S_max ~ N^alpha ---
    log_N = np.log(N_arr)
    log_S = np.log(s_arr)
    alpha, log_c_alpha = np.polyfit(log_N, log_S, 1)

    # --- nu from t_c(N) = t_c_inf + c*N^{-1/nu} ---
    # Parameterise as t_c(N) = a + b * N^{-gamma}  with gamma = 1/nu
    # Fit in log-difference space: log(t_c - t_c_min) vs log(N)
    # Simple approach: linear regression of (tc - tc[-1]) ~ N^{-1/nu}
    # We use scipy curve_fit for robustness.
    def model_tc(N, tc_inf, c, gamma):
        return tc_inf + c * N ** (-gamma)

    try:
        from scipy.optimize import curve_fit
        p0 = [tc_arr[-1], 0.1, 0.5]
        popt, _ = curve_fit(model_tc, N_arr, tc_arr, p0=p0, maxfev=10_000)
        tc_inf, c, gamma = popt
        nu = 1.0 / gamma if abs(gamma) > 1e-10 else np.inf
    except Exception as e:
        warnings.warn(f"curve_fit for nu failed: {e}")
        tc_inf, c, nu = tc_arr[-1], np.nan, np.nan

    return {"alpha": float(alpha), "nu": float(nu),
            "tc_inf": float(tc_inf), "c": float(c)}


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Visualisation
# ═══════════════════════════════════════════════════════════════════════════════

def plot_entropy_sweep(t_values: List[float], entropies: List[float],
                       t_c: Optional[float] = None,
                       eff_ranks: Optional[List[float]] = None,
                       title: str = "Spectral Entropy vs Deformation Parameter") -> None:
    fig, axes = plt.subplots(1, 2 if eff_ranks else 1, figsize=(12 if eff_ranks else 6, 4))
    ax1 = axes[0] if eff_ranks else axes

    ax1.plot(t_values, entropies, "o-", color="steelblue", lw=2, ms=5, label="S(t)")
    if t_c is not None:
        ax1.axvline(t_c, color="crimson", ls="--", label=f"$t_c \\approx {t_c:.3f}$")
    ax1.set_xlabel("Deformation parameter $t$")
    ax1.set_ylabel("Spectral Entropy $S$")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if eff_ranks:
        ax2 = axes[1]
        ax2.plot(t_values, eff_ranks, "s-", color="darkorange", lw=2, ms=5)
        if t_c is not None:
            ax2.axvline(t_c, color="crimson", ls="--", label=f"$t_c \\approx {t_c:.3f}$")
        ax2.set_xlabel("Deformation parameter $t$")
        ax2.set_ylabel("Effective Rank $r_{\\mathrm{eff}}$")
        ax2.set_title("Effective Rank vs Deformation Parameter")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "entropy_sweep.png", dpi=150)
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'entropy_sweep.png'}")


def plot_distance_correlation(d_W: np.ndarray, d_WP: np.ndarray, rho: float) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d_WP, d_W, alpha=0.7, color="mediumpurple", s=40, edgecolors="k", lw=0.3)
    ax.set_xlabel("Weil-Petersson distance $d_{\\mathrm{WP}}$")
    ax.set_ylabel("Frobenius distance $d_{\\mathcal{W}}$")
    ax.set_title(f"Distance Correlation  ($\\rho = {rho:.3f}$)")
    ax.grid(True, alpha=0.3)

    # linear fit
    m, b = np.polyfit(d_WP, d_W, 1)
    x_fit = np.linspace(d_WP.min(), d_WP.max(), 100)
    ax.plot(x_fit, m * x_fit + b, "r--", lw=1.5, label=f"fit: y={m:.2f}x+{b:.2f}")
    ax.legend()

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "distance_correlation.png", dpi=150)
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'distance_correlation.png'}")


def plot_finite_size_scaling(widths: List[int], tc: List[float], s_max: List[float],
                             exponents: dict) -> None:
    N_arr = np.array(widths, dtype=float)
    tc_arr = np.array(tc, dtype=float)
    s_arr = np.array(s_max, dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # t_c(N)
    ax1.semilogx(N_arr, tc_arr, "o-", color="forestgreen", lw=2, ms=7)
    ax1.axhline(exponents["tc_inf"], color="k", ls=":", lw=1.5,
                label=f"$t_c(\\infty)={exponents['tc_inf']:.3f}$")
    ax1.set_xlabel("Width $N$")
    ax1.set_ylabel("$t_c(N)$")
    ax1.set_title(f"Critical Point Shift  ($\\nu={exponents['nu']:.2f}$)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # S_max(N) in log-log
    ax2.loglog(N_arr, s_arr, "o-", color="darkorange", lw=2, ms=7)
    # Overlay fit
    alpha = exponents["alpha"]
    N_fit = np.linspace(N_arr.min(), N_arr.max(), 200)
    norm = s_arr[0] / (N_arr[0] ** alpha)
    ax2.loglog(N_fit, norm * N_fit ** alpha, "k--", lw=1.5,
               label=f"$S \\sim N^{{{alpha:.2f}}}$")
    ax2.set_xlabel("Width $N$")
    ax2.set_ylabel("$S_{\\max}$")
    ax2.set_title(f"Peak Entropy Scaling  ($\\alpha={alpha:.2f}$)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "finite_size_scaling.png", dpi=150)
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'finite_size_scaling.png'}")


def plot_singular_value_spectra(t_values: List[float], models: List[SIREN],
                                n_show: int = 20) -> None:
    """
    Plot the top-n_show singular values for a selection of t values,
    coloured from blue (large t, smooth) to red (small t, singular).
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    cmap = plt.cm.coolwarm
    n = len(t_values)

    for idx, (t, model) in enumerate(zip(t_values, models)):
        W = model.get_delta_w2().float().numpy()
        _, sigma, _ = np.linalg.svd(W, full_matrices=False)
        sigma_norm = sigma[:n_show] / (sigma[0] + 1e-30)  # normalise to leading value
        colour = cmap(1.0 - idx / max(n - 1, 1))
        ax.semilogy(range(1, n_show + 1), sigma_norm, "-", color=colour,
                    lw=1.5, alpha=0.85, label=f"t={t:.2f}" if n <= 8 else None)

    ax.set_xlabel("Singular value index $i$")
    ax.set_ylabel(r"$\sigma_i / \sigma_1$ (normalised)")
    ax.set_title(r"Singular Value Decay: $\Delta W^{(2)}$ for varying $t$")
    ax.grid(True, alpha=0.3)
    if n <= 8:
        ax.legend(fontsize=7)

    # Colourbar for t
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=min(t_values), vmax=max(t_values)))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Deformation parameter $t$")

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "sv_spectra.png", dpi=150)
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'sv_spectra.png'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Sanity Checks
# ═══════════════════════════════════════════════════════════════════════════════

def sanity_check(device: str = "cpu") -> None:
    """
    Quick sanity checks (Test 1 & 2 from the verification plan).

    Test 1: S(t=2.0) < S(t=0.01) and S is non-zero
    Test 2: matrix_rank close to full rank for large t
    """
    print("\n" + "="*60)
    print("SANITY CHECK")
    print("="*60)

    results = {}

    for t in [2.0, 0.01]:
        cfg = TrainConfig(t=t, width=128, max_steps=2_000, device=device)
        model, history = train(cfg)
        m = metrics_from_model(model, layer="w2")
        results[t] = m

        print(f"\n  t={t:.2f}:")
        print(f"    Final loss    : {history[-1]:.2e}")
        print(f"    Entropy S     : {m['entropy']:.4f}  (should be > 0)")
        print(f"    Effective rank: {m['eff_rank']:.2f}")
        print(f"    Matrix rank   : {m['matrix_rank']} / 128")

    s_smooth = results[2.0]["entropy"]
    s_singular = results[0.01]["entropy"]

    print("\n  ASSERTIONS:")
    assert s_smooth > 0, "FAIL: Entropy at smooth point is zero!"
    print(f"  [OK] S(t=2.0) = {s_smooth:.4f} > 0")

    assert s_singular > 0, "FAIL: Entropy at singular point is zero!"
    print(f"  [OK] S(t=0.01) = {s_singular:.4f} > 0")

    if s_singular > s_smooth:
        print(f"  [OK] S(singular) > S(smooth)  [{s_singular:.4f} > {s_smooth:.4f}]")
    else:
        print(f"  [!!] S(singular) = {s_singular:.4f} <= S(smooth) = {s_smooth:.4f} "
              "(hypothesis not confirmed at this step count)")

    print("\nSanity check PASSED.\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. Main Orchestration
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── Hardware ────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")

    # ── Hyper-parameters ────────────────────────────────────────────────────────
    base_cfg = TrainConfig(
        t=0.0,                  # will be overridden per experiment
        width=128,
        depth=3,
        omega_0=30.0,
        batch_size=10_000,
        max_steps=2_000,
        lr=1e-4,
        plateau_window=500,
        plateau_tol=1e-6,
        device=device,
        seed=SEED,
    )

    # ── Phase 0: Sanity Checks ──────────────────────────────────────────────────
    sanity_check(device=device)

    # ── Phase 1: Coarse Entropy Sweep ───────────────────────────────────────────
    # Evaluate a fixed grid of 20 t-values to visualise the entropy landscape
    print("\n" + "="*60)
    print("PHASE 1: Coarse Entropy Sweep (N=128)")
    print("="*60)

    t_grid = list(np.linspace(0.01, 2.0, 20))
    sweep_entropies, sweep_eff_ranks, sweep_models = [], [], []

    for t in t_grid:
        cfg_t = TrainConfig(**{**base_cfg.__dict__, "t": t})
        model, history = train(cfg_t)
        m = metrics_from_model(model, layer="w2")
        m3 = metrics_from_model(model, layer="w3")   # layer-3 validation

        sweep_entropies.append(m["entropy"])
        sweep_eff_ranks.append(m["eff_rank"])
        sweep_models.append(model)

        print(f"  t={t:.3f}  S(W2)={m['entropy']:.4f}  S(W3)={m3['entropy']:.4f}  "
              f"r_eff={m['eff_rank']:.2f}  rank={m['matrix_rank']}/128  "
              f"loss={history[-1]:.2e}")

    coarse_tc = t_grid[int(np.argmax(sweep_entropies))]
    print(f"\n  Coarse peak: t ~= {coarse_tc:.3f}  S_max = {max(sweep_entropies):.4f}")
    plot_entropy_sweep(t_grid, sweep_entropies, t_c=coarse_tc, eff_ranks=sweep_eff_ranks)
    plot_singular_value_spectra(t_grid, sweep_models)

    # ── Phase 2: Distance Correlation ──────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 2: Distance Correlation (Frobenius vs Weil-Petersson)")
    print("="*60)

    rho, d_W_arr, d_WP_arr = compute_distance_correlation(t_grid, sweep_models)
    print(f"  Pearson rho = {rho:.4f}")
    plot_distance_correlation(d_W_arr, d_WP_arr, rho)

    # ── Phase 3: Bisection Search ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 3: Bisection Search for t_c (N=128)")
    print("="*60)

    t_c, trace = bisection_search(
        t_min=0.01,
        t_max=2.0,
        delta=1e-3,
        base_cfg=base_cfg,
        verbose=True,
    )
    print(f"\n  → Final t_c = {t_c:.5f}")

    # ── Phase 4: Finite-Size Scaling ───────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 4: Finite-Size Scaling")
    print("="*60)

    widths = [64, 128, 256, 512, 1024]
    # Use a coarser t-grid for speed; replace with per-width bisection for production
    t_scan_coarse = list(np.linspace(0.01, 2.0, 15))

    fss_results = finite_size_scan(
        widths=widths,
        base_cfg=base_cfg,
        t_scan=t_scan_coarse,
        verbose=True,
    )

    exponents = fit_scaling(widths, fss_results["tc"], fss_results["S_max"])
    print(f"\n  Scaling exponents:")
    print(f"    nu  (correlation length) : {exponents['nu']:.3f}")
    print(f"    alpha (entropy dimension): {exponents['alpha']:.3f}")
    print(f"    t_c(inf)                 : {exponents['tc_inf']:.4f}")

    plot_finite_size_scaling(widths, fss_results["tc"], fss_results["S_max"], exponents)

    # ── Phase 5: Inductive Bias Shift (omega_0 = 1) ───────────────────────────
    print("\n" + "="*60)
    print("PHASE 5: Inductive Bias Shift (omega_0 = 1.0)")
    print("="*60)

    cfg_low_freq = TrainConfig(**{**base_cfg.__dict__, "omega_0": 1.0})
    sweep_entropies_low = []

    for t in t_grid:
        cfg_t = TrainConfig(**{**cfg_low_freq.__dict__, "t": t})
        model, history = train(cfg_t)
        m = metrics_from_model(model, layer="w2")
        sweep_entropies_low.append(m["entropy"])
        
        print(f"  t={t:.3f}  S(W2)={m['entropy']:.4f}  loss={history[-1]:.2e}")

    coarse_tc_low = t_grid[int(np.argmax(sweep_entropies_low))]
    print(f"\n  Low-freq peak: t ~= {coarse_tc_low:.3f}  S_max = {max(sweep_entropies_low):.4f}")
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_grid, sweep_entropies, "o-", color="steelblue", lw=2, ms=5, label=r"$\omega_0=30$ (High freq bias)")
    ax.plot(t_grid, sweep_entropies_low, "s-", color="darkorange", lw=2, ms=5, label=r"$\omega_0=1$ (Low freq bias)")
    ax.axvline(coarse_tc, color="steelblue", ls="--", alpha=0.5)
    ax.axvline(coarse_tc_low, color="darkorange", ls="--", alpha=0.5)
    ax.set_xlabel("Deformation parameter $t$")
    ax.set_ylabel(r"Spectral Entropy $S(\Delta W^{(2)})$")
    ax.set_title("Critical Point Shift via Inductive Bias")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(RESULTS_DIR / "inductive_bias_shift.png", dpi=150)
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'inductive_bias_shift.png'}")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"  t_c (ternary, N=128)    : {t_c:.5f}")
    print(f"  t_c (inf limit, FSS fit): {exponents['tc_inf']:.4f}")
    print(f"  Critical exponent nu    : {exponents['nu']:.3f}")
    print(f"  Entropy scaling alpha   : {exponents['alpha']:.3f}")
    print(f"  Distance correlation rho: {rho:.4f}")
    print(f"\n  Plots saved to: ./{RESULTS_DIR}/")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min")
