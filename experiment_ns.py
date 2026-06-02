"""
experiment_ns.py
================
Navier-Stokes INR benchmark: lid-driven cavity at Re ∈ {100, 400, 1000}.

Mathematical setup
------------------
PDE (steady incompressible NS in Ω = [0,1]²):
    (u · ∇)u = −∇p + (1/Re) ∇²u,    ∇ · u = 0

Lid-driven cavity BCs:
    u = (1, 0) on top lid (y = 1),  u = 0 on remaining three walls.

Stream-function / vorticity reformulation:
    ∇²ψ = −ω                          (Poisson for ψ)
    (u · ∇)ω = (1/Re) ∇²ω            (vorticity transport, steady)
    u_x = ∂ψ/∂y,   u_y = −∂ψ/∂x    (velocity recovery)

All INRs map (x̃, ỹ) ∈ [−1,1]² → (û_x, û_y) ∈ ℝ².  Coordinates are
normalised: x̃ = 2x − 1, ỹ = 2y − 1.

Transfer advantage (per seed, dB):
    A(s) = 10 log₁₀(MSE_scratch(s) / MSE_transfer(s))

Random control: for direction Re0 → Re1 the random-control source is the
pre-trained checkpoint at Re_perp (the third Reynolds number), same seed.

Counting (360 total INR training runs):
    3 arch × 10 seeds × 3 Re  = 90  pre-trains
    3 arch × 10 seeds × 3 dir × 3 phases (geo-ft, scratch, rand-ft) = 270
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy import stats as sp_stats
from torch.optim import Adam

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Constants ──────────────────────────────────────────────────────────────────

RE_VALUES = [100, 400, 1000]

# Each triple: (Re0, Re1, Re_perp) where Re_perp is the random-control source.
# Re_perp = the element in {100, 400, 1000} ∖ {Re0, Re1}.
DIRECTIONS = [
    (100,  400, 1000),
    (400, 1000,  100),
    (100, 1000,  400),
]

DIRECTION_LABELS = {
    (100,  400): "100→400",
    (400, 1000): "400→1000",
    (100, 1000): "100→1000",
}

SEEDS = [42, 7961, 15880, 314, 2718, 1618, 8086, 5555, 9999, 31415]
N_BOOTSTRAP = 10_000

GRID_N  = 129       # 129 × 129 grid: N_data = 129² = 16 641 points
BATCH   = 2048      # mini-batch size
T_PRE   = 50_000    # pre-training gradient steps
T_FT    = 10_000    # fine-tuning / scratch gradient steps
LR      = 1e-4      # Adam learning rate

HIDDEN  = 256       # hidden width (all architectures)
DEPTH   = 4         # number of hidden layers
OMEGA_0 = 30.0      # SIREN first-layer frequency
FF_M    = 128       # number of Fourier features (embedding dim = 2 * FF_M)
FF_SIGMA = 10.0     # bandwidth of Fourier feature frequencies

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR  = Path("experiments") / "ns"
CFD_DIR  = OUT_DIR / "cfd_cache"
CKPT_DIR = OUT_DIR / "checkpoints"
for _d in [OUT_DIR, CFD_DIR, CKPT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# Seed offsets for each training phase (keep explicit and human-readable).
# For architecture index a ∈ {0,1,2} and direction index d ∈ {0,1,2}:
#   pretrain init  : seed + a*100_000 + re_idx*1_000
#   pretrain batch : seed + a*100_000 + re_idx*1_000 + 500
#   geo-ft batch   : seed + a*100_000 + d*100 + 10
#   scratch init   : seed + a*100_000 + d*100 + 20
#   scratch batch  : seed + a*100_000 + d*100 + 21
#   rand-ft batch  : seed + a*100_000 + d*100 + 30
#   shuffled batch : seed + a*100_000 + d*100 + 40
_ARCH_IDX = {"SIREN": 0, "ReLU MLP": 1, "Fourier Features": 2}
_RE_IDX   = {100: 0, 400: 1, 1000: 2}
_DIR_IDX  = {(100, 400): 0, (400, 1000): 1, (100, 1000): 2}


# ── CFD Solver: stream-function / vorticity ────────────────────────────────────

def _build_interior_laplacian(N: int):
    """
    Sparse (N−2)² × (N−2)² 5-point Laplacian for the interior of an N×N
    Cartesian grid with homogeneous Dirichlet boundary conditions.

    Scaled by 1/h² so that L @ psi_interior_vec = −omega_interior_vec
    is the discretised Poisson equation with h = 1/(N−1).

    Node ordering: row-major C order.  Interior node at grid position
    (j, i)  with  j, i ∈ {1, …, N−2}  maps to
        k = (j−1)*(N−2) + (i−1).

    Returns
    -------
    L : scipy.sparse.csc_matrix
    h : float   grid spacing
    """
    h   = 1.0 / (N - 1)
    M   = N - 2          # interior points per side
    sz  = M * M
    c   = 1.0 / h**2     # 1/h² scaling factor

    # ── Main diagonal: −4/h² ──────────────────────────────────────────
    diag0 = np.full(sz, -4.0 * c)

    # ── Off-diagonal ±1: x-neighbors within the same row ─────────────
    # Node k and k+1 are x-neighbors UNLESS k is the last node in a row.
    # Last node of row j_row: k = j_row*M + (M−1).  Zero those entries.
    diag1 = np.full(sz - 1, c)
    for j_row in range(M - 1):
        diag1[j_row * M + (M - 1)] = 0.0

    # ── Off-diagonal ±M: y-neighbors (always valid, different rows) ───
    diagM = np.full(sz - M, c)

    L = sparse.diags(
        [diag0, diag1, diag1, diagM, diagM],
        [0,      1,    -1,     M,    -M   ],
        format="csc",
        dtype=np.float64,
    )
    return L, h


def solve_cavity(Re: int, N: int = 129, tol: float = 1e-8,
                 max_iter: int = 500_000, verbose: bool = False):
    """
    Solve the steady 2D lid-driven cavity at *Re* on an N×N uniform grid.

    Algorithm
    ---------
    Explicit pseudo-time stepping on vorticity + direct sparse solve for ψ.

    1. Pre-factor the interior Laplacian L once (scipy splu).
    2. At each pseudo-time step:
       a. Solve  L ψ̲ = −ω̲  (interior nodes, Dirichlet BC ψ = 0 on walls).
       b. Recover  u_x = ∂ψ/∂y,  u_y = −∂ψ/∂x  via central differences.
       c. Update vorticity BCs using Thom's second-order formula:
              bottom (j=0):   ω[0,i]   = −2ψ[1,i]/h²
              top    (j=N−1): ω[N−1,i] = −2ψ[N−2,i]/h² − 2U/h  (U=1)
              left   (i=0):   ω[j,0]   = −2ψ[j,1]/h²
              right  (i=N−1): ω[j,N−1] = −2ψ[j,N−2]/h²
       d. Advance ω at interior with upwind convection + central diffusion:
              ∂ω/∂t = (1/Re)∇²ω − u_x (∂ω/∂x)_upwind − u_y (∂ω/∂y)_upwind
          with CFL-limited step  dt = 0.25 · min(Re·h²/4, h/‖u‖_∞).
    3. Converged when max|Δω| < tol.

    Arrays are indexed [j, i] = [y-index, x-index].

    Returns
    -------
    ux : np.ndarray (N, N) float32   horizontal velocity u_x
    uy : np.ndarray (N, N) float32   vertical velocity   u_y
    """
    L, h = _build_interior_laplacian(N)
    solver = splu(L)          # LU factorization reused every iteration
    M      = N - 2

    psi   = np.zeros((N, N), dtype=np.float64)   # stream function
    omega = np.zeros((N, N), dtype=np.float64)   # vorticity

    t0 = time.time()
    conv_iter = max_iter      # will be overwritten on convergence

    for it in range(max_iter):
        omega_prev = omega.copy()

        # ── a. Poisson solve for ψ ───────────────────────────────────
        # Boundary ψ = 0 on all walls contributes 0 to RHS, so:
        #   L @ psi_interior = −omega_interior
        rhs     = -omega[1:-1, 1:-1].ravel()   # row-major, shape (M²,)
        psi_int = solver.solve(rhs)
        psi[1:-1, 1:-1] = psi_int.reshape(M, M)
        # psi on boundary remains 0

        # ── b. Velocity recovery (central differences at interior) ───
        ux = np.zeros((N, N), dtype=np.float64)
        uy = np.zeros((N, N), dtype=np.float64)
        # u_x = ∂ψ/∂y  →  (ψ[j+1,i] − ψ[j−1,i]) / (2h)
        ux[1:-1, 1:-1] =  (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * h)
        # u_y = −∂ψ/∂x  →  −(ψ[j,i+1] − ψ[j,i−1]) / (2h)
        uy[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * h)
        ux[N-1, :] = 1.0   # lid: u_x = 1 at y = 1

        # ── c. Vorticity boundary conditions (Thom's formula) ────────
        omega[0,    1:-1] = -2.0 * psi[1,    1:-1] / h**2              # bottom
        omega[N-1,  1:-1] = -2.0 * psi[N-2,  1:-1] / h**2 - 2.0 / h  # top lid
        omega[1:-1, 0   ] = -2.0 * psi[1:-1, 1   ] / h**2             # left
        omega[1:-1, N-1 ] = -2.0 * psi[1:-1, N-2 ] / h**2             # right

        # ── d. Explicit advance of interior ω ────────────────────────
        o = omega[1:-1, 1:-1]   # current interior vorticity (view)
        u = ux[1:-1,    1:-1]   # u_x at interior
        v = uy[1:-1,    1:-1]   # u_y at interior

        # Central-difference diffusion:  (1/Re) ∇²ω
        d2x  = (omega[1:-1, 2:] - 2.0*o + omega[1:-1, :-2]) / h**2
        d2y  = (omega[2:, 1:-1] - 2.0*o + omega[:-2, 1:-1]) / h**2
        diff = (d2x + d2y) / Re

        # Upwind convection in x:  u_x · ∂ω/∂x
        dox_bwd = (o - omega[1:-1, :-2]) / h    # backward difference
        dox_fwd = (omega[1:-1, 2:] - o)  / h    # forward difference
        conv_x  = u * np.where(u >= 0.0, dox_bwd, dox_fwd)

        # Upwind convection in y:  u_y · ∂ω/∂y
        doy_bwd = (o - omega[:-2, 1:-1]) / h
        doy_fwd = (omega[2:, 1:-1] - o)  / h
        conv_y  = v * np.where(v >= 0.0, doy_bwd, doy_fwd)

        # CFL-limited pseudo-time step
        max_vel = max(float(np.abs(ux).max()), float(np.abs(uy).max()), 1e-10)
        dt = 0.25 * min(Re * h**2 / 4.0, h / max_vel)

        omega[1:-1, 1:-1] = o + dt * (diff - conv_x - conv_y)

        # ── Convergence check (every 1000 iterations) ────────────────
        if it % 1000 == 0:
            res = float(np.abs(omega - omega_prev).max())
            if verbose:
                elapsed = time.time() - t0
                print(f"  Re={Re:4d}  iter={it:7d}  residual={res:.2e}"
                      f"  dt={dt:.2e}  t={elapsed:.0f}s")
            if res < tol:
                conv_iter = it
                if verbose:
                    print(f"  Converged at iter={it}  (residual={res:.2e})")
                break

    if conv_iter == max_iter and verbose:
        print(f"  WARNING: Re={Re} did not converge within {max_iter} iterations")

    return ux.astype(np.float32), uy.astype(np.float32)


def get_cfd_data(Re: int, N: int = GRID_N, verbose: bool = True):
    """
    Return (ux, uy) for the lid-driven cavity at *Re*.
    Loads from disk cache if available, otherwise solves and caches.

    Returns
    -------
    ux, uy : np.ndarray (N, N) float32
    """
    cache = CFD_DIR / f"cavity_Re{Re}_N{N}.npz"
    if cache.exists():
        data = np.load(cache)
        if verbose:
            print(f"  [CFD] Loaded cache: {cache.name}")
        return data["ux"].astype(np.float32), data["uy"].astype(np.float32)

    print(f"  [CFD] Solving cavity Re={Re}, N={N} (first run; will be cached)…")
    ux, uy = solve_cavity(Re, N=N, verbose=verbose)
    np.savez_compressed(cache, ux=ux, uy=uy)
    print(f"  [CFD] Saved: {cache}")
    return ux, uy


# ── Dataset helpers ────────────────────────────────────────────────────────────

def make_full_dataset(Re: int, N: int = GRID_N):
    """
    Build full-grid (coords, targets) tensors on DEVICE.

    coords  : (N², 2)  float32  — normalised spatial coordinates in [−1, 1]²
    targets : (N², 2)  float32  — ground-truth velocity (u_x, u_y)

    Grid ordering: row-major with outer loop j (y-direction), inner loop i
    (x-direction), so node k = j*N + i maps to (x_i, y_j).
    Normalised: x̃ = 2·x_i − 1,  ỹ = 2·y_j − 1.
    """
    ux, uy = get_cfd_data(Re, N)
    xs = np.linspace(0.0, 1.0, N, dtype=np.float32)

    # coords[k] = (x̃_i, ỹ_j) for k = j*N + i
    xg, yg = np.meshgrid(xs, xs)          # each (N, N); yg[j,i] = y_j
    x_norm = (2.0 * xg - 1.0).ravel()     # (N²,)
    y_norm = (2.0 * yg - 1.0).ravel()
    coords_np  = np.stack([x_norm, y_norm], axis=1)   # (N², 2)
    targets_np = np.stack([ux.ravel(), uy.ravel()], axis=1)  # (N², 2)

    coords  = torch.from_numpy(coords_np).to(DEVICE)
    targets = torch.from_numpy(targets_np).to(DEVICE)
    return coords, targets


def sample_batch(coords: torch.Tensor, targets: torch.Tensor,
                 batch_size: int, rng: torch.Generator):
    """
    Sample *batch_size* grid points uniformly with replacement.

    Uses torch.randint (O(batch_size)) rather than torch.randperm (O(N_data)).
    With N_data = 16 641 and batch = 2 048, sampling with replacement has a
    ~12% chance of any given point appearing twice per batch — negligible for
    the law-of-large-numbers argument underlying SGD.
    """
    idx = torch.randint(0, len(coords), (batch_size,),
                        generator=rng, device=coords.device)
    return coords[idx], targets[idx]


# ── INR Architectures (2D → 2D) ───────────────────────────────────────────────

class _SirenLayer(nn.Module):
    """
    Single SIREN layer: out = sin(ω₀ · (Wx + b)).

    Initialization (Sitzmann et al. 2020, Supplement S1):
        First layer:  W ~ U[−1/d_in, 1/d_in]
        Hidden layers: W ~ U[−√(6/d_in)/ω₀, √(6/d_in)/ω₀]
    This preserves the distribution of pre-activations through the network.
    """
    def __init__(self, in_features: int, out_features: int,
                 omega_0: float = 1.0, is_first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear  = nn.Linear(in_features, out_features)
        with torch.no_grad():
            bound = (1.0 / in_features) if is_first \
                    else (math.sqrt(6.0 / in_features) / omega_0)
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class NS_SIREN(nn.Module):
    """
    SIREN for (x̃, ỹ) → (û_x, û_y).
    Architecture: [2] → DEPTH hidden layers of width HIDDEN → [2].
    First layer uses ω₀ = 30; hidden layers use ω₀ = 1 (standard).
    Output layer is linear (no activation).
    """
    def __init__(self, in_dim: int = 2, out_dim: int = 2,
                 hidden: int = HIDDEN, depth: int = DEPTH,
                 omega_0: float = OMEGA_0):
        super().__init__()
        layers: list[nn.Module] = [
            _SirenLayer(in_dim, hidden, omega_0=omega_0, is_first=True)
        ]
        for _ in range(depth - 1):
            layers.append(_SirenLayer(hidden, hidden, omega_0=1.0, is_first=False))
        # Output layer: linear, initialised with √(6/hidden) bound
        out_layer = nn.Linear(hidden, out_dim)
        with torch.no_grad():
            b = math.sqrt(6.0 / hidden)
            out_layer.weight.uniform_(-b, b)
            out_layer.bias.uniform_(-b, b)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NS_ReLU(nn.Module):
    """
    Standard ReLU MLP for (x̃, ỹ) → (û_x, û_y).
    Architecture: [2] → DEPTH hidden layers of width HIDDEN (ReLU) → [2].
    He/Kaiming initialization (PyTorch default for Linear + ReLU).
    """
    def __init__(self, in_dim: int = 2, out_dim: int = 2,
                 hidden: int = HIDDEN, depth: int = DEPTH):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NS_FourierMLP(nn.Module):
    """
    Fourier Features + ReLU MLP for (x̃, ỹ) → (û_x, û_y).

    Fixed random embedding:
        B ∈ ℝ^{2 × m},  B_{jk} ~ N(0, σ_B²)
        γ(x̃) = [sin(2π B^T x̃), cos(2π B^T x̃)] ∈ ℝ^{2m}

    B is registered as a buffer (saved in state_dict, moved with model).
    Because make_model() calls set_seeds(seed) before instantiation, B is
    deterministically tied to *seed*, providing per-seed randomness for FF.

    Architecture: γ(x̃) → DEPTH hidden ReLU layers of width HIDDEN → [2].
    """
    def __init__(self, in_dim: int = 2, out_dim: int = 2,
                 hidden: int = HIDDEN, depth: int = DEPTH,
                 m: int = FF_M, sigma: float = FF_SIGMA):
        super().__init__()
        # B columns are frequency vectors drawn from N(0, σ²_B I_2)
        self.register_buffer("B", torch.randn(in_dim, m) * sigma)   # (2, m)
        embed_dim = 2 * m
        layers: list[nn.Module] = [nn.Linear(embed_dim, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # proj[k] = B[:, k] · x̃  (dot product with k-th frequency vector)
        proj = x @ self.B                      # (batch, m)
        feat = torch.cat([
            torch.sin(2.0 * math.pi * proj),
            torch.cos(2.0 * math.pi * proj),
        ], dim=-1)                             # (batch, 2m)
        return self.net(feat)


# Architecture registry (same order as ARCH_IDX above)
ARCH_CONFIGS = [
    ("SIREN",            NS_SIREN),
    ("ReLU MLP",         NS_ReLU),
    ("Fourier Features", NS_FourierMLP),
]


# ── Training utilities ─────────────────────────────────────────────────────────

def set_seeds(seed: int) -> None:
    """Set PyTorch + NumPy seeds for reproducible parameter initialisation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(arch_name: str, seed: int) -> nn.Module:
    """
    Instantiate a fresh INR model on DEVICE with deterministic initialisation.
    For NS_FourierMLP the B matrix is also seeded (via set_seeds before __init__).
    """
    set_seeds(seed)
    cls = dict(ARCH_CONFIGS)[arch_name]
    return cls().to(DEVICE)


def shuffle_trainable_weights(model: nn.Module, seed: int) -> None:
    """
    Shuffle trainable parameters in place while leaving fixed buffers such as
    Fourier B untouched. This gives a randomized-source control that preserves
    parameter marginals but destroys the learned source function.
    """
    set_seeds(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    flat = torch.cat([p.detach().reshape(-1).clone() for p in params])
    perm = torch.randperm(flat.numel(), device=flat.device)
    shuffled = flat[perm]
    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(shuffled[offset : offset + n].reshape_as(p))
            offset += n


def train_steps(model: nn.Module,
                coords: torch.Tensor, targets: torch.Tensor,
                n_steps: int,
                lr: float = LR,
                batch_seed: int = 0) -> list[float]:
    """
    Train *model* in-place for exactly *n_steps* gradient steps.

    Loss:  MSE over mini-batches of BATCH grid points sampled uniformly
    without replacement (cycling through the full dataset repeatedly).

    Returns list of per-step MSE loss values.
    """
    opt    = Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng    = torch.Generator(device=DEVICE)
    rng.manual_seed(batch_seed)
    model.train()
    history = []
    for _ in range(n_steps):
        xb, yb = sample_batch(coords, targets, BATCH, rng)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    return history


@torch.no_grad()
def eval_mse(model: nn.Module,
             coords: torch.Tensor, targets: torch.Tensor,
             chunk: int = 4096) -> float:
    """
    Full-grid MSE  (1/N_data) Σ ‖û_θ(x̃_i) − u(x_i; Re)‖₂².
    Evaluated in chunks to avoid OOM for large grids.
    """
    model.eval()
    preds = []
    for start in range(0, len(coords), chunk):
        preds.append(model(coords[start: start + chunk]))
    pred = torch.cat(preds, dim=0)
    mse  = float(nn.functional.mse_loss(pred, targets).item())
    model.train()
    return mse


# ── Transfer protocol ──────────────────────────────────────────────────────────

def _pretrain_seed(seed: int, arch_name: str, Re: int) -> tuple[int, int]:
    """Return (init_seed, batch_seed) for pre-training at *Re*."""
    a  = _ARCH_IDX[arch_name]
    ri = _RE_IDX[Re]
    base = seed + a * 100_000 + ri * 1_000
    return base, base + 500


def _ft_seeds(seed: int, arch_name: str, Re0: int, Re1: int) -> dict[str, int]:
    """Return seed dict for all fine-tune/scratch phases in direction Re0→Re1."""
    a = _ARCH_IDX[arch_name]
    d = _DIR_IDX[(Re0, Re1)]
    b = seed + a * 100_000 + d * 100
    return {
        "geo_batch":  b + 10,
        "scr_init":   b + 20,
        "scr_batch":  b + 21,
        "rand_batch": b + 30,
        "shuf_seed":  b + 40,
        "shuf_batch": b + 41,
    }


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def _ckpt_path(arch_name: str, seed: int, Re: int) -> Path:
    """Path for a pre-trained model checkpoint."""
    safe = arch_name.replace(" ", "_")
    return CKPT_DIR / f"{safe}_seed{seed}_Re{Re}.pt"


def _partial_raw_path() -> Path:
    return CKPT_DIR / "raw_partial.json"


def _save_partial_raw(raw: dict) -> None:
    """Persist the current raw results dict atomically (write-then-rename)."""
    tmp = _partial_raw_path().with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)
    tmp.replace(_partial_raw_path())


def _load_partial_raw() -> dict:
    path = _partial_raw_path()
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_pretrained(model: nn.Module, arch_name: str, seed: int, Re: int) -> None:
    """Save model state_dict to checkpoint file."""
    torch.save(model.state_dict(), _ckpt_path(arch_name, seed, Re))


def _load_pretrained(arch_name: str, seed: int, Re: int,
                     init_seed: int) -> nn.Module | None:
    """
    Load a pre-trained checkpoint if it exists.

    We must call make_model(init_seed) first to construct the correct
    architecture skeleton — including the fixed B matrix for NS_FourierMLP,
    which is part of state_dict and will be overwritten by the checkpoint.
    """
    path = _ckpt_path(arch_name, seed, Re)
    if not path.exists():
        return None
    model = make_model(arch_name, seed=init_seed)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    return model


# ── Transfer protocol ──────────────────────────────────────────────────────────

def run_ns_experiment(seeds: list[int] | None = None,
                      t_pre: int = T_PRE,
                      t_ft:  int = T_FT,
                      verbose: bool = True,
                      shuffled_control: bool = False) -> dict:
    """
    Full NS INR transfer experiment.

    For each architecture and seed:
      1. Pre-train at every Re ∈ {100, 400, 1000} for T_pre steps.
      2. For each direction (Re0 → Re1):
         a. Geo fine-tune:   start from pre-trained θ*(Re0), fine-tune T_ft steps on Re1.
         b. Scratch:         fresh init, T_ft steps on Re1.
         c. Rand-control:    start from pre-trained θ*(Re_perp), fine-tune T_ft steps on Re1.
      3. Per-seed transfer advantage (dB):
             A_geo(s) = 10 log₁₀(MSE_scratch / MSE_geo)
             A_rand(s)= 10 log₁₀(MSE_scratch / MSE_rand)
         Positive ⟺ transfer beats scratch.

    Returns aggregated results dict (also saved to experiments/ns/ns_results.json).
    """
    seeds = seeds or SEEDS
    all_dir_labels = {DIRECTION_LABELS[(Re0, Re1)] for Re0, Re1, _ in DIRECTIONS}

    # ── Load / generate CFD data (cached on disk) ──────────────────────
    print("=" * 70)
    print("NS INR EXPERIMENT")
    if shuffled_control:
        print("  Shuffled-weight source control: enabled")
    print(f"  Device : {DEVICE}  |  Grid : {GRID_N}²  |  T_pre={t_pre}  T_ft={t_ft}")
    print("=" * 70)
    print("\nLoading CFD data…")
    datasets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for Re in RE_VALUES:
        datasets[Re] = make_full_dataset(Re, GRID_N)
    print(f"  N_data = {GRID_N ** 2}  coords: {datasets[RE_VALUES[0]][0].shape}\n")

    # ── Resume from partial checkpoint if present ──────────────────────
    # raw[seed_str][arch_name][direction_label] = {mse_geo, mse_rnd, mse_scr, A_geo, A_rand}
    raw: dict = _load_partial_raw()
    if raw:
        n_done = sum(
            len(dirs)
            for seeds_dict in raw.values()
            for dirs in seeds_dict.values()
        )
        print(f"  [resume] Loaded partial results: {n_done} direction(s) already complete.\n")

    for arch_idx, (arch_name, _) in enumerate(ARCH_CONFIGS):
        print(f"\n{'='*70}")
        print(f"Architecture: {arch_name}  ({arch_idx+1}/{len(ARCH_CONFIGS)})")
        print(f"{'='*70}")

        for seed in seeds:
            seed_str = str(seed)
            arch_raw = raw.get(seed_str, {}).get(arch_name, {})
            done_dirs = set(arch_raw.keys())
            all_requested_done = done_dirs >= all_dir_labels and (
                not shuffled_control
                or all("A_shuf" in arch_raw.get(label, {}) for label in all_dir_labels)
            )

            # Skip entirely if every direction is already recorded
            if all_requested_done:
                print(f"  [skip] seed={seed} — all directions done.")
                continue

            print(f"\n  ── seed {seed} ──────────────────────────────")
            raw.setdefault(seed_str, {}).setdefault(arch_name, {})

            # ── 1. Pre-train at each Reynolds number ────────────────────
            # Load from checkpoint if available; train and save otherwise.
            pretrained: dict[int, nn.Module] = {}
            for Re in RE_VALUES:
                init_s, batch_s = _pretrain_seed(seed, arch_name, Re)
                model = _load_pretrained(arch_name, seed, Re, init_s)
                if model is not None:
                    if verbose:
                        print(f"    [ckpt] Pre-train Re={Re:4d}: loaded from disk.")
                else:
                    model = make_model(arch_name, seed=init_s)
                    coords, targets = datasets[Re]
                    if verbose:
                        print(f"    Pre-train Re={Re:4d}: {t_pre} steps…",
                              end=" ", flush=True)
                    t0 = time.time()
                    train_steps(model, coords, targets, t_pre, lr=LR, batch_seed=batch_s)
                    mse_pt = eval_mse(model, coords, targets)
                    if verbose:
                        print(f"MSE={mse_pt:.4e}  ({time.time()-t0:.0f}s)")
                    _save_pretrained(model, arch_name, seed, Re)   # ← save checkpoint
                pretrained[Re] = model

            # ── 2. Transfer for each direction ───────────────────────────
            for dir_idx, (Re0, Re1, Re_perp) in enumerate(DIRECTIONS):
                label = DIRECTION_LABELS[(Re0, Re1)]

                # Skip if this direction was already completed in a prior run
                if label in done_dirs and (
                    not shuffled_control
                    or "A_shuf" in raw.get(seed_str, {}).get(arch_name, {}).get(label, {})
                ):
                    if verbose:
                        print(f"    [skip] {label} already done.")
                    continue

                coords1, targets1 = datasets[Re1]
                s = _ft_seeds(seed, arch_name, Re0, Re1)

                existing_result = raw.get(seed_str, {}).get(arch_name, {}).get(label)
                if (
                    shuffled_control
                    and existing_result is not None
                    and "A_shuf" not in existing_result
                    and "mse_scr" in existing_result
                ):
                    model_shuf = copy.deepcopy(pretrained[Re0])
                    shuffle_trainable_weights(model_shuf, seed=s["shuf_seed"])
                    train_steps(model_shuf, coords1, targets1, t_ft, lr=LR,
                                batch_seed=s["shuf_batch"])
                    mse_shuf = eval_mse(model_shuf, coords1, targets1)
                    del model_shuf
                    eps = 1e-30
                    A_shuf = 10.0 * math.log10(
                        (existing_result["mse_scr"] + eps) / (mse_shuf + eps)
                    )
                    existing_result.update({
                        "mse_shuf": float(mse_shuf),
                        "A_shuf": float(A_shuf),
                    })
                    raw[seed_str][arch_name][label] = existing_result
                    _save_partial_raw(raw)
                    if verbose:
                        print(
                            f"    {label}: added shuffled control "
                            f"A_shuf={A_shuf:+.2f} dB  shuf={mse_shuf:.3e}"
                        )
                    continue

                # a. Geometric fine-tune (Re0 → Re1)
                model_geo = copy.deepcopy(pretrained[Re0])
                train_steps(model_geo, coords1, targets1, t_ft, lr=LR,
                            batch_seed=s["geo_batch"])
                mse_geo = eval_mse(model_geo, coords1, targets1)
                del model_geo

                # b. Scratch baseline (same T_ft budget, fresh init)
                model_scr = make_model(arch_name, seed=s["scr_init"])
                train_steps(model_scr, coords1, targets1, t_ft, lr=LR,
                            batch_seed=s["scr_batch"])
                mse_scr = eval_mse(model_scr, coords1, targets1)
                del model_scr

                # c. Random-control fine-tune (Re_perp → Re1)
                model_rnd = copy.deepcopy(pretrained[Re_perp])
                train_steps(model_rnd, coords1, targets1, t_ft, lr=LR,
                            batch_seed=s["rand_batch"])
                mse_rnd = eval_mse(model_rnd, coords1, targets1)
                del model_rnd

                mse_shuf = None
                if shuffled_control:
                    model_shuf = copy.deepcopy(pretrained[Re0])
                    shuffle_trainable_weights(model_shuf, seed=s["shuf_seed"])
                    train_steps(model_shuf, coords1, targets1, t_ft, lr=LR,
                                batch_seed=s["shuf_batch"])
                    mse_shuf = eval_mse(model_shuf, coords1, targets1)
                    del model_shuf

                # Transfer advantages in dB: A > 0 ⟺ transfer beats scratch
                eps = 1e-30
                A_geo  = 10.0 * math.log10((mse_scr + eps) / (mse_geo  + eps))
                A_rand = 10.0 * math.log10((mse_scr + eps) / (mse_rnd  + eps))
                A_shuf = (
                    10.0 * math.log10((mse_scr + eps) / (mse_shuf + eps))
                    if mse_shuf is not None
                    else None
                )

                result = {
                    "mse_geo":  float(mse_geo),
                    "mse_rnd":  float(mse_rnd),
                    "mse_scr":  float(mse_scr),
                    "A_geo":    float(A_geo),
                    "A_rand":   float(A_rand),
                }
                if mse_shuf is not None and A_shuf is not None:
                    result.update({
                        "mse_shuf": float(mse_shuf),
                        "A_shuf": float(A_shuf),
                    })
                raw[seed_str][arch_name][label] = result
                # ← Save partial results immediately after each direction
                _save_partial_raw(raw)

                if verbose:
                    msg = (
                        f"    {label}: "
                        f"A_geo={A_geo:+.2f} dB  "
                        f"A_rand={A_rand:+.2f} dB"
                    )
                    if A_shuf is not None:
                        msg += f"  A_shuf={A_shuf:+.2f} dB"
                    msg += (
                        f"  (scr={mse_scr:.3e}  geo={mse_geo:.3e}  "
                        f"rnd={mse_rnd:.3e}"
                    )
                    if mse_shuf is not None:
                        msg += f"  shuf={mse_shuf:.3e}"
                    msg += ")"
                    print(msg)

            # Free GPU memory before next seed
            for m in pretrained.values():
                del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ── 3. Aggregate results ───────────────────────────────────────────
    summary = _aggregate(raw, seeds)

    out = {
        "seeds":        seeds,
        "architectures": [n for n, _ in ARCH_CONFIGS],
        "directions":   {str(k): v for k, v in DIRECTION_LABELS.items()},
        "re_values":    RE_VALUES,
        "re_distances": {
            DIRECTION_LABELS[(Re0, Re1)]: round(abs(math.log(Re1 / Re0)), 6)
            for Re0, Re1, _ in DIRECTIONS
        },
        "raw":     raw,
        "summary": summary,
        "pairwise_A_geo":  _pairwise_wilcoxon(raw, seeds, "A_geo"),
        "pairwise_A_rand": _pairwise_wilcoxon(raw, seeds, "A_rand"),
        "provenance": {
            "source":         "experiment_ns.run_ns_experiment",
            "grid":           f"{GRID_N}×{GRID_N}",
            "T_pre":          t_pre,
            "T_ft":           t_ft,
            "lr":             LR,
            "batch_size":     BATCH,
            "hidden":         HIDDEN,
            "depth":          DEPTH,
            "omega_0":        OMEGA_0,
            "ff_m":           FF_M,
            "ff_sigma":       FF_SIGMA,
            "metric":         "A = 10 log10(MSE_scratch / MSE_transfer) [dB]",
            "random_control": "Pre-train at Re_perp (third Re), same seed, fine-tune to Re1",
            "n_bootstrap":    N_BOOTSTRAP,
            "wilcoxon_alt":   "greater (A_geo > A_rand) for main test; two-sided for pairwise",
        },
    }
    if shuffled_control:
        out["pairwise_A_shuf"] = _pairwise_wilcoxon(raw, seeds, "A_shuf")
        out["provenance"]["shuffled_control"] = (
            "Copy designated-source checkpoint, shuffle trainable parameters, "
            "then fine-tune to target with the same budget."
        )

    outfile = OUT_DIR / "ns_results.json"
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


# ── Statistics ─────────────────────────────────────────────────────────────────

def _bootstrap_ci(values: list[float],
                  n_boot: int = N_BOOTSTRAP,
                  alpha: float = 0.05,
                  seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean (mirrors experiment_multiseed.py)."""
    arr = np.array(values, dtype=float)
    n   = len(arr)
    rng = np.random.default_rng(seed)
    boot_means = np.array([arr[rng.integers(0, n, size=n)].mean()
                           for _ in range(n_boot)])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def _summarize(values: list[float]) -> dict:
    """Return mean, std, bootstrap 95% CI, n, and raw values."""
    arr    = np.array(values, dtype=float)
    lo, hi = _bootstrap_ci(values)
    return {
        "mean":   float(arr.mean()),
        "std":    float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95":   [lo, hi],
        "n":      len(values),
        "values": [float(v) for v in values],
    }


def _aggregate(raw: dict, seeds: list[int]) -> dict:
    """
    Compute per-architecture, per-direction summary statistics.

    For each (arch, direction):
        A_geo  values across seeds → mean, CI95
        A_rand values across seeds → mean, CI95
        A_diff = A_geo − A_rand   → mean, CI95
        Wilcoxon signed-rank test: H₁: A_geo > A_rand  (one-sided)
        Wilcoxon signed-rank test: H₁: A_geo ≠ A_rand  (two-sided)
    """
    summary: dict = {}
    for arch_name, _ in ARCH_CONFIGS:
        summary[arch_name] = {}
        for Re0, Re1, _ in DIRECTIONS:
            label = DIRECTION_LABELS[(Re0, Re1)]
            A_geo_vals  = [raw[str(s)][arch_name][label]["A_geo"]  for s in seeds]
            A_rand_vals = [raw[str(s)][arch_name][label]["A_rand"] for s in seeds]
            diff_vals   = [g - r for g, r in zip(A_geo_vals, A_rand_vals)]
            has_shuffled = all("A_shuf" in raw[str(s)][arch_name][label] for s in seeds)

            def _wilcoxon(alt: str):
                # Guard: wilcoxon requires at least one non-zero difference
                diffs = [g - r for g, r in zip(A_geo_vals, A_rand_vals)]
                if len(set(np.round(diffs, 10))) > 1:
                    stat, p = sp_stats.wilcoxon(
                        A_geo_vals, A_rand_vals, alternative=alt)
                    return {"statistic": float(stat), "p": float(p)}
                return {"statistic": float("nan"), "p": float("nan")}

            summary[arch_name][label] = {
                "A_geo":              _summarize(A_geo_vals),
                "A_rand":             _summarize(A_rand_vals),
                "A_diff":             _summarize(diff_vals),    # dB separation
                "wilcoxon_greater":   _wilcoxon("greater"),
                "wilcoxon_two_sided": _wilcoxon("two-sided"),
                "re_distance":        round(abs(math.log(Re1 / Re0)), 6),
            }
            if has_shuffled:
                A_shuf_vals = [raw[str(s)][arch_name][label]["A_shuf"] for s in seeds]
                shuf_diff_vals = [g - sh for g, sh in zip(A_geo_vals, A_shuf_vals)]

                def _wilcoxon_shuf(alt: str):
                    diffs = [g - sh for g, sh in zip(A_geo_vals, A_shuf_vals)]
                    if len(set(np.round(diffs, 10))) > 1:
                        stat, p = sp_stats.wilcoxon(
                            A_geo_vals, A_shuf_vals, alternative=alt)
                        return {"statistic": float(stat), "p": float(p)}
                    return {"statistic": float("nan"), "p": float("nan")}

                summary[arch_name][label].update({
                    "A_shuf": _summarize(A_shuf_vals),
                    "A_geo_minus_shuf": _summarize(shuf_diff_vals),
                    "wilcoxon_geo_gt_shuf": _wilcoxon_shuf("greater"),
                    "wilcoxon_geo_ne_shuf": _wilcoxon_shuf("two-sided"),
                })
    return summary


def _pairwise_wilcoxon(raw: dict, seeds: list[int], key: str) -> dict:
    """
    Paired two-sided Wilcoxon tests comparing architectures within each direction.
    Mirrors pairwise_wilcoxon() in experiment_multiseed.py.
    """
    comparisons: dict = {}
    arch_names = [n for n, _ in ARCH_CONFIGS]
    for Re0, Re1, _ in DIRECTIONS:
        label = DIRECTION_LABELS[(Re0, Re1)]
        comparisons[label] = {}
        for i, name_a in enumerate(arch_names):
            for name_b in arch_names[i + 1:]:
                vals_a = [raw[str(s)][name_a][label][key] for s in seeds]
                vals_b = [raw[str(s)][name_b][label][key] for s in seeds]
                diffs  = [a - b for a, b in zip(vals_a, vals_b)]
                if len(set(np.round(diffs, 10))) > 1:
                    stat, p = sp_stats.wilcoxon(vals_a, vals_b,
                                                alternative="two-sided")
                    comparisons[label][f"{name_a} vs {name_b}"] = {
                        "statistic": float(stat),
                        "p":         float(p),
                        "mean_diff": float(np.mean(diffs)),
                    }
                else:
                    comparisons[label][f"{name_a} vs {name_b}"] = {
                        "statistic": float("nan"),
                        "p":         float("nan"),
                        "mean_diff": 0.0,
                    }
    return comparisons


def re_distance(Re0: int, Re1: int) -> float:
    """Logarithmic Reynolds distance: d(Re0, Re1) = |log(Re1/Re0)|."""
    return abs(math.log(Re1 / Re0))


# ── Console summary ────────────────────────────────────────────────────────────

def print_summary(out: dict) -> None:
    """Pretty-print the aggregated results table."""
    print("\n" + "=" * 80)
    print("NAVIER–STOKES INR TRANSFER RESULTS")
    print(f"{'Arch':20s}  {'Direction':12s}  "
          f"{'A_geo (dB)':>22s}  {'A_rand (dB)':>22s}  "
          f"{'A_diff (dB)':>14s}  {'p (geo>rnd)':>12s}")
    print("-" * 80)
    for arch_name in out["architectures"]:
        for Re0, Re1, _ in DIRECTIONS:
            label = DIRECTION_LABELS[(Re0, Re1)]
            s  = out["summary"][arch_name][label]
            g  = s["A_geo"]
            r  = s["A_rand"]
            d  = s["A_diff"]
            w  = s["wilcoxon_greater"]
            dist = s["re_distance"]
            p_str = f"{w['p']:.4f}" if not math.isnan(w["p"]) else "  —"
            print(
                f"  {arch_name:18s}  {label:12s}  "
                f"{g['mean']:+6.2f} [{g['ci95'][0]:+6.2f},{g['ci95'][1]:+6.2f}]  "
                f"{r['mean']:+6.2f} [{r['ci95'][0]:+6.2f},{r['ci95'][1]:+6.2f}]  "
                f"{d['mean']:+8.2f} dB  "
                f"p={p_str}  d_Re={dist:.3f}"
            )
        print()


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_ns_results(out: dict, save: bool = True) -> None:
    """
    Bar chart: geometric vs random transfer advantage per architecture and
    direction, with bootstrap 95% CI error bars.  Mirrors the style of
    experiment_architecture_comparison.py.
    """
    arch_names  = out["architectures"]
    dir_labels  = [DIRECTION_LABELS[(Re0, Re1)] for Re0, Re1, _ in DIRECTIONS]
    n_dir       = len(dir_labels)
    n_arch      = len(arch_names)

    fig, axes = plt.subplots(1, n_dir, figsize=(5 * n_dir, 5), sharey=False)
    if n_dir == 1:
        axes = [axes]

    colors_geo  = ["steelblue", "coral", "mediumseagreen"]
    colors_rand = ["#5c96c0", "#d97a6a", "#5ea87e"]
    width = 0.35
    x     = np.arange(n_arch)

    for ax, (dir_idx, (Re0, Re1, _)) in zip(axes, enumerate(DIRECTIONS)):
        label = DIRECTION_LABELS[(Re0, Re1)]
        geo_means, geo_errs = [], []
        rnd_means, rnd_errs = [], []
        for arch_name in arch_names:
            s = out["summary"][arch_name][label]
            g = s["A_geo"]
            r = s["A_rand"]
            geo_means.append(g["mean"])
            geo_errs.append([g["mean"] - g["ci95"][0], g["ci95"][1] - g["mean"]])
            rnd_means.append(r["mean"])
            rnd_errs.append([r["mean"] - r["ci95"][0], r["ci95"][1] - r["mean"]])

        geo_errs_t = np.array(geo_errs).T   # (2, n_arch)
        rnd_errs_t = np.array(rnd_errs).T

        ax.bar(x - width / 2, geo_means, width,
               label="Designated source", color="steelblue", edgecolor="k", linewidth=1.2,
               yerr=geo_errs_t, capsize=4, error_kw={"elinewidth": 1.5})
        ax.bar(x + width / 2, rnd_means, width,
               label="Alternate source", color="coral", edgecolor="k", linewidth=1.2,
               yerr=rnd_errs_t, capsize=4, error_kw={"elinewidth": 1.5})

        ax.axhline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.6,
                   label="No advantage")
        ax.set_title(f"Re: {label}", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace(" ", "\n") for n in arch_names], fontsize=10)
        ax.set_ylabel("Transfer advantage A [dB]", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)

        # Annotate the designated-versus-alternate source comparison reported in the paper
        for xi, arch_name in zip(x, arch_names):
            w = out["summary"][arch_name][label]["wilcoxon_two_sided"]
            p = w["p"]
            ann = f"p={p:.3f}" if not math.isnan(p) else ""
            ax.text(xi - width / 2, geo_means[list(arch_names).index(arch_name)] + 0.3,
                    ann, ha="center", va="bottom", fontsize=7, color="navy")

    fig.suptitle("NS Lid-Driven Cavity: Designated vs Alternate Source Transfer",
                 fontsize=13, y=1.02)
    plt.tight_layout()

    if save:
        path = OUT_DIR / "ns_transfer_comparison.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.show()


# ── Integration helper for run_paper_master.py ────────────────────────────────

def run_ns_cfd_precompute(verbose: bool = True) -> None:
    """Pre-solve and cache all three CFD solutions.  Call this first."""
    for Re in RE_VALUES:
        get_cfd_data(Re, GRID_N, verbose=verbose)
    print("All CFD solutions cached.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="NS INR transfer experiment: lid-driven cavity.")
    parser.add_argument(
        "--experiment",
        choices=["cfd", "full", "pilot"],
        default="full",
        help=(
            "cfd: precompute CFD data only; "
            "full: full 10-seed experiment; "
            "pilot: 1 seed, 5k/1k steps (quick smoke-test)"
        ),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--t-pre",  type=int, default=None)
    parser.add_argument("--t-ft",   type=int, default=None)
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument(
        "--shuffled-control",
        action="store_true",
        help="Add a shuffled-weight source control for NS specificity.",
    )
    args = parser.parse_args()

    if args.experiment == "cfd":
        run_ns_cfd_precompute(verbose=args.verbose)

    elif args.experiment == "pilot":
        # Quick smoke-test: 1 seed, reduced budgets
        out = run_ns_experiment(
            seeds=[42],
            t_pre=args.t_pre or 5_000,
            t_ft=args.t_ft  or 1_000,
            verbose=args.verbose,
            shuffled_control=args.shuffled_control,
        )
        print_summary(out)

    else:  # full
        out = run_ns_experiment(
            seeds=args.seeds or SEEDS,
            t_pre=args.t_pre or T_PRE,
            t_ft=args.t_ft  or T_FT,
            verbose=args.verbose,
            shuffled_control=args.shuffled_control,
        )
        print_summary(out)
        plot_ns_results(out, save=True)
