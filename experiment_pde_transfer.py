"""
experiment_pde_transfer.py
==========================
1D PDE transfer suite for INR architectures.

This script adds small but standard PDE families to the existing transfer
pipeline:

* Heat equation, parametrized by diffusion coefficient alpha.
* Viscous Burgers equation, parametrized by viscosity nu.
* Focusing cubic NLS, parametrized by nonlinearity strength kappa.

For each PDE and architecture, the experiment pretrains on a source parameter,
fine-tunes to nearby/far target parameters, compares against training from
scratch, and includes a same-family control source from the opposite parameter.

Example smoke run:
    python experiment_pde_transfer.py --profile smoke --pdes heat burgers nls

Paper-scale run:
    python experiment_pde_transfer.py --profile paper --pdes heat burgers nls
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("experiments") / "pde_transfer"
CACHE_DIR = OUT_DIR / "reference_cache"
for _path in (OUT_DIR, CACHE_DIR):
    _path.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 7961, 15880, 314, 2718, 1618, 8086, 5555, 9999, 31415]
ARCH_NAMES = ("SIREN", "ReLU MLP", "Fourier Features")


@dataclass(frozen=True)
class TrainProfile:
    name: str
    nx: int
    nt: int
    hidden: int
    depth: int
    pre_steps: int
    ft_steps: int
    batch_size: int
    lr_pre: float
    lr_ft: float
    lr_scratch: float
    burgers_dt: float
    nls_dt: float


PROFILES = {
    "smoke": TrainProfile(
        name="smoke",
        nx=32,
        nt=17,
        hidden=24,
        depth=2,
        pre_steps=8,
        ft_steps=4,
        batch_size=512,
        lr_pre=1e-3,
        lr_ft=1e-4,
        lr_scratch=1e-3,
        burgers_dt=2.0e-3,
        nls_dt=2.0e-3,
    ),
    "quick": TrainProfile(
        name="quick",
        nx=64,
        nt=41,
        hidden=64,
        depth=3,
        pre_steps=300,
        ft_steps=100,
        batch_size=2048,
        lr_pre=1e-3,
        lr_ft=1e-4,
        lr_scratch=1e-3,
        burgers_dt=1.0e-3,
        nls_dt=1.0e-3,
    ),
    "paper": TrainProfile(
        name="paper",
        nx=128,
        nt=101,
        hidden=128,
        depth=3,
        pre_steps=1500,
        ft_steps=300,
        batch_size=4096,
        lr_pre=1e-3,
        lr_ft=1e-4,
        lr_scratch=1e-3,
        burgers_dt=5.0e-4,
        nls_dt=5.0e-4,
    ),
}


@dataclass(frozen=True)
class PDESpec:
    name: str
    parameter_name: str
    source: float
    targets: tuple[float, ...]
    controls: dict[float, float]
    t_end: float
    x_domain: tuple[float, float]
    out_dim: int
    solver: Callable[[float, TrainProfile], tuple[np.ndarray, np.ndarray, np.ndarray, dict]]


def set_all_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_float(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def _coords_from_grid(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    x_min = float(x.min())
    x_max = float(x.max())
    t_min = float(t.min())
    t_max = float(t.max())
    xx, tt = np.meshgrid(x, t, indexing="xy")
    x_norm = 2.0 * (xx - x_min) / (x_max - x_min) - 1.0
    t_norm = 2.0 * (tt - t_min) / (t_max - t_min) - 1.0
    return np.stack([x_norm.reshape(-1), t_norm.reshape(-1)], axis=-1).astype(np.float32)


def solve_heat(alpha: float, profile: TrainProfile) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    x = np.linspace(0.0, 1.0, profile.nx, endpoint=False)
    t = np.linspace(0.0, 1.0, profile.nt)
    xx, tt = np.meshgrid(x, t, indexing="xy")
    y = (
        np.exp(-alpha * (2.0 * math.pi) ** 2 * tt) * np.sin(2.0 * math.pi * xx)
        + 0.5 * np.exp(-alpha * (4.0 * math.pi) ** 2 * tt) * np.sin(4.0 * math.pi * xx)
    )
    fields = y[..., None].astype(np.float32)
    meta = {
        "equation": "u_t = alpha u_xx",
        "boundary": "periodic on [0, 1)",
        "initial_condition": "sin(2*pi*x) + 0.5*sin(4*pi*x)",
        "reference_solver": "closed-form Fourier-series solution",
    }
    return x, t, fields, meta


def _spectral_wavenumbers_periodic(nx: int, length: float) -> np.ndarray:
    dx = length / nx
    return 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)


def solve_burgers(nu: float, profile: TrainProfile) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    x = np.linspace(0.0, 1.0, profile.nx, endpoint=False)
    t_grid = np.linspace(0.0, 1.0, profile.nt)
    k = _spectral_wavenumbers_periodic(profile.nx, length=1.0)

    def rhs(u: np.ndarray) -> np.ndarray:
        u_hat = np.fft.fft(u)
        ux = np.fft.ifft(1j * k * u_hat).real
        uxx = np.fft.ifft(-(k**2) * u_hat).real
        return -u * ux + nu * uxx

    def rk4_step(u: np.ndarray, dt: float) -> np.ndarray:
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    u = np.sin(2.0 * math.pi * x) + 0.25 * np.sin(4.0 * math.pi * x)
    snapshots = []
    current_t = 0.0
    for target_t in t_grid:
        while current_t < target_t - 1e-12:
            dt = min(profile.burgers_dt, target_t - current_t)
            u = rk4_step(u, dt)
            current_t += dt
        snapshots.append(u.copy())

    fields = np.asarray(snapshots, dtype=np.float32)[..., None]
    energy = np.mean(fields[..., 0] ** 2, axis=1)
    meta = {
        "equation": "u_t + u u_x = nu u_xx",
        "boundary": "periodic on [0, 1)",
        "initial_condition": "sin(2*pi*x) + 0.25*sin(4*pi*x)",
        "reference_solver": "pseudo-spectral RK4",
        "energy_initial": float(energy[0]),
        "energy_final": float(energy[-1]),
    }
    return x, t_grid, fields, meta


def _sech(x: np.ndarray) -> np.ndarray:
    return 1.0 / np.cosh(x)


def solve_nls(kappa: float, profile: TrainProfile) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    length = 20.0
    x = np.linspace(-0.5 * length, 0.5 * length, profile.nx, endpoint=False)
    t_grid = np.linspace(0.0, 1.0, profile.nt)
    k = _spectral_wavenumbers_periodic(profile.nx, length=length)
    linear_half = lambda dt: np.exp(-0.25j * (k**2) * dt)

    u = _sech(x).astype(np.complex128)
    snapshots = []
    masses = []
    dx = length / profile.nx
    current_t = 0.0
    for target_t in t_grid:
        while current_t < target_t - 1e-12:
            dt = min(profile.nls_dt, target_t - current_t)
            u_hat = np.fft.fft(u)
            u = np.fft.ifft(linear_half(dt) * u_hat)
            u = np.exp(1j * kappa * np.abs(u) ** 2 * dt) * u
            u_hat = np.fft.fft(u)
            u = np.fft.ifft(linear_half(dt) * u_hat)
            current_t += dt
        snapshots.append(u.copy())
        masses.append(float(dx * np.sum(np.abs(u) ** 2)))

    complex_fields = np.asarray(snapshots)
    fields = np.stack([complex_fields.real, complex_fields.imag], axis=-1).astype(np.float32)
    mass0 = masses[0]
    mass_rel_drift = max(abs(m - mass0) for m in masses) / (abs(mass0) + 1e-12)
    meta = {
        "equation": "i u_t + 0.5 u_xx + kappa |u|^2 u = 0",
        "boundary": "periodic on [-10, 10)",
        "initial_condition": "sech(x)",
        "reference_solver": "Strang split-step Fourier",
        "mass_initial": float(mass0),
        "mass_max_relative_drift": float(mass_rel_drift),
    }
    return x, t_grid, fields, meta


def get_pde_spec(name: str) -> PDESpec:
    specs = {
        "heat": PDESpec(
            name="heat",
            parameter_name="alpha",
            source=0.05,
            targets=(0.02, 0.10),
            controls={0.02: 0.10, 0.10: 0.02},
            t_end=1.0,
            x_domain=(0.0, 1.0),
            out_dim=1,
            solver=solve_heat,
        ),
        "burgers": PDESpec(
            name="burgers",
            parameter_name="nu",
            source=0.01,
            targets=(0.02, 0.005),
            controls={0.02: 0.005, 0.005: 0.02},
            t_end=1.0,
            x_domain=(0.0, 1.0),
            out_dim=1,
            solver=solve_burgers,
        ),
        "nls": PDESpec(
            name="nls",
            parameter_name="kappa",
            source=1.0,
            targets=(0.8, 1.2),
            controls={0.8: 1.2, 1.2: 0.8},
            t_end=1.0,
            x_domain=(-10.0, 10.0),
            out_dim=2,
            solver=solve_nls,
        ),
    }
    if name not in specs:
        raise ValueError(f"Unknown PDE '{name}'. Choose from: {sorted(specs)}")
    return specs[name]


def load_reference_dataset(spec: PDESpec, parameter: float, profile: TrainProfile) -> tuple[torch.Tensor, torch.Tensor, dict]:
    cache_path = (
        CACHE_DIR
        / f"{spec.name}_{spec.parameter_name}{_safe_float(parameter)}_nx{profile.nx}_nt{profile.nt}.npz"
    )
    meta_path = cache_path.with_suffix(".json")

    if cache_path.exists() and meta_path.exists():
        data = np.load(cache_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        coords = data["coords"].astype(np.float32)
        targets = data["targets"].astype(np.float32)
    else:
        x, t, fields, meta = spec.solver(parameter, profile)
        coords = _coords_from_grid(x, t)
        targets = fields.reshape(-1, fields.shape[-1]).astype(np.float32)
        meta = {
            **meta,
            "pde": spec.name,
            "parameter_name": spec.parameter_name,
            "parameter": float(parameter),
            "nx": int(profile.nx),
            "nt": int(profile.nt),
            "output_dim": int(fields.shape[-1]),
        }
        np.savez_compressed(cache_path, coords=coords, targets=targets)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return torch.from_numpy(coords).to(DEVICE), torch.from_numpy(targets).to(DEVICE), meta


class SirenLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, omega_0: float, is_first: bool) -> None:
        super().__init__()
        self.omega_0 = float(omega_0)
        self.is_first = bool(is_first)
        self.linear = nn.Linear(in_dim, out_dim)
        self._init_weights(in_dim)

    def _init_weights(self, in_dim: int) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_dim
            else:
                bound = math.sqrt(6.0 / in_dim) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class GenericSIREN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        depth: int,
        first_omega_0: float = 30.0,
        hidden_omega_0: float = 1.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            SirenLayer(in_dim, hidden, omega_0=first_omega_0, is_first=True)
        ]
        for _ in range(depth - 1):
            layers.append(SirenLayer(hidden, hidden, omega_0=hidden_omega_0, is_first=False))
        final = nn.Linear(hidden, out_dim)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden)
            final.weight.uniform_(-bound, bound)
            final.bias.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            x = layer(x)
        return x


class GenericReLU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GenericFourierNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        depth: int,
        n_fourier: int = 64,
        sigma: float = 10.0,
    ) -> None:
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_fourier) * float(sigma))
        layers: list[nn.Module] = [nn.Linear(2 * n_fourier, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B.to(x.device)
        features = torch.cat(
            [torch.sin(2.0 * math.pi * proj), torch.cos(2.0 * math.pi * proj)],
            dim=-1,
        )
        return self.net(features)


def make_model(
    arch_name: str,
    in_dim: int,
    out_dim: int,
    profile: TrainProfile,
    seed: int,
    fourier_sigma: float = 10.0,
    n_fourier: int | None = None,
) -> nn.Module:
    set_all_seeds(seed)
    if arch_name == "SIREN":
        return GenericSIREN(in_dim, out_dim, profile.hidden, profile.depth).to(DEVICE)
    if arch_name == "ReLU MLP":
        return GenericReLU(in_dim, out_dim, profile.hidden, profile.depth).to(DEVICE)
    if arch_name == "Fourier Features":
        if n_fourier is None:
            n_fourier = max(16, profile.hidden // 2)
        return GenericFourierNet(
            in_dim,
            out_dim,
            profile.hidden,
            profile.depth,
            n_fourier=n_fourier,
            sigma=fourier_sigma,
        ).to(DEVICE)
    raise ValueError(f"Unknown architecture '{arch_name}'")


def resample_fourier_matrix(model: nn.Module, seed: int, sigma: float) -> None:
    """Resample a Fourier model's fixed random projection matrix in place."""
    if not isinstance(model, GenericFourierNet):
        raise TypeError("resample_fourier_matrix expects GenericFourierNet")
    set_all_seeds(seed)
    with torch.no_grad():
        model.B.copy_(torch.randn_like(model.B) * float(sigma))


def copy_fourier_matrix(dst: nn.Module, src: nn.Module) -> None:
    """Copy only the fixed Fourier projection matrix from one model to another."""
    if not isinstance(dst, GenericFourierNet) or not isinstance(src, GenericFourierNet):
        raise TypeError("copy_fourier_matrix expects GenericFourierNet instances")
    with torch.no_grad():
        dst.B.copy_(src.B)


def train_steps(
    model: nn.Module,
    coords: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> list[float]:
    set_all_seeds(seed)
    opt = Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = coords.shape[0]
    history = []
    generator = torch.Generator(device=coords.device)
    generator.manual_seed(seed)
    model.train()
    for _ in range(steps):
        if batch_size >= n:
            idx = torch.arange(n, device=coords.device)
        else:
            idx = torch.randint(0, n, (batch_size,), generator=generator, device=coords.device)
        opt.zero_grad()
        loss = loss_fn(model(coords[idx]), targets[idx])
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))
    return history


@torch.no_grad()
def eval_mse(model: nn.Module, coords: torch.Tensor, targets: torch.Tensor, batch_size: int = 16384) -> float:
    model.eval()
    total = 0.0
    n = coords.shape[0]
    for start in range(0, n, batch_size):
        pred = model(coords[start : start + batch_size])
        total += float(torch.sum((pred - targets[start : start + batch_size]) ** 2).detach().cpu())
    return total / float(n)


def curve_metrics(losses_transfer: list[float], losses_scratch: list[float], eps: float = 1e-12) -> dict:
    transfer = np.asarray(losses_transfer, dtype=float)
    scratch = np.asarray(losses_scratch, dtype=float)
    log_gap = np.log(scratch + eps) - np.log(transfer + eps)
    return {
        "curve_advantage": float(np.exp(log_gap.mean())),
        "mean_log_gap": float(log_gap.mean()),
    }


def steps_to_threshold(losses: list[float], threshold: float) -> int | None:
    """Return the first 1-based training step whose mini-batch loss reaches a threshold."""
    for step, loss in enumerate(losses, start=1):
        if loss <= threshold:
            return int(step)
    return None


def summarize(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    if len(arr) == 1:
        return {
            "mean": float(arr[0]),
            "std": 0.0,
            "ci95": [float(arr[0]), float(arr[0])],
            "n": 1,
            "values": [float(arr[0])],
        }
    rng = np.random.default_rng(0)
    boot = np.array([arr[rng.integers(0, len(arr), size=len(arr))].mean() for _ in range(2000)])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n": int(len(arr)),
        "values": [float(v) for v in arr],
    }


def _wilcoxon_greater(a: list[float], b: list[float]) -> dict:
    diffs = np.asarray([x - y for x, y in zip(a, b)], dtype=float)
    diffs = diffs[diffs != 0.0]
    if len(diffs) < 2 or len(set(np.round(diffs, 15))) <= 1:
        return {"statistic": float("nan"), "p": float("nan")}

    abs_diffs = np.abs(diffs)
    order = np.argsort(abs_diffs)
    ranks = np.empty_like(abs_diffs, dtype=float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs_diffs[order[j]] == abs_diffs[order[i]]:
            j += 1
        rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = rank
        i = j

    w_plus = float(ranks[diffs > 0.0].sum())
    n = len(diffs)

    if n <= 20:
        sums = np.array([0.0])
        for rank in ranks:
            sums = np.concatenate([sums, sums + rank])
        p_value = float(np.mean(sums >= w_plus - 1e-12))
    else:
        mean = n * (n + 1) / 4.0
        var = n * (n + 1) * (2 * n + 1) / 24.0
        z = (w_plus - mean - 0.5) / math.sqrt(var)
        p_value = 0.5 * math.erfc(z / math.sqrt(2.0))

    return {"statistic": w_plus, "p": p_value}


def _seed_base(seed: int, pde_idx: int, arch_idx: int) -> int:
    return int(seed + 100_000 * pde_idx + 10_000 * arch_idx)


def run_pde_suite(
    pdes: list[str],
    seeds: list[int] | None = None,
    profile_name: str = "quick",
    architectures: tuple[str, ...] = ARCH_NAMES,
    fourier_sigma: float = 10.0,
    matched_optimizer_control: bool = False,
    fourier_feature_ablation: bool = False,
    save_curves: bool = False,
    output_suffix: str | None = None,
) -> dict:
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_name}'. Choose from: {sorted(PROFILES)}")
    profile = PROFILES[profile_name]
    if seeds is None:
        seeds = [42] if profile_name == "smoke" else SEEDS[:3] if profile_name == "quick" else SEEDS

    specs = [get_pde_spec(name) for name in pdes]
    print("=" * 72)
    print("PDE TRANSFER SUITE")
    print("=" * 72)
    print(f"Device: {DEVICE}")
    print(f"Profile: {profile.name}")
    print(f"PDEs: {[spec.name for spec in specs]}")
    print(f"Seeds: {seeds}")
    print(f"Fourier sigma: {fourier_sigma:g}")
    if matched_optimizer_control:
        print("Matched optimizer control: enabled (scratch lr equals fine-tune lr)")
    if fourier_feature_ablation:
        print("Fourier feature-map ablation: enabled")
    if save_curves:
        print("Saving target-phase mini-batch loss curves")

    datasets: dict[str, dict[float, tuple[torch.Tensor, torch.Tensor, dict]]] = {}
    for spec in specs:
        params = sorted({spec.source, *spec.targets, *spec.controls.values()})
        datasets[spec.name] = {}
        for parameter in params:
            datasets[spec.name][parameter] = load_reference_dataset(spec, parameter, profile)

    raw: dict[str, dict] = {}
    start_time = time.time()
    for seed in seeds:
        raw[str(seed)] = {}
        print(f"\n--- seed {seed} ---")
        for pde_idx, spec in enumerate(specs):
            raw[str(seed)][spec.name] = {}
            print(f"\nPDE: {spec.name} ({spec.parameter_name})")
            for arch_idx, arch_name in enumerate(architectures):
                base = _seed_base(seed, pde_idx, arch_idx)
                raw[str(seed)][spec.name][arch_name] = {}
                print(f"  Architecture: {arch_name}")

                pretrained: dict[float, nn.Module] = {}
                pretrain_params = sorted({spec.source, *spec.controls.values()})
                for param_idx, parameter in enumerate(pretrain_params):
                    coords, targets, _ = datasets[spec.name][parameter]
                    model = make_model(
                        arch_name,
                        in_dim=coords.shape[1],
                        out_dim=targets.shape[1],
                        profile=profile,
                        seed=base + 100 * param_idx + 1,
                        fourier_sigma=fourier_sigma,
                    )
                    losses = train_steps(
                        model,
                        coords,
                        targets,
                        steps=profile.pre_steps,
                        batch_size=profile.batch_size,
                        lr=profile.lr_pre,
                        seed=base + 100 * param_idx + 2,
                    )
                    pretrained[parameter] = model
                    print(
                        f"    pretrain {spec.parameter_name}={parameter:g}: "
                        f"loss={losses[-1]:.3e}"
                    )

                for target_idx, target in enumerate(spec.targets):
                    target_coords, target_values, _ = datasets[spec.name][target]
                    control = spec.controls[target]

                    geo_model = copy.deepcopy(pretrained[spec.source])
                    geo_losses = train_steps(
                        geo_model,
                        target_coords,
                        target_values,
                        steps=profile.ft_steps,
                        batch_size=profile.batch_size,
                        lr=profile.lr_ft,
                        seed=base + 1000 + 10 * target_idx + 1,
                    )
                    geo_mse = eval_mse(geo_model, target_coords, target_values)

                    control_model = copy.deepcopy(pretrained[control])
                    control_losses = train_steps(
                        control_model,
                        target_coords,
                        target_values,
                        steps=profile.ft_steps,
                        batch_size=profile.batch_size,
                        lr=profile.lr_ft,
                        seed=base + 1000 + 10 * target_idx + 2,
                    )
                    control_mse = eval_mse(control_model, target_coords, target_values)

                    scratch_model = make_model(
                        arch_name,
                        in_dim=target_coords.shape[1],
                        out_dim=target_values.shape[1],
                        profile=profile,
                        seed=base + 1000 + 10 * target_idx + 3,
                        fourier_sigma=fourier_sigma,
                    )
                    scratch_losses = train_steps(
                        scratch_model,
                        target_coords,
                        target_values,
                        steps=profile.ft_steps,
                        batch_size=profile.batch_size,
                        lr=profile.lr_scratch,
                        seed=base + 1000 + 10 * target_idx + 4,
                    )
                    scratch_mse = eval_mse(scratch_model, target_coords, target_values)

                    matched_scratch_losses: list[float] | None = None
                    matched_scratch_mse: float | None = None
                    if matched_optimizer_control:
                        matched_scratch_model = make_model(
                            arch_name,
                            in_dim=target_coords.shape[1],
                            out_dim=target_values.shape[1],
                            profile=profile,
                            seed=base + 1000 + 10 * target_idx + 5,
                            fourier_sigma=fourier_sigma,
                        )
                        matched_scratch_losses = train_steps(
                            matched_scratch_model,
                            target_coords,
                            target_values,
                            steps=profile.ft_steps,
                            batch_size=profile.batch_size,
                            lr=profile.lr_ft,
                            seed=base + 1000 + 10 * target_idx + 6,
                        )
                        matched_scratch_mse = eval_mse(
                            matched_scratch_model, target_coords, target_values
                        )

                    geo_advantage = scratch_mse / (geo_mse + 1e-12)
                    control_advantage = scratch_mse / (control_mse + 1e-12)
                    specificity = geo_advantage / (control_advantage + 1e-12)
                    label = f"{spec.source:g}->{target:g}"
                    record = {
                        "source": float(spec.source),
                        "target": float(target),
                        "control_source": float(control),
                        "geometric_advantage": float(geo_advantage),
                        "control_advantage": float(control_advantage),
                        "specificity_ratio": float(specificity),
                        "mse": {
                            "transfer": float(geo_mse),
                            "control": float(control_mse),
                            "scratch": float(scratch_mse),
                        },
                        "curve": {
                            "geometric": curve_metrics(geo_losses, scratch_losses),
                            "control": curve_metrics(control_losses, scratch_losses),
                        },
                        "time_to_threshold": {
                            "threshold": "default scratch final mini-batch loss",
                            "threshold_value": float(scratch_losses[-1]),
                            "geometric_steps": steps_to_threshold(geo_losses, scratch_losses[-1]),
                            "control_steps": steps_to_threshold(control_losses, scratch_losses[-1]),
                            "scratch_steps": steps_to_threshold(scratch_losses, scratch_losses[-1]),
                            "max_steps": int(profile.ft_steps),
                        },
                    }
                    if save_curves:
                        record["loss_curves"] = {
                            "geometric": [float(v) for v in geo_losses],
                            "control": [float(v) for v in control_losses],
                            "scratch": [float(v) for v in scratch_losses],
                        }

                    if matched_optimizer_control and matched_scratch_losses is not None and matched_scratch_mse is not None:
                        matched_geo_advantage = matched_scratch_mse / (geo_mse + 1e-12)
                        matched_control_advantage = matched_scratch_mse / (control_mse + 1e-12)
                        record["matched_optimizer_control"] = {
                            "description": "Scratch target training uses the fine-tuning learning rate.",
                            "lr_scratch_matched": float(profile.lr_ft),
                            "geometric_advantage": float(matched_geo_advantage),
                            "control_advantage": float(matched_control_advantage),
                            "specificity_ratio": float(
                                matched_geo_advantage / (matched_control_advantage + 1e-12)
                            ),
                            "mse": {
                                "matched_scratch": float(matched_scratch_mse),
                                "transfer": float(geo_mse),
                                "control": float(control_mse),
                            },
                            "curve": {
                                "geometric": curve_metrics(geo_losses, matched_scratch_losses),
                                "control": curve_metrics(control_losses, matched_scratch_losses),
                            },
                            "time_to_threshold": {
                                "threshold": "matched-lr scratch final mini-batch loss",
                                "threshold_value": float(matched_scratch_losses[-1]),
                                "geometric_steps": steps_to_threshold(
                                    geo_losses, matched_scratch_losses[-1]
                                ),
                                "control_steps": steps_to_threshold(
                                    control_losses, matched_scratch_losses[-1]
                                ),
                                "scratch_steps": steps_to_threshold(
                                    matched_scratch_losses, matched_scratch_losses[-1]
                                ),
                                "max_steps": int(profile.ft_steps),
                            },
                        }
                        if save_curves:
                            record["loss_curves"]["matched_lr_scratch"] = [
                                float(v) for v in matched_scratch_losses
                            ]

                    if fourier_feature_ablation and arch_name == "Fourier Features":
                        ablation: dict[str, dict] = {}

                        weights_resampled_b_model = copy.deepcopy(pretrained[spec.source])
                        resample_fourier_matrix(
                            weights_resampled_b_model,
                            seed=base + 1000 + 10 * target_idx + 7,
                            sigma=fourier_sigma,
                        )
                        weights_resampled_b_losses = train_steps(
                            weights_resampled_b_model,
                            target_coords,
                            target_values,
                            steps=profile.ft_steps,
                            batch_size=profile.batch_size,
                            lr=profile.lr_ft,
                            seed=base + 1000 + 10 * target_idx + 8,
                        )
                        weights_resampled_b_mse = eval_mse(
                            weights_resampled_b_model, target_coords, target_values
                        )
                        ablation["source_weights_resampled_B"] = {
                            "description": "Copy source MLP weights but resample the fixed Fourier projection before fine-tuning.",
                            "advantage": float(scratch_mse / (weights_resampled_b_mse + 1e-12)),
                            "mse": float(weights_resampled_b_mse),
                            "curve": curve_metrics(weights_resampled_b_losses, scratch_losses),
                            "time_to_threshold": steps_to_threshold(
                                weights_resampled_b_losses, scratch_losses[-1]
                            ),
                        }
                        if matched_scratch_losses is not None and matched_scratch_mse is not None:
                            ablation["source_weights_resampled_B"]["matched_optimizer_advantage"] = float(
                                matched_scratch_mse / (weights_resampled_b_mse + 1e-12)
                            )
                            ablation["source_weights_resampled_B"]["matched_optimizer_curve"] = curve_metrics(
                                weights_resampled_b_losses, matched_scratch_losses
                            )

                        source_b_random_weights_model = make_model(
                            arch_name,
                            in_dim=target_coords.shape[1],
                            out_dim=target_values.shape[1],
                            profile=profile,
                            seed=base + 1000 + 10 * target_idx + 9,
                            fourier_sigma=fourier_sigma,
                        )
                        copy_fourier_matrix(source_b_random_weights_model, pretrained[spec.source])
                        source_b_random_weights_losses = train_steps(
                            source_b_random_weights_model,
                            target_coords,
                            target_values,
                            steps=profile.ft_steps,
                            batch_size=profile.batch_size,
                            lr=profile.lr_ft,
                            seed=base + 1000 + 10 * target_idx + 10,
                        )
                        source_b_random_weights_mse = eval_mse(
                            source_b_random_weights_model, target_coords, target_values
                        )
                        ablation["source_B_random_weights"] = {
                            "description": "Reuse only the source Fourier projection; initialize MLP weights randomly.",
                            "advantage": float(scratch_mse / (source_b_random_weights_mse + 1e-12)),
                            "mse": float(source_b_random_weights_mse),
                            "curve": curve_metrics(source_b_random_weights_losses, scratch_losses),
                            "time_to_threshold": steps_to_threshold(
                                source_b_random_weights_losses, scratch_losses[-1]
                            ),
                        }
                        if matched_scratch_losses is not None and matched_scratch_mse is not None:
                            ablation["source_B_random_weights"]["matched_optimizer_advantage"] = float(
                                matched_scratch_mse / (source_b_random_weights_mse + 1e-12)
                            )
                            ablation["source_B_random_weights"]["matched_optimizer_curve"] = curve_metrics(
                                source_b_random_weights_losses, matched_scratch_losses
                            )

                        if save_curves:
                            ablation["source_weights_resampled_B"]["loss_curve"] = [
                                float(v) for v in weights_resampled_b_losses
                            ]
                            ablation["source_B_random_weights"]["loss_curve"] = [
                                float(v) for v in source_b_random_weights_losses
                            ]
                        record["fourier_feature_ablation"] = ablation

                    raw[str(seed)][spec.name][arch_name][label] = record
                    print(
                        f"    {label}: geo={geo_advantage:.2f}x  "
                        f"ctrl={control_advantage:.2f}x  spec={specificity:.2f}x"
                    )
                    if matched_optimizer_control and matched_scratch_mse is not None:
                        print(
                            f"      matched-lr scratch: "
                            f"geo={record['matched_optimizer_control']['geometric_advantage']:.2f}x  "
                            f"ctrl={record['matched_optimizer_control']['control_advantage']:.2f}x"
                        )
                    if fourier_feature_ablation and arch_name == "Fourier Features":
                        feature_summary = record["fourier_feature_ablation"]
                        print(
                            f"      Fourier ablation: weights+newB="
                            f"{feature_summary['source_weights_resampled_B']['advantage']:.2f}x  "
                            f"B-only={feature_summary['source_B_random_weights']['advantage']:.2f}x"
                        )

    summary: dict[str, dict] = {}
    for spec in specs:
        summary[spec.name] = {}
        labels = [f"{spec.source:g}->{target:g}" for target in spec.targets]
        for arch_name in architectures:
            summary[spec.name][arch_name] = {}
            for label in labels:
                geo_vals = [raw[str(seed)][spec.name][arch_name][label]["geometric_advantage"] for seed in seeds]
                ctrl_vals = [raw[str(seed)][spec.name][arch_name][label]["control_advantage"] for seed in seeds]
                spec_vals = [raw[str(seed)][spec.name][arch_name][label]["specificity_ratio"] for seed in seeds]
                summary[spec.name][arch_name][label] = {
                    "geometric_advantage": summarize(geo_vals),
                    "control_advantage": summarize(ctrl_vals),
                    "specificity_ratio": summarize(spec_vals),
                    "wilcoxon_geometric_gt_control": _wilcoxon_greater(geo_vals, ctrl_vals),
                }
                if matched_optimizer_control:
                    matched_geo_vals = [
                        raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                            "geometric_advantage"
                        ]
                        for seed in seeds
                    ]
                    matched_ctrl_vals = [
                        raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                            "control_advantage"
                        ]
                        for seed in seeds
                    ]
                    matched_spec_vals = [
                        raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                            "specificity_ratio"
                        ]
                        for seed in seeds
                    ]
                    summary[spec.name][arch_name][label]["matched_optimizer_control"] = {
                        "geometric_advantage": summarize(matched_geo_vals),
                        "control_advantage": summarize(matched_ctrl_vals),
                        "specificity_ratio": summarize(matched_spec_vals),
                        "wilcoxon_geometric_gt_control": _wilcoxon_greater(
                            matched_geo_vals, matched_ctrl_vals
                        ),
                    }

                if fourier_feature_ablation and arch_name == "Fourier Features":
                    ablation_summary: dict[str, dict] = {}
                    for variant in ("source_weights_resampled_B", "source_B_random_weights"):
                        variant_vals = [
                            raw[str(seed)][spec.name][arch_name][label]["fourier_feature_ablation"][
                                variant
                            ]["advantage"]
                            for seed in seeds
                        ]
                        curve_vals = [
                            raw[str(seed)][spec.name][arch_name][label]["fourier_feature_ablation"][
                                variant
                            ]["curve"]["curve_advantage"]
                            for seed in seeds
                        ]
                        ablation_summary[variant] = {
                            "advantage": summarize(variant_vals),
                            "curve_advantage": summarize(curve_vals),
                        }
                        if matched_optimizer_control:
                            matched_variant_vals = [
                                raw[str(seed)][spec.name][arch_name][label][
                                    "fourier_feature_ablation"
                                ][variant]["matched_optimizer_advantage"]
                                for seed in seeds
                            ]
                            ablation_summary[variant]["matched_optimizer_advantage"] = summarize(
                                matched_variant_vals
                            )
                    summary[spec.name][arch_name][label]["fourier_feature_ablation"] = (
                        ablation_summary
                    )

            macro_geo = [
                raw[str(seed)][spec.name][arch_name][label]["geometric_advantage"]
                for seed in seeds
                for label in labels
            ]
            macro_ctrl = [
                raw[str(seed)][spec.name][arch_name][label]["control_advantage"]
                for seed in seeds
                for label in labels
            ]
            macro_spec = [
                raw[str(seed)][spec.name][arch_name][label]["specificity_ratio"]
                for seed in seeds
                for label in labels
            ]
            summary[spec.name][arch_name]["macro"] = {
                "geometric_advantage": summarize(macro_geo),
                "control_advantage": summarize(macro_ctrl),
                "specificity_ratio": summarize(macro_spec),
                "wilcoxon_geometric_gt_control": _wilcoxon_greater(macro_geo, macro_ctrl),
            }
            if matched_optimizer_control:
                matched_macro_geo = [
                    raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                        "geometric_advantage"
                    ]
                    for seed in seeds
                    for label in labels
                ]
                matched_macro_ctrl = [
                    raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                        "control_advantage"
                    ]
                    for seed in seeds
                    for label in labels
                ]
                matched_macro_spec = [
                    raw[str(seed)][spec.name][arch_name][label]["matched_optimizer_control"][
                        "specificity_ratio"
                    ]
                    for seed in seeds
                    for label in labels
                ]
                summary[spec.name][arch_name]["macro"]["matched_optimizer_control"] = {
                    "geometric_advantage": summarize(matched_macro_geo),
                    "control_advantage": summarize(matched_macro_ctrl),
                    "specificity_ratio": summarize(matched_macro_spec),
                    "wilcoxon_geometric_gt_control": _wilcoxon_greater(
                        matched_macro_geo, matched_macro_ctrl
                    ),
                }
            if fourier_feature_ablation and arch_name == "Fourier Features":
                macro_ablation: dict[str, dict] = {}
                for variant in ("source_weights_resampled_B", "source_B_random_weights"):
                    variant_vals = [
                        raw[str(seed)][spec.name][arch_name][label]["fourier_feature_ablation"][
                            variant
                        ]["advantage"]
                        for seed in seeds
                        for label in labels
                    ]
                    curve_vals = [
                        raw[str(seed)][spec.name][arch_name][label]["fourier_feature_ablation"][
                            variant
                        ]["curve"]["curve_advantage"]
                        for seed in seeds
                        for label in labels
                    ]
                    macro_ablation[variant] = {
                        "advantage": summarize(variant_vals),
                        "curve_advantage": summarize(curve_vals),
                    }
                    if matched_optimizer_control:
                        matched_variant_vals = [
                            raw[str(seed)][spec.name][arch_name][label][
                                "fourier_feature_ablation"
                            ][variant]["matched_optimizer_advantage"]
                            for seed in seeds
                            for label in labels
                        ]
                        macro_ablation[variant]["matched_optimizer_advantage"] = summarize(
                            matched_variant_vals
                        )
                summary[spec.name][arch_name]["macro"]["fourier_feature_ablation"] = macro_ablation

    reference_meta = {
        spec.name: {
            str(parameter): datasets[spec.name][parameter][2]
            for parameter in sorted({spec.source, *spec.targets, *spec.controls.values()})
        }
        for spec in specs
    }
    out = {
        "seeds": [int(seed) for seed in seeds],
        "architectures": list(architectures),
        "pdes": {
            spec.name: {
                "parameter_name": spec.parameter_name,
                "source": float(spec.source),
                "targets": [float(v) for v in spec.targets],
                "controls": {str(k): float(v) for k, v in spec.controls.items()},
            }
            for spec in specs
        },
        "profile": profile.__dict__,
        "experiment_options": {
            "fourier_sigma": float(fourier_sigma),
            "matched_optimizer_control": bool(matched_optimizer_control),
            "fourier_feature_ablation": bool(fourier_feature_ablation),
            "save_curves": bool(save_curves),
        },
        "raw": raw,
        "summary": summary,
        "reference_meta": reference_meta,
        "provenance": {
            "source": "experiment_pde_transfer.run_pde_suite",
            "metric": "advantage = MSE_scratch / MSE_transfer on full reference grid",
            "control": "same-family control pretraining from the opposite target parameter",
            "elapsed_seconds": float(time.time() - start_time),
        },
    }
    suffix = f"_{output_suffix}" if output_suffix else ""
    outfile = OUT_DIR / f"pde_transfer_{profile.name}{suffix}.json"
    figure_path = OUT_DIR / f"pde_transfer_{profile.name}{suffix}.svg"
    out["files"] = {
        "results_json": outfile.as_posix(),
        "summary_svg": figure_path.as_posix(),
    }
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    write_pde_suite_svg(out, figure_path)
    print(f"\nSaved: {outfile}")
    print(f"Saved: {figure_path}")
    return out


def run_pde_fourier_sigma_sweep(
    pdes: list[str],
    sigmas: list[float],
    seeds: list[int] | None = None,
    profile_name: str = "quick",
    matched_optimizer_control: bool = False,
    fourier_feature_ablation: bool = False,
    save_curves: bool = False,
    output_suffix: str | None = None,
) -> dict:
    """Run the PDE transfer protocol for Fourier features over multiple sigma values."""
    if seeds is None:
        seeds = [42] if profile_name == "smoke" else SEEDS[:3] if profile_name == "quick" else SEEDS
    start_time = time.time()
    runs: dict[str, dict] = {}
    summary_by_sigma: dict[str, dict] = {}
    for sigma in sigmas:
        sigma_key = _safe_float(float(sigma))
        suffix_parts = [f"fourier_sigma_{sigma_key}"]
        if output_suffix:
            suffix_parts.append(output_suffix)
        run_out = run_pde_suite(
            pdes=pdes,
            seeds=seeds,
            profile_name=profile_name,
            architectures=("Fourier Features",),
            fourier_sigma=float(sigma),
            matched_optimizer_control=matched_optimizer_control,
            fourier_feature_ablation=fourier_feature_ablation,
            save_curves=save_curves,
            output_suffix="_".join(suffix_parts),
        )
        runs[str(float(sigma))] = {
            "sigma": float(sigma),
            "files": run_out["files"],
            "summary": run_out["summary"],
        }
        summary_by_sigma[str(float(sigma))] = {
            pde_name: pde_summary["Fourier Features"]["macro"]
            for pde_name, pde_summary in run_out["summary"].items()
        }

    suffix = f"_{output_suffix}" if output_suffix else ""
    outfile = OUT_DIR / f"pde_fourier_sigma_{profile_name}{suffix}.json"
    out = {
        "seeds": [int(seed) for seed in seeds],
        "pdes": pdes,
        "sigmas": [float(sigma) for sigma in sigmas],
        "profile": PROFILES[profile_name].__dict__,
        "matched_optimizer_control": bool(matched_optimizer_control),
        "fourier_feature_ablation": bool(fourier_feature_ablation),
        "runs": runs,
        "summary_by_sigma": summary_by_sigma,
        "files": {"results_json": outfile.as_posix()},
        "provenance": {
            "source": "experiment_pde_transfer.run_pde_fourier_sigma_sweep",
            "elapsed_seconds": float(time.time() - start_time),
            "note": "Each sigma entry also has a full pde_transfer JSON file with raw per-seed results.",
        },
    }
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {outfile}")
    return out


def write_pde_suite_svg(out: dict, path: Path) -> Path:
    """Write a dependency-light SVG summary of macro transfer advantages."""
    pdes = list(out["summary"].keys())
    architectures = out["architectures"]
    panel_w = 340
    panel_h = 310
    margin_l = 48
    margin_t = 54
    chart_w = 240
    chart_h = 170
    width = panel_w * max(1, len(pdes))
    height = panel_h

    all_values = []
    for pde in pdes:
        for arch in architectures:
            all_values.append(
                out["summary"][pde][arch]["macro"]["geometric_advantage"]["mean"]
            )
            all_values.append(
                out["summary"][pde][arch]["macro"]["control_advantage"]["mean"]
            )
    ymax = max(1.0, float(np.nanmax(np.asarray(all_values, dtype=float))) * 1.15)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}'
        '.title{font-size:16px;font-weight:700}.label{font-size:11px}'
        '.tick{font-size:10px;fill:#555}.legend{font-size:11px}</style>',
    ]

    for panel_idx, pde in enumerate(pdes):
        x0 = panel_idx * panel_w
        y0 = margin_t
        elements.append(
            f'<text x="{x0 + panel_w / 2:.1f}" y="24" text-anchor="middle" '
            f'class="title">{escape(pde)}</text>'
        )
        elements.append(
            f'<line x1="{x0 + margin_l}" y1="{y0}" x2="{x0 + margin_l}" '
            f'y2="{y0 + chart_h}" stroke="#333" stroke-width="1"/>'
        )
        elements.append(
            f'<line x1="{x0 + margin_l}" y1="{y0 + chart_h}" '
            f'x2="{x0 + margin_l + chart_w}" y2="{y0 + chart_h}" '
            f'stroke="#333" stroke-width="1"/>'
        )
        y_one = y0 + chart_h - chart_h / ymax
        elements.append(
            f'<line x1="{x0 + margin_l}" y1="{y_one:.1f}" '
            f'x2="{x0 + margin_l + chart_w}" y2="{y_one:.1f}" '
            f'stroke="#777" stroke-dasharray="4 4" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{x0 + margin_l - 8}" y="{y0 + chart_h + 4}" '
            f'text-anchor="end" class="tick">0</text>'
        )
        elements.append(
            f'<text x="{x0 + margin_l - 8}" y="{y_one + 4:.1f}" '
            f'text-anchor="end" class="tick">1x</text>'
        )
        elements.append(
            f'<text x="{x0 + margin_l - 8}" y="{y0 + 4}" '
            f'text-anchor="end" class="tick">{ymax:.1f}x</text>'
        )

        group_w = chart_w / len(architectures)
        bar_w = 18
        for arch_idx, arch in enumerate(architectures):
            center = x0 + margin_l + group_w * (arch_idx + 0.5)
            geo = out["summary"][pde][arch]["macro"]["geometric_advantage"]["mean"]
            ctrl = out["summary"][pde][arch]["macro"]["control_advantage"]["mean"]
            for value, dx, color, label in [
                (geo, -bar_w / 2 - 2, "#4682b4", "source"),
                (ctrl, 2, "#f08080", "control"),
            ]:
                bar_h = max(0.0, chart_h * float(value) / ymax)
                x = center + dx
                y = y0 + chart_h - bar_h
                elements.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" '
                    f'height="{bar_h:.1f}" fill="{color}">'
                    f'<title>{escape(pde)} {escape(arch)} {label}: {value:.3g}x</title>'
                    f'</rect>'
                )
            elements.append(
                f'<text x="{center:.1f}" y="{y0 + chart_h + 18}" '
                f'text-anchor="middle" class="label">{escape(arch)}</text>'
            )

        legend_y = y0 + chart_h + 48
        elements.append(
            f'<rect x="{x0 + margin_l}" y="{legend_y - 9}" width="10" height="10" fill="#4682b4"/>'
            f'<text x="{x0 + margin_l + 15}" y="{legend_y}" class="legend">source transfer</text>'
        )
        elements.append(
            f'<rect x="{x0 + margin_l + 126}" y="{legend_y - 9}" width="10" height="10" fill="#f08080"/>'
            f'<text x="{x0 + margin_l + 141}" y="{legend_y}" class="legend">control transfer</text>'
        )

    elements.append("</svg>")
    path.write_text("\n".join(elements), encoding="utf-8")
    return path


def main() -> dict:
    parser = argparse.ArgumentParser(description="1D PDE transfer suite for INR architectures.")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="quick",
        help="Compute profile. Use smoke for validation, paper for final sweeps.",
    )
    parser.add_argument(
        "--pdes",
        nargs="+",
        choices=["heat", "burgers", "nls"],
        default=["heat", "burgers"],
        help="PDE families to run.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=list(ARCH_NAMES),
        default=list(ARCH_NAMES),
    )
    parser.add_argument(
        "--fourier-sigma",
        type=float,
        default=10.0,
        help="Fourier feature scale for the ordinary PDE suite.",
    )
    parser.add_argument(
        "--matched-optimizer-control",
        action="store_true",
        help="Also train scratch baselines with the fine-tuning learning rate.",
    )
    parser.add_argument(
        "--fourier-feature-ablation",
        action="store_true",
        help="For Fourier features, separate source weight reuse from fixed projection reuse.",
    )
    parser.add_argument(
        "--save-curves",
        action="store_true",
        help="Store target-phase mini-batch loss curves in the JSON output.",
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Optional suffix appended to output file names.",
    )
    parser.add_argument(
        "--fourier-sigma-sweep",
        action="store_true",
        help="Run Fourier-only PDE sweeps over multiple sigma values.",
    )
    parser.add_argument(
        "--fourier-sigmas",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 5.0, 10.0],
        help="Sigma values used with --fourier-sigma-sweep.",
    )
    args = parser.parse_args()
    if args.fourier_sigma_sweep:
        return run_pde_fourier_sigma_sweep(
            pdes=args.pdes,
            sigmas=args.fourier_sigmas,
            seeds=args.seeds,
            profile_name=args.profile,
            matched_optimizer_control=args.matched_optimizer_control,
            fourier_feature_ablation=args.fourier_feature_ablation,
            save_curves=args.save_curves,
            output_suffix=args.output_suffix,
        )
    return run_pde_suite(
        pdes=args.pdes,
        seeds=args.seeds,
        profile_name=args.profile,
        architectures=tuple(args.architectures),
        fourier_sigma=args.fourier_sigma,
        matched_optimizer_control=args.matched_optimizer_control,
        fourier_feature_ablation=args.fourier_feature_ablation,
        save_curves=args.save_curves,
        output_suffix=args.output_suffix,
    )


if __name__ == "__main__":
    main()
