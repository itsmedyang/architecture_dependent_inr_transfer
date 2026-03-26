"""
experiment_2d_elliptic.py
=========================
2D toy parameter space: (x, y) parameterizes a family of
exponentially damped cosine modes.

Map: Phi: (x, y) -> (c_1, c_2, c_3) where c_n = exp(-pi*n^2*y) * cos(2*pi*n*x)

This is NOT an elliptic curve moduli space or a modular form.
The parameter rectangle [-0.5,0.5] x [0.1,2.0] is not a fundamental
domain of SL(2,Z).
"""

import sys
import copy
import math
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("experiments") / "2d_elliptic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SOURCE_2D = (0.0, 0.5)
TARGETS_2D = {
    "dx_only": (0.1, 0.5),
    "dy_only": (0.0, 0.6),
    "both": (0.1, 0.6),
}


def heat_kernel_coeffs_2d(x_coord, y_coord, n_max=3):
    """Compute coefficients for the 2D toy parameter family."""
    x, y = x_coord, y_coord
    coeffs = []
    for n in range(1, n_max + 1):
        magnitude = np.exp(-np.pi * n**2 * y)
        phase = np.cos(2 * np.pi * n * x)
        c_n = magnitude * phase
        coeffs.append(c_n)
    return np.array(coeffs)


def geometric_target_2d(x_coord, y_coord):
    """Closed-form geometric target used in the 2D toy family."""
    def target_fn(x):
        c = heat_kernel_coeffs_2d(x_coord, y_coord)
        return (
            c[0] * torch.cos(2 * np.pi * x)
            + c[1] * torch.cos(4 * np.pi * x)
            + c[2] * torch.cos(6 * np.pi * x)
        )

    return target_fn


def random_target_2d(x_coord, y_coord, seed):
    """Spectrally matched random target for the 2D toy family."""
    def target_fn(x):
        c = heat_kernel_coeffs_2d(x_coord, y_coord)
        y_geo = (
            c[0] * torch.cos(2 * np.pi * x)
            + c[1] * torch.cos(4 * np.pi * x)
            + c[2] * torch.cos(6 * np.pi * x)
        )
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        y_fft = torch.fft.rfft(y_geo.squeeze(1))
        phases = torch.rand(y_fft.size(0) - 1, device=y_geo.device) * 2 * np.pi
        complex_phases = torch.polar(torch.ones_like(phases), phases)
        y_fft_rand = torch.cat([y_fft[0:1], y_fft[1:] * complex_phases])
        y_rand = torch.fft.irfft(y_fft_rand, n=y_geo.size(0)).unsqueeze(1)
        y_out = (y_rand - y_rand.mean()) / (y_rand.std() + 1e-8)
        y_out = y_out * y_geo.std() + y_geo.mean()
        return y_out

    return target_fn


class SirenLayer(nn.Module):
    """Single SIREN layer with proper initialization (Sitzmann et al. 2020)."""
    def __init__(self, in_features, out_features, omega_0=1.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN with proper initialization matching experiment_1d.py."""
    def __init__(self, hidden_features=128):
        super().__init__()
        layers = []
        layers.append(SirenLayer(1, hidden_features, omega_0=30.0, is_first=True))
        for _ in range(2):
            layers.append(SirenLayer(hidden_features, hidden_features, omega_0=1.0))
        final = nn.Linear(hidden_features, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_features)
            final.weight.uniform_(-bound, bound)
            final.bias.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.ModuleList(layers)
        
    def forward(self, x):
        for layer in self.net:
            if isinstance(layer, SirenLayer):
                x = layer(x)
            else:
                x = layer(x)
        return x


def train_model(target_fn, model=None, epochs=1000, lr=1e-3, seed=None):
    """Train SIREN on target function.
    
    Parameters
    ----------
    target_fn : callable
        Function that takes x and returns target y
    model : SIREN, optional
        Existing model to fine-tune. If None, creates new model.
    epochs : int
        Number of training epochs
    lr : float
        Learning rate
    
    Returns
    -------
    model : SIREN
        Trained model
    losses : list
        Loss history
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if model is None:
        model = SIREN().to(DEVICE)
    opt = Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    x = torch.linspace(-1, 1, 500).unsqueeze(1).to(DEVICE)
    y_target = target_fn(x)
    
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y_target)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    
    return model, losses


def extract_fourier_coeffs(model, n_max=3):
    """Extract first n Fourier coefficients from trained model."""
    x = torch.linspace(-1, 1, 1000).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        y = model(x).cpu().numpy().flatten()
    
    # Compute Fourier coefficients
    coeffs = []
    x_np = x.cpu().numpy().flatten()
    for n in range(1, n_max + 1):
        c = np.trapz(y * np.cos(2 * np.pi * n * x_np), x_np)
        coeffs.append(c)
    return np.array(coeffs)


def experiment_2d_surface():
    """Map the 2D toy parameter space to 3D coefficient space."""
    print("="*60)
    print("2D Toy Parameter Space: Computing surface Phi(x,y) -> (c1,c2,c3)")
    print("="*60)
    
    # Grid in parameter space
    x_vals = np.linspace(-0.5, 0.5, 30)
    y_vals = np.linspace(0.1, 2.0, 30)
    X, Y = np.meshgrid(x_vals, y_vals)
    
    C1 = np.zeros_like(X)
    C2 = np.zeros_like(X)
    C3 = np.zeros_like(X)
    
    print("Computing coefficients...")
    for i in range(len(y_vals)):
        for j in range(len(x_vals)):
            c = heat_kernel_coeffs_2d(X[i,j], Y[i,j])
            C1[i,j] = c[0]
            C2[i,j] = c[1]
            C3[i,j] = c[2]
        if i % 5 == 0:
            print(f"  Progress: {i}/{len(y_vals)}")
    
    # Plot 3D surface
    fig = plt.figure(figsize=(16, 6))
    
    # 3D surface
    ax1 = fig.add_subplot(131, projection='3d')
    surf = ax1.plot_surface(C1, C2, C3, facecolors=plt.cm.viridis(Y/Y.max()),
                            alpha=0.8, edgecolor='none')
    ax1.set_xlabel('c1')
    ax1.set_ylabel('c2')
    ax1.set_zlabel('c3')
    ax1.set_title('Surface: Phi(x,y) -> (c1,c2,c3)')
    
    # Parameter-space domain
    ax2 = fig.add_subplot(132)
    im = ax2.contourf(X, Y, C1, levels=20, cmap='RdBu_r')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_title('Domain (colored by c1)')
    plt.colorbar(im, ax=ax2)
    
    # Fibers at constant y
    ax3 = fig.add_subplot(133)
    y_slices = [0.2, 0.5, 1.0, 1.5]
    colors = plt.cm.viridis(np.linspace(0, 1, len(y_slices)))
    for y_val, color in zip(y_slices, colors):
        y_idx = np.argmin(np.abs(Y[:,0] - y_val))
        ax3.plot(C1[y_idx,:], C2[y_idx,:], 'o-', color=color, 
                markersize=3, label=f'y={Y[y_idx,0]:.2f}')
    ax3.set_xlabel('c1')
    ax3.set_ylabel('c2')
    ax3.set_title('Fibers at constant y')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / '2d_surface.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {OUT_DIR / '2d_surface.png'}")
    plt.show()
    
    return X, Y, C1, C2, C3


def experiment_fiber_analysis():
    """Analyze fiber structure: Phi^{-1}(c1,c2,c3)."""
    print("\n" + "="*60)
    print("Fiber Structure Analysis")
    print("="*60)
    
    # Target points
    targets = [
        (0.15, 0.02, 0.005),
        (-0.1, 0.01, -0.002),
        (0.05, 0.001, 0.0001),
        (0.0, 0.0, 0.0)  # Origin (limit)
    ]
    
    x_vals = np.linspace(-0.5, 0.5, 200)
    y_vals = np.linspace(0.05, 3.0, 200)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, (c1_t, c2_t, c3_t) in enumerate(targets):
        ax = axes[idx]
        
        # Compute distance to target
        distance = np.zeros((len(y_vals), len(x_vals)))
        for i, y in enumerate(y_vals):
            for j, x in enumerate(x_vals):
                c = heat_kernel_coeffs_2d(x, y)
                dist = np.sqrt((c[0]-c1_t)**2 + (c[1]-c2_t)**2 + (c[2]-c3_t)**2)
                distance[i, j] = dist
        
        # Plot preimage
        X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
        levels = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
        cs = ax.contour(X_grid, Y_grid, distance, levels=levels, cmap='viridis_r')
        ax.clabel(cs, inline=True, fontsize=8)
        
        # Mark minimum
        min_idx = np.unravel_index(np.argmin(distance), distance.shape)
        min_x, min_y = x_vals[min_idx[1]], y_vals[min_idx[0]]
        ax.plot(min_x, min_y, 'r*', markersize=15)
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(f'Phi^-1({c1_t}, {c2_t}, {c3_t})')
        ax.grid(True, alpha=0.3)
        
        print(f"\nTarget {idx+1}: ({c1_t}, {c2_t}, {c3_t})")
        print(f"  Closest point: (x, y) = ({min_x:.4f}, {min_y:.4f})")
        print(f"  Minimum distance: {np.min(distance):.6f}")
        if np.min(distance) < 0.01:
            print(f"  -> Fiber is approximately 0-dimensional (isolated point)")
        else:
            print(f"  -> Point is far from surface")
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fiber_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved: {OUT_DIR / 'fiber_analysis.png'}")
    plt.show()


def experiment_transfer_2d(base_seed=42):
    """Test transfer learning in the 2D toy parameter space."""
    print("\n" + "="*60)
    print("2D Transfer Learning Experiment")
    print("="*60)
    
    # Source and target points in parameter space
    source = SOURCE_2D
    targets = list(TARGETS_2D.values())
    
    # Train source model
    print(f"Training source model at point = {source}")
    model_source, _ = train_model(geometric_target_2d(*source), epochs=1500, seed=base_seed)
    
    results = []
    for idx, target in enumerate(targets):
        print(f"\nTransferring to point = {target}")
        
        target_fn = geometric_target_2d(target[0], target[1])

        # Transfer - use deep copy to avoid mutating the source model
        model_transfer = copy.deepcopy(model_source)
        _, losses_transfer = train_model(
            target_fn, model=model_transfer, epochs=300, lr=1e-4, seed=base_seed + 100 + idx
        )
        
        # From scratch
        _, losses_scratch = train_model(
            target_fn, epochs=300, lr=1e-3, seed=base_seed + 1000 + idx
        )
        
        advantage = losses_scratch[-1] / (losses_transfer[-1] + 1e-10)
        results.append({
            'target': target,
            'advantage': advantage,
            'delta_x': abs(target[0] - source[0]),
            'delta_y': abs(target[1] - source[1])
        })
        
        print(f"  Transfer advantage: {advantage:.2f}x")
    
    # ── Random control ──
    print("\n" + "="*60)
    print("2D Random Control")
    print("="*60)
    
    # Pre-train on random source (independent seed)
    model_source_rnd, _ = train_model(
        random_target_2d(source[0], source[1], seed=base_seed),
        epochs=1500,
        seed=base_seed + 2000,
    )
    
    random_results = []
    for idx, target in enumerate(targets):
        print(f"\nRandom transfer to point = {target}")
        target_seed = base_seed + 10000 + idx
        rnd_target_fn = random_target_2d(target[0], target[1], seed=target_seed)
        model_transfer_rnd = copy.deepcopy(model_source_rnd)
        _, losses_tr = train_model(
            rnd_target_fn, model=model_transfer_rnd, epochs=300, lr=1e-4, seed=base_seed + 3000 + idx
        )
        _, losses_sc = train_model(
            rnd_target_fn, epochs=300, lr=1e-3, seed=base_seed + 4000 + idx
        )
        adv_rnd = losses_sc[-1] / (losses_tr[-1] + 1e-10)
        random_results.append({
            'target': target,
            'advantage': adv_rnd,
            'target_seed': target_seed,
        })
        print(f"  Random transfer advantage: {adv_rnd:.2f}x")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: 2D Transfer Learning")
    print("="*60)
    summary = []
    for r, rr in zip(results, random_results):
        ratio = r['advantage'] / (rr['advantage'] + 1e-10)
        record = {
            'target': list(r['target']),
            'delta_x': float(r['delta_x']),
            'delta_y': float(r['delta_y']),
            'geometric_advantage': float(r['advantage']),
            'random_advantage': float(rr['advantage']),
            'ratio': float(ratio),
            'base_seed': int(base_seed),
            'random_source_target_seed': int(base_seed),
            'random_target_seed': int(rr['target_seed']),
        }
        summary.append(record)
        print(f"Target {r['target']}: dx={r['delta_x']:.2f}, dy={r['delta_y']:.2f} -> "
              f"Geo={r['advantage']:.2f}x  Rnd={rr['advantage']:.2f}x  Ratio={ratio:.1f}x")

    payload = {
        'device': DEVICE,
        'source': list(source),
        'targets': [list(t) for t in targets],
        'geometric_results': [
            {
                'target': list(r['target']),
                'advantage': float(r['advantage']),
                'delta_x': float(r['delta_x']),
                'delta_y': float(r['delta_y']),
            }
            for r in results
        ],
        'random_results': [
            {
                'target': list(r['target']),
                'advantage': float(r['advantage']),
            }
            for r in random_results
        ],
        'summary': summary,
        'provenance': {
            'source': 'experiment_2d_elliptic.experiment_transfer_2d',
            'description': 'Single-seed pilot 2D transfer and random-control experiment',
            'base_seed': int(base_seed),
        },
    }
    out_file = OUT_DIR / 'transfer_results.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {out_file}")

    return payload

def main():
    print("="*60)
    print("2D TOY PARAMETER SPACE EXPERIMENTS")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Output: {OUT_DIR}")
    
    # Experiment 1: Surface visualization
    X, Y, C1, C2, C3 = experiment_2d_surface()
    
    # Experiment 2: Fiber structure
    experiment_fiber_analysis()
    
    # Experiment 3: Transfer learning in 2D (geometric + random control)
    transfer_results = experiment_transfer_2d()
    
    print("\n" + "="*60)
    print("All experiments complete!")
    print("="*60)

    return {
        'surface_plot': str((OUT_DIR / '2d_surface.png').as_posix()),
        'fiber_plot': str((OUT_DIR / 'fiber_analysis.png').as_posix()),
        'transfer_results': transfer_results,
        'transfer_json': str((OUT_DIR / 'transfer_results.json').as_posix()),
    }


if __name__ == "__main__":
    main()
