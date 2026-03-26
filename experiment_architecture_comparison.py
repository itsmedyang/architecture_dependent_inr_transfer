"""
experiment_architecture_comparison.py
=====================================
Compare transfer learning across different architectures.

Architectures:
- SIREN (sinusoidal, with proper SIREN initialization)
- ReLU MLP
- Fourier Feature Network
"""

import sys
import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt
from pathlib import Path
import copy

from seed_utils import stable_int_seed

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("experiments") / "architecture_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_geometric_data(t, n_samples=1000):
    """1D conifold surrogate."""
    x = torch.linspace(-1, 1, n_samples).unsqueeze(1).to(DEVICE)
    y = torch.sqrt(x**2 + t**2)
    return x, y


def get_random_data(t, seed=42):
    """Spectrally matched random field."""
    torch.manual_seed(stable_int_seed("arch_random", float(t), int(seed)))
    x = torch.linspace(-1, 1, 1000).unsqueeze(1).to(DEVICE)
    y_geom = torch.sqrt(x**2 + t**2)
    
    y_fft = torch.fft.rfft(y_geom.squeeze(1))
    phases = torch.rand(y_fft.size(0) - 1, device=DEVICE) * 2 * np.pi
    complex_phases = torch.polar(torch.ones_like(phases), phases)
    y_fft_rand = torch.cat([y_fft[0:1], y_fft[1:] * complex_phases])
    y_rand = torch.fft.irfft(y_fft_rand, n=1000).unsqueeze(1)
    
    y = (y_rand - y_rand.mean()) / (y_rand.std() + 1e-8)
    y = y * y_geom.std() + y_geom.mean()
    return x, y


# Architecture definitions

class SirenLayer(nn.Module):
    """Single SIREN layer with proper initialization (Sitzmann et al. 2020)."""
    def __init__(self, in_features, out_features, omega_0=1.0, is_first=False, init_scale=1.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.init_scale = float(init_scale)
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega_0
            bound *= self.init_scale
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN with configurable depth/width and first-layer frequency."""
    def __init__(
        self,
        hidden=128,
        depth=3,
        first_omega_0=30.0,
        hidden_omega_0=1.0,
        first_init_scale=1.0,
        hidden_init_scale=1.0,
        final_init_scale=1.0,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        layers = []
        layers.append(
            SirenLayer(
                1,
                hidden,
                omega_0=first_omega_0,
                is_first=True,
                init_scale=first_init_scale,
            )
        )
        for _ in range(depth - 1):
            layers.append(
                SirenLayer(
                    hidden,
                    hidden,
                    omega_0=hidden_omega_0,
                    init_scale=hidden_init_scale,
                )
            )
        final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden) * float(final_init_scale)
            final.weight.uniform_(-bound, bound)
            final.bias.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.ModuleList(layers)

    def forward(self, x):
        for i, layer in enumerate(self.net):
            if isinstance(layer, SirenLayer):
                x = layer(x)
            else:
                x = layer(x)
        return x


class ReLU_MLP(nn.Module):
    def __init__(self, hidden=128, depth=3):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        layers = [nn.Linear(1, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)


class FourierFeatureNet(nn.Module):
    def __init__(self, hidden=128, depth=3, n_fourier=64, sigma=10.0):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.sigma = float(sigma)
        self.register_buffer("B", torch.randn(1, n_fourier) * self.sigma)
        layers = [nn.Linear(2*n_fourier, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        proj = x @ self.B.to(x.device)
        # Match the Tancik et al. convention and the NS implementation.
        features = torch.cat(
            [torch.sin(2.0 * math.pi * proj), torch.cos(2.0 * math.pi * proj)],
            dim=-1,
        )
        return self.net(features)


def train_model(model, x, y, epochs=1000, lr=1e-3):
    """Train a model."""
    opt = Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        history.append(loss.item())
    
    return history


def transfer_experiment(arch_name, model_class, seed=42, target_type='geometric'):
    """Run transfer experiment for one architecture.
    
    Parameters
    ----------
    arch_name : str
        Name of the architecture
    model_class : class
        Model class to instantiate
    seed : int
        Random seed
    target_type : str
        'geometric' or 'random' - type of target function
    
    Returns
    -------
    dict with transfer advantage and loss histories
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"\n{'='*60}")
    print(f"Architecture: {arch_name} | Target: {target_type}")
    print(f"{'='*60}")
    
    t_source, t_target = 0.5, 0.55
    pre_epochs, ft_epochs = 1500, 300
    
    # Pre-train on source
    print(f"Pre-training on t={t_source}...")
    model_base = model_class().to(DEVICE)
    
    if target_type == 'geometric':
        x_s, y_s = get_geometric_data(t_source)
    else:
        # Use independent seed for source random target
        x_s, y_s = get_random_data(t_source, seed=seed)
    
    train_model(model_base, x_s, y_s, epochs=pre_epochs)
    
    # Fine-tune to target
    print(f"Fine-tuning to t={t_target}...")
    model_ft = copy.deepcopy(model_base)
    
    if target_type == 'geometric':
        x_t, y_t = get_geometric_data(t_target)
    else:
        # CRITICAL: Use DIFFERENT seed for target to ensure independence
        x_t, y_t = get_random_data(t_target, seed=seed + 10000)
    
    losses_ft = train_model(model_ft, x_t, y_t, epochs=ft_epochs, lr=1e-4)
    
    # From scratch
    print("Training from scratch...")
    model_scratch = model_class().to(DEVICE)
    losses_scratch = train_model(model_scratch, x_t, y_t, epochs=ft_epochs, lr=1e-3)
    
    # Compute advantage
    advantage = losses_scratch[-1] / (losses_ft[-1] + 1e-10)
    print(f"Transfer advantage ({target_type}): {advantage:.2f}x")
    
    return {
        'architecture': arch_name,
        'target_type': target_type,
        'advantage': advantage,
        'losses_ft': losses_ft,
        'losses_scratch': losses_scratch
    }


def run_full_comparison(architectures, seed=42):
    """Run full comparison with both geometric and random targets.
    
    Returns
    -------
    dict mapping architecture names to {'geometric': result, 'random': result}
    """
    results = {}
    
    for name, model_class in architectures:
        results[name] = {
            'geometric': transfer_experiment(name, model_class, seed=seed, target_type='geometric'),
            'random': transfer_experiment(name, model_class, seed=seed, target_type='random')
        }
    
    return results


def main():
    print("="*60)
    print("ARCHITECTURE COMPARISON")
    print("="*60)
    print(f"Device: {DEVICE}")
    
    architectures = [
        ('SIREN', SIREN),
        ('ReLU_MLP', ReLU_MLP),
        ('Fourier Features', FourierFeatureNet)
    ]
    
    # Run full comparison with both geometric and random targets
    results = run_full_comparison(architectures, seed=42)
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart comparing geometric vs random
    ax1 = axes[0]
    names = list(results.keys())
    x = np.arange(len(names))
    width = 0.35
    
    geo_advantages = [results[name]['geometric']['advantage'] for name in names]
    rand_advantages = [results[name]['random']['advantage'] for name in names]
    
    bars1 = ax1.bar(x - width/2, geo_advantages, width, label='Geometric', 
                    color='steelblue', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, rand_advantages, width, label='Random', 
                    color='coral', edgecolor='black', linewidth=1.5)
    
    ax1.set_ylabel('Transfer Advantage ($A_{transfer}$)', fontsize=12)
    ax1.set_title('Architecture Comparison: Geometric vs Random Targets', fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='No advantage')
    ax1.legend()
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}×',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Loss curves (geometric only for clarity)
    ax2 = axes[1]
    colors = ['steelblue', 'coral', 'mediumseagreen']
    for (name, data), color in zip(results.items(), colors):
        r = data['geometric']
        ax2.plot(r['losses_ft'], label=f"{name} (transfer)", 
                color=color, linewidth=2)
        ax2.plot(r['losses_scratch'], '--', label=f"{name} (scratch)", 
                color=color, linewidth=1.5, alpha=0.7)
    
    ax2.set_xlabel('Fine-tuning Epochs', fontsize=12)
    ax2.set_ylabel('MSE Loss', fontsize=12)
    ax2.set_title('Convergence: Transfer vs Scratch (Geometric)', fontsize=13)
    ax2.set_yscale('log')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'architecture_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved: {OUT_DIR / 'architecture_comparison.png'}")
    
    # Print summary table
    print("\n" + "="*70)
    print("RESULTS TABLE (matches main_final.tex Table 2)")
    print("="*70)
    print(f"{'Architecture':<20} {'Geometric':>12} {'Random':>12} {'Ratio':>12}")
    print("-"*70)
    
    for name in names:
        geo = results[name]['geometric']['advantage']
        rand = results[name]['random']['advantage']
        ratio = geo / rand
        print(f"{name:<20} {geo:>11.1f}× {rand:>11.1f}× {ratio:>11.2f}×")
    
    print("="*70)
    
    # Find best architecture
    best_geo = max(results.items(), key=lambda x: x[1]['geometric']['advantage'])
    best_ratio = max(results.items(), 
                     key=lambda x: x[1]['geometric']['advantage'] / x[1]['random']['advantage'])
    
    print(f"\nBest absolute transfer: {best_geo[0]} ({best_geo[1]['geometric']['advantage']:.2f}×)")
    print(f"Best geometric/random ratio: {best_ratio[0]} ({best_ratio[1]['geometric']['advantage']/best_ratio[1]['random']['advantage']:.2f}×)")
    
    return results


if __name__ == "__main__":
    main()
