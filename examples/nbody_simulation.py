"""
N-Body Gravitational Simulation
GPU-accelerated particle simulation using PyTorch
"""

import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Tuple


class NBodySimulator:
    def __init__(self, n_particles: int = 1000, device: str = "cuda:0"):
        self.n = n_particles
        self.device = device
        self.G = 6.67430e-11  # Gravitational constant
        self.softening = 0.1  # Prevent singularity
        
        # Initialize particles
        self.positions = None
        self.velocities = None
        self.masses = None
        self.history = []
        
        self._initialize_particles()
    
    def _initialize_particles(self):
        """Initialize particle positions, velocities, and masses"""
        print(f"[*] Initializing {self.n} particles on {self.device}")
        
        # Random positions in 3D space [-10, 10]
        self.positions = torch.randn(self.n, 3, device=self.device) * 10
        
        # Initial velocities (small random)
        self.velocities = torch.randn(self.n, 3, device=self.device) * 0.1
        
        # Random masses [1, 10]
        self.masses = torch.rand(self.n, device=self.device) * 9 + 1
        
    def compute_accelerations(self) -> torch.Tensor:
        """Compute gravitational acceleration for all particles (O(n^2))"""
        # Vectorized pairwise computation
        # Shape: (n, 1, 3) - (1, n, 3) = (n, n, 3)
        diff = self.positions.unsqueeze(1) - self.positions.unsqueeze(0)
        
        # Distance matrix with softening
        dist_sq = (diff ** 2).sum(dim=-1) + self.softening ** 2
        dist = torch.sqrt(dist_sq)
        
        # Gravitational force: F = G * m1 * m2 / r^2
        # Acceleration: a = F / m1 = G * m2 / r^2
        force_magnitude = self.G * self.masses.unsqueeze(0) / dist_sq
        
        # Direction (normalized)
        direction = diff / dist.unsqueeze(-1)
        
        # Acceleration vectors
        accelerations = (force_magnitude.unsqueeze(-1) * direction).sum(dim=1)
        
        return accelerations
    
    def step(self, dt: float = 0.01):
        """Advance simulation by one timestep using leapfrog integration"""
        # Compute accelerations
        acc = self.compute_accelerations()
        
        # Update velocities (half step)
        self.velocities += acc * dt / 2
        
        # Update positions
        self.positions += self.velocities * dt
        
        # Recompute accelerations
        acc = self.compute_accelerations()
        
        # Update velocities (second half step)
        self.velocities += acc * dt / 2
    
    def run(self, timesteps: int = 100, dt: float = 0.01, save_every: int = 10):
        """Run simulation for specified timesteps"""
        print(f"[*] Running simulation: {timesteps} steps, dt={dt}")
        
        start_time = time.time()
        
        for t in range(timesteps):
            self.step(dt)
            
            if t % save_every == 0:
                # Save snapshot for visualization
                self.history.append(self.positions.cpu().numpy().copy())
            
            if (t + 1) % 100 == 0:
                print(f"    Step {t+1}/{timesteps}")
        
        elapsed = time.time() - start_time
        steps_per_sec = timesteps / elapsed
        
        print(f"[✓] Simulation complete")
        print(f"    Time: {elapsed:.2f}s")
        print(f"    Speed: {steps_per_sec:.2f} steps/sec")
        print(f"    Particles: {self.n}")
        
        return elapsed
    
    def compute_energy(self) -> Tuple[float, float]:
        """Compute total kinetic and potential energy"""
        # Kinetic energy: KE = 0.5 * m * v^2
        ke = 0.5 * (self.masses * (self.velocities ** 2).sum(dim=1)).sum()
        
        # Potential energy: PE = -G * m1 * m2 / r
        diff = self.positions.unsqueeze(1) - self.positions.unsqueeze(0)
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + self.softening ** 2)
        
        # Upper triangle only (avoid double counting)
        mass_prod = self.masses.unsqueeze(0) * self.masses.unsqueeze(1)
        pe = -self.G * (mass_prod / dist).triu(diagonal=1).sum()
        
        return ke.item(), pe.item()
    
    def visualize(self, save_path: str = None):
        """Create 3D visualization of final state"""
        if not self.history:
            print("[!] No history to visualize")
            return
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot final positions
        final = self.history[-1]
        masses_cpu = self.masses.cpu().numpy()
        
        scatter = ax.scatter(
            final[:, 0], final[:, 1], final[:, 2],
            c=masses_cpu, cmap='viridis', s=masses_cpu * 5,
            alpha=0.6
        )
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'N-Body Simulation ({self.n} particles)')
        plt.colorbar(scatter, label='Mass')
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[✓] Saved visualization to {save_path}")
        else:
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="N-Body Gravitational Simulation")
    parser.add_argument("--particles", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--output", default="nbody_result.png")
    
    args = parser.parse_args()
    
    print("[*] N-Body Simulation (GPU-Accelerated)")
    
    if torch.cuda.is_available():
        print(f"[*] Device: {torch.cuda.get_device_name()}")
    else:
        print("[!] CUDA not available, using CPU")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim = NBodySimulator(n_particles=args.particles, device=device)
    
    # Run simulation
    sim.run(timesteps=args.timesteps, dt=args.dt)
    
    # Energy check
    ke, pe = sim.compute_energy()
    print(f"[*] Final Energy: KE={ke:.2e}, PE={pe:.2e}, Total={ke+pe:.2e}")
    
    # Visualize
    sim.visualize(save_path=args.output)


if __name__ == "__main__":
    main()
