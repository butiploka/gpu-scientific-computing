"""
2D Heat Equation Solver
GPU-accelerated PDE solver using finite difference method
"""

import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt


class HeatEquationSolver:
    def __init__(self, grid_size: int = 512, device: str = "cuda:0"):
        self.n = grid_size
        self.device = device
        
        # Physical parameters
        self.alpha = 0.01  # Thermal diffusivity
        self.dx = 1.0 / (grid_size - 1)
        self.dy = 1.0 / (grid_size - 1)
        
        # Stability condition for explicit method
        self.dt = 0.25 * min(self.dx, self.dy)**2 / self.alpha
        
        # Temperature grid
        self.u = None
        self.history = []
        
        self._initialize_grid()
    
    def _initialize_grid(self):
        """Initialize temperature distribution"""
        print(f"[*] Initializing {self.n}x{self.n} grid on {self.device}")
        
        # Start with zero temperature
        self.u = torch.zeros(self.n, self.n, device=self.device)
        
        # Hot spot in center
        center = self.n // 2
        radius = self.n // 8
        y, x = torch.meshgrid(
            torch.arange(self.n, device=self.device),
            torch.arange(self.n, device=self.device),
            indexing='ij'
        )
        
        dist_sq = (x - center)**2 + (y - center)**2
        self.u[dist_sq <= radius**2] = 100.0
        
        # Boundary conditions (keep edges at 0)
        self.u[0, :] = 0
        self.u[-1, :] = 0
        self.u[:, 0] = 0
        self.u[:, -1] = 0
    
    def step(self):
        """Advance one timestep using explicit finite difference"""
        # Compute Laplacian using 5-point stencil
        u_xx = (
            self.u[2:, 1:-1] - 2*self.u[1:-1, 1:-1] + self.u[:-2, 1:-1]
        ) / (self.dx ** 2)
        
        u_yy = (
            self.u[1:-1, 2:] - 2*self.u[1:-1, 1:-1] + self.u[1:-1, :-2]
        ) / (self.dy ** 2)
        
        laplacian = u_xx + u_yy
        
        # Update interior points
        self.u[1:-1, 1:-1] += self.dt * self.alpha * laplacian
        
        # Boundary conditions remain fixed at 0
    
    def solve(self, max_iterations: int = 1000, save_every: int = 100):
        """Solve heat equation for specified iterations"""
        print(f"[*] Solving heat equation: {max_iterations} iterations")
        print(f"    Grid: {self.n}x{self.n}, dt={self.dt:.6f}")
        
        start_time = time.time()
        
        for i in range(max_iterations):
            self.step()
            
            if i % save_every == 0:
                # Save snapshot
                self.history.append(self.u.cpu().numpy().copy())
            
            if (i + 1) % 100 == 0:
                max_temp = self.u.max().item()
                print(f"    Iteration {i+1}/{max_iterations}, Max T={max_temp:.2f}")
        
        elapsed = time.time() - start_time
        iters_per_sec = max_iterations / elapsed
        
        print(f"[✓] Solve complete")
        print(f"    Time: {elapsed:.2f}s")
        print(f"    Speed: {iters_per_sec:.2f} iterations/sec")
        print(f"    Grid points: {self.n * self.n:,}")
        
        return self.u.cpu().numpy()
    
    def plot_result(self, save_path: str = None):
        """Plot temperature distribution"""
        if not self.history:
            print("[!] No history to plot")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Initial, middle, final states
        snapshots = [
            (self.history[0], "Initial"),
            (self.history[len(self.history)//2], "Middle"),
            (self.history[-1], "Final")
        ]
        
        for ax, (data, title) in zip(axes, snapshots):
            im = ax.imshow(data, cmap='hot', interpolation='bilinear')
            ax.set_title(title)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            plt.colorbar(im, ax=ax, label='Temperature')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[✓] Saved plot to {save_path}")
        else:
            plt.show()


def benchmark_solver(grid_sizes: list = [128, 256, 512, 1024]):
    """Benchmark solver performance at different grid sizes"""
    print("[*] Running Heat Equation Benchmark")
    print("="*60)
    
    results = []
    
    for n in grid_sizes:
        print(f"\n[*] Grid size: {n}x{n}")
        
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            solver = HeatEquationSolver(grid_size=n, device=device)
            
            # Run for fixed number of iterations
            iterations = 500
            start = time.time()
            solver.solve(max_iterations=iterations, save_every=iterations+1)
            elapsed = time.time() - start
            
            iters_per_sec = iterations / elapsed
            grid_points = n * n
            
            results.append({
                "grid_size": n,
                "grid_points": grid_points,
                "time_sec": elapsed,
                "iters_per_sec": iters_per_sec,
                "points_per_sec": grid_points * iters_per_sec
            })
            
            print(f"    {iters_per_sec:.2f} iters/sec")
            print(f"    {results[-1]['points_per_sec']/1e6:.2f} M points/sec")
            
        except RuntimeError as e:
            print(f"    [!] Failed: {e}")
    
    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    print(f"{'Grid':<10} {'Points':<12} {'Time(s)':<10} {'Iters/s':<12} {'Mpts/s':<10}")
    print("-"*60)
    
    for r in results:
        print(
            f"{r['grid_size']:<10} "
            f"{r['grid_points']:<12,} "
            f"{r['time_sec']:<10.2f} "
            f"{r['iters_per_sec']:<12.2f} "
            f"{r['points_per_sec']/1e6:<10.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Heat Equation Solver")
    parser.add_argument("--grid-size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", default="heat_result.png")
    
    args = parser.parse_args()
    
    print("[*] 2D Heat Equation Solver (GPU-Accelerated)")
    
    if torch.cuda.is_available():
        print(f"[*] Device: {torch.cuda.get_device_name()}")
    else:
        print("[!] CUDA not available, using CPU")
    
    if args.benchmark:
        benchmark_solver()
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        solver = HeatEquationSolver(grid_size=args.grid_size, device=device)
        solver.solve(max_iterations=args.iterations, save_every=args.iterations//10)
        solver.plot_result(save_path=args.output)


if __name__ == "__main__":
    main()
