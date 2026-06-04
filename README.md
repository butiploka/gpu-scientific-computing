# GPU-Accelerated Scientific Computing Toolkit

Educational framework for parallel scientific computing on AMD GPUs using ROCm. Includes practical examples, tutorials, and performance benchmarks for computational physics, numerical methods, and data analysis.

## Overview

This toolkit provides GPU-accelerated implementations of common scientific computing algorithms optimized for AMD Instinct GPUs (MI300, MI300X) and RDNA architectures.

## Features

### Numerical Methods
- **Linear Algebra** — Matrix operations, eigenvalue solvers, SVD
- **Differential Equations** — ODE/PDE solvers with GPU parallelization
- **FFT & Signal Processing** — Fast Fourier transforms, convolution
- **Monte Carlo Simulations** — Random sampling, statistical analysis

### Performance Optimization
- **Memory Management** — Efficient GPU memory allocation patterns
- **Kernel Optimization** — ROCm kernel tuning examples
- **Multi-GPU** — Data parallelism across multiple devices
- **Mixed Precision** — FP16/FP32/FP64 performance comparisons

### Educational Content
- **Tutorials** — Step-by-step guides from basic to advanced
- **Benchmarks** — Performance comparisons vs CPU implementations
- **Visualization** — Result plotting and analysis tools

## Quick Start

```bash
git clone https://github.com/yourusername/gpu-scientific-computing.git
cd gpu-scientific-computing
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run N-body simulation
python examples/nbody_simulation.py --particles 10000

# Solve heat equation
python examples/heat_equation.py --grid-size 1024

# FFT benchmark
python benchmarks/fft_benchmark.py
```

## Examples

### N-Body Simulation (Gravitational)
```python
from gpu_sci import NBodySimulator

sim = NBodySimulator(n_particles=10000, device="cuda")
sim.run(timesteps=1000)
sim.visualize()
```

### Heat Equation Solver
```python
from gpu_sci import HeatEquationSolver

solver = HeatEquationSolver(grid_size=1024, device="cuda")
solution = solver.solve(max_iterations=1000)
solver.plot_result()
```

## Hardware Support

- AMD Instinct MI300X / MI300
- AMD Radeon RX 7900 XTX / XT
- Any ROCm-compatible GPU

## Requirements

- ROCm 6.0+
- Python 3.10+
- 8GB+ GPU VRAM (recommended)

## Use Cases

- **Students** — Learn GPU programming with practical examples
- **Researchers** — Accelerate scientific computations
- **Developers** — Optimize numerical algorithms for AMD hardware

## Contributing

Open educational project. Pull requests welcome.

## License

MIT
