# Contributing to GPU Scientific Computing Toolkit

Thank you for contributing to this educational project! We welcome contributions from researchers, students, and developers interested in GPU-accelerated scientific computing.

## Development Setup

### Prerequisites
- Python 3.10+
- AMD GPU with ROCm 6.0+ or NVIDIA GPU with CUDA
- Git

### Installation

```bash
# Clone repo
git clone https://github.com/yourusername/gpu-scientific-computing.git
cd gpu-scientific-computing

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"
```

## Project Structure

```
gpu-scientific-computing/
├── examples/            # Runnable example scripts
│   ├── nbody_simulation.py
│   └── heat_equation.py
├── benchmarks/          # Performance benchmarks
│   └── fft_benchmark.py
├── tests/               # Unit tests
├── docs/                # Documentation and tutorials
└── gpu_sci/             # Core library (future)
```

## Adding New Examples

We encourage adding new scientific computing examples! Guidelines:

### 1. Choose a Topic
Good candidates:
- Classical physics simulations
- Numerical methods (PDE/ODE solvers)
- Signal processing algorithms
- Monte Carlo methods
- Linear algebra operations

### 2. Follow the Template

```python
"""
[Algorithm Name]
Brief description of what this example demonstrates
"""

import argparse
import time
import torch

class MySolver:
    def __init__(self, device: str = "cuda"):
        self.device = device
        # Initialize state
    
    def step(self):
        """Single iteration/timestep"""
        pass
    
    def solve(self, iterations: int):
        """Main solve loop with timing"""
        start = time.time()
        for i in range(iterations):
            self.step()
            if (i + 1) % 100 == 0:
                print(f"Iteration {i+1}/{iterations}")
        elapsed = time.time() - start
        print(f"Completed in {elapsed:.2f}s")
    
    def visualize(self, save_path: str = None):
        """Optional: plot results"""
        pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    
    solver = MySolver()
    solver.solve(args.iterations)

if __name__ == "__main__":
    main()
```

### 3. Include Documentation
- Docstrings for all classes/functions
- Comments explaining the algorithm
- References to papers/textbooks

### 4. Add Benchmarks
Compare CPU vs GPU performance at different problem sizes.

## Running Tests

```bash
# All tests
pytest

# Specific file
pytest tests/test_nbody.py -v

# With coverage
pytest --cov=. --cov-report=html
```

## Code Style

```bash
# Format
black examples/*.py benchmarks/*.py tests/*.py

# Lint
flake8 examples/ benchmarks/ tests/
```

## Documentation

### Adding Tutorials
Create markdown files in `docs/` explaining:
- The physics/mathematics behind the algorithm
- How GPU parallelization works
- Step-by-step usage guide

### Updating README
Keep the main README concise. Add detailed docs to `docs/`.

## Pull Request Process

1. Fork the repository
2. Create feature branch (`git checkout -b feature/wave-equation`)
3. Write code following guidelines
4. Add tests for new functionality
5. Update documentation
6. Run tests and linting
7. Submit PR with clear description

## Educational Focus

This is an educational project. Prioritize:
- **Clarity** over optimization
- **Comments** explaining the math
- **Visualizations** of results
- **Benchmarks** showing GPU speedup

## Ideas for Contributions

### Simulations
- Wave equation solver
- Fluid dynamics (Navier-Stokes)
- Molecular dynamics
- Particle systems

### Numerical Methods
- Conjugate gradient solver
- Jacobi/Gauss-Seidel iteration
- Runge-Kutta ODE solvers
- Spectral methods

### Signal Processing
- 2D FFT image processing
- Convolution/filtering
- Wavelet transforms

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
