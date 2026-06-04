# GPU Scientific Computing Tutorial

Learn GPU-accelerated scientific computing through hands-on examples. This tutorial covers N-body simulations, PDE solvers, and performance optimization techniques.

## Installation

```bash
git clone https://github.com/yourusername/gpu-scientific-computing.git
cd gpu-scientific-computing
pip install -r requirements.txt
```

## Tutorial 1: N-Body Gravitational Simulation

Simulate gravitational interactions between particles using GPU parallelization.

### The Physics

N-body simulations compute gravitational forces between all particle pairs:

```
F = G * (m1 * m2) / r²
```

For N particles, this requires O(N²) force calculations per timestep.

### Running the Simulation

```bash
# Simulate 1000 particles
python examples/nbody_simulation.py --particles 1000 --timesteps 500

# Larger simulation (10K particles)
python examples/nbody_simulation.py --particles 10000 --timesteps 1000
```

### Understanding Output

```
[*] N-Body Simulation (GPU-Accelerated)
[*] Device: AMD Instinct MI300X
[*] Initializing 1000 particles on cuda
[*] Running simulation: 500 steps, dt=0.01
    Step 100/500
    Step 200/500
    ...
[✓] Simulation complete
    Time: 12.45s
    Speed: 40.16 steps/sec
    Particles: 1000
[*] Final Energy: KE=2.34e+03, PE=-4.56e+03, Total=-2.22e+03
```

### Visualization

The simulation automatically generates a 3D plot showing final particle positions:

![N-Body Result](nbody_result.png)

### Performance Scaling

Test different particle counts:

```bash
for N in 500 1000 2000 5000; do
  python examples/nbody_simulation.py --particles $N --timesteps 100
done
```

Expected scaling:
- 500 particles: ~80 steps/sec
- 1000 particles: ~40 steps/sec
- 2000 particles: ~10 steps/sec
- 5000 particles: ~2 steps/sec

## Tutorial 2: Heat Equation PDE Solver

Solve the 2D heat diffusion equation using finite difference methods.

### The Mathematics

Heat equation (2D):

```
∂u/∂t = α * (∂²u/∂x² + ∂²u/∂y²)
```

Where:
- u = temperature
- α = thermal diffusivity
- ∂²/∂x² = second spatial derivative (Laplacian)

### Running the Solver

```bash
# Solve on 512x512 grid
python examples/heat_equation.py --grid-size 512 --iterations 1000

# Larger grid (1024x1024)
python examples/heat_equation.py --grid-size 1024 --iterations 2000
```

### Output

```
[*] 2D Heat Equation Solver (GPU-Accelerated)
[*] Device: AMD Instinct MI300X
[*] Initializing 512x512 grid on cuda
[*] Solving heat equation: 1000 iterations
    Grid: 512x512, dt=0.000061
    Iteration 100/1000, Max T=98.45
    Iteration 200/1000, Max T=95.32
    ...
[✓] Solve complete
    Time: 8.23s
    Speed: 121.51 iterations/sec
    Grid points: 262,144
```

### Visualization

Three snapshots (initial, middle, final) show heat diffusion:

![Heat Equation](heat_result.png)

### Benchmarking Multiple Grid Sizes

```bash
python examples/heat_equation.py --benchmark
```

Output:
```
BENCHMARK SUMMARY
Grid       Points       Time(s)    Iters/s      Mpts/s    
128        16,384       2.15       232.56       3.81      
256        65,536       3.42       146.20       9.58      
512        262,144      8.23       60.75        15.93     
1024       1,048,576    35.67      14.02        14.70     
```

## Tutorial 3: FFT Performance

Benchmark Fast Fourier Transform on GPU.

### Running

```bash
# 1M samples
python benchmarks/fft_benchmark.py --size 1048576 --iterations 50

# 4M samples
python benchmarks/fft_benchmark.py --size 4194304 --iterations 50
```

### Output

```
[*] FFT Benchmark (GPU-Accelerated)
[*] Device: AMD Instinct MI300X
[*] FFT Benchmark (size=1,048,576, iterations=50)
[✓] FFT Performance:
    85.32 FFTs/sec
    89.45 M samples/sec
    0.59s total
```

## Understanding GPU Acceleration

### Why GPU?

CPUs: Sequential processing (8-16 cores)
GPUs: Massive parallelism (1000s of cores)

For N-body with 1000 particles:
- CPU: Compute forces sequentially → slow
- GPU: Compute all forces in parallel → fast

### Memory Hierarchy

1. **Global Memory** (slowest, largest) — Store particle data
2. **Shared Memory** (faster, limited) — Cache tile data
3. **Registers** (fastest, tiny) — Accumulate results

### Optimization Tips

**1. Increase Problem Size**
GPUs need large workloads to saturate:
- Small (N < 1000): CPU may be faster
- Large (N > 10,000): GPU dominates

**2. Minimize Data Transfer**
Moving data CPU ↔ GPU is expensive:
- Keep data on GPU between iterations
- Only transfer final results

**3. Use Tensor Operations**
PyTorch tensors leverage optimized GPU kernels:
```python
# Good: Vectorized operation
result = torch.matmul(A, B)

# Bad: Python loop
for i in range(n):
    result[i] = A[i] @ B[i]
```

## Common Issues

### Out of Memory

**Problem:** `RuntimeError: CUDA out of memory`

**Solutions:**
- Reduce grid size / particle count
- Use smaller data types (float16 instead of float32)
- Process in batches

### Low Performance

**Problem:** GPU utilization < 50%

**Causes:**
- Problem size too small
- CPU bottleneck (data preparation)
- Memory bandwidth limit

**Solutions:**
- Increase batch size
- Profile with `rocprof` or `nsys`
- Optimize memory access patterns

## Next Steps

1. **Implement Your Own Algorithm**
   - Start with the template in CONTRIBUTING.md
   - Choose a physics/math problem
   - Parallelize with PyTorch

2. **Optimize Performance**
   - Profile with ROCm tools
   - Experiment with different block sizes
   - Try mixed precision (FP16)

3. **Compare CPU vs GPU**
   - Implement CPU version
   - Measure speedup
   - Analyze scaling

## Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [ROCm Performance Tools](https://rocm.docs.amd.com/projects/rocprofiler/en/latest/)
- [Numerical Methods Book](https://numerical.recipes/)
- [GPU Computing Gems](https://developer.nvidia.com/gpugems/gpugems3/contributors)

## Questions?

Open an issue or discussion on GitHub!
