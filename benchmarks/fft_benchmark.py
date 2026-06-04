"""
FFT Benchmark
Compare CPU vs GPU Fast Fourier Transform performance
"""

import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt


def benchmark_fft(size: int = 2**20, iterations: int = 50, device: str = "cuda"):
    """Benchmark FFT performance"""
    print(f"[*] FFT Benchmark (size={size:,}, iterations={iterations})")
    
    # Generate random signal
    signal = torch.randn(size, device=device)
    
    # Warmup
    for _ in range(5):
        _ = torch.fft.fft(signal)
        torch.cuda.synchronize()
    
    # Benchmark
    start = time.time()
    
    for _ in range(iterations):
        result = torch.fft.fft(signal)
        torch.cuda.synchronize()
    
    elapsed = time.time() - start
    
    # Calculate throughput
    fft_per_sec = iterations / elapsed
    samples_per_sec = size * iterations / elapsed
    
    print(f"[✓] FFT Performance:")
    print(f"    {fft_per_sec:.2f} FFTs/sec")
    print(f"    {samples_per_sec/1e6:.2f} M samples/sec")
    print(f"    {elapsed:.2f}s total")
    
    return {
        "size": size,
        "iterations": iterations,
        "elapsed": elapsed,
        "fft_per_sec": fft_per_sec,
        "samples_per_sec": samples_per_sec
    }


def main():
    parser = argparse.ArgumentParser(description="FFT Benchmark")
    parser.add_argument("--size", type=int, default=2**20)
    parser.add_argument("--iterations", type=int, default=50)
    
    args = parser.parse_args()
    
    print("[*] FFT Benchmark (GPU-Accelerated)")
    
    if torch.cuda.is_available():
        print(f"[*] Device: {torch.cuda.get_device_name()}")
        device = "cuda"
    else:
        print("[!] CUDA not available, using CPU")
        device = "cpu"
    
    benchmark_fft(size=args.size, iterations=args.iterations, device=device)


if __name__ == "__main__":
    main()
