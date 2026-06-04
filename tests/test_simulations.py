"""
Unit tests for GPU Scientific Computing Toolkit
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.nbody_simulation import NBodySimulator
from examples.heat_equation import HeatEquationSolver


class TestNBodySimulator:
    """Test N-body gravitational simulation"""
    
    @pytest.fixture
    def simulator(self):
        """Create simulator instance"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return NBodySimulator(n_particles=100, device=device)
    
    def test_initialization(self, simulator):
        """Test simulator initialization"""
        assert simulator.n == 100
        assert simulator.positions is not None
        assert simulator.velocities is not None
        assert simulator.masses is not None
    
    def test_particle_shapes(self, simulator):
        """Test particle tensor shapes"""
        assert simulator.positions.shape == (100, 3)
        assert simulator.velocities.shape == (100, 3)
        assert simulator.masses.shape == (100,)
    
    def test_compute_accelerations(self, simulator):
        """Test acceleration computation"""
        acc = simulator.compute_accelerations()
        
        assert acc.shape == (100, 3)
        assert not torch.isnan(acc).any()
        assert not torch.isinf(acc).any()
    
    def test_step(self, simulator):
        """Test single timestep"""
        pos_before = simulator.positions.clone()
        simulator.step(dt=0.01)
        pos_after = simulator.positions
        
        # Positions should change after step
        assert not torch.allclose(pos_before, pos_after)
    
    def test_run_simulation(self, simulator):
        """Test running full simulation"""
        elapsed = simulator.run(timesteps=10, dt=0.01, save_every=5)
        
        assert elapsed > 0
        assert len(simulator.history) > 0
    
    def test_energy_computation(self, simulator):
        """Test energy calculation"""
        ke, pe = simulator.compute_energy()
        
        assert isinstance(ke, float)
        assert isinstance(pe, float)
        # Kinetic energy should be positive
        assert ke >= 0
    
    def test_different_particle_counts(self):
        """Test with different particle counts"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        for n in [10, 50, 200]:
            sim = NBodySimulator(n_particles=n, device=device)
            assert sim.n == n
            assert sim.positions.shape[0] == n


class TestHeatEquationSolver:
    """Test heat equation PDE solver"""
    
    @pytest.fixture
    def solver(self):
        """Create solver instance"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return HeatEquationSolver(grid_size=64, device=device)
    
    def test_initialization(self, solver):
        """Test solver initialization"""
        assert solver.n == 64
        assert solver.u is not None
        assert solver.u.shape == (64, 64)
    
    def test_initial_conditions(self, solver):
        """Test initial temperature distribution"""
        # Should have hot spot in center
        center = solver.n // 2
        assert solver.u[center, center] > 0
        
        # Boundaries should be zero
        assert solver.u[0, :].sum() == 0
        assert solver.u[-1, :].sum() == 0
        assert solver.u[:, 0].sum() == 0
        assert solver.u[:, -1].sum() == 0
    
    def test_step(self, solver):
        """Test single timestep"""
        u_before = solver.u.clone()
        solver.step()
        u_after = solver.u
        
        # Interior should change
        assert not torch.allclose(u_before[1:-1, 1:-1], u_after[1:-1, 1:-1])
        
        # Boundaries should remain zero
        assert solver.u[0, :].sum() == 0
    
    def test_solve(self, solver):
        """Test full solve"""
        result = solver.solve(max_iterations=10, save_every=5)
        
        assert result is not None
        assert len(solver.history) > 0
    
    def test_heat_diffusion(self, solver):
        """Test that heat diffuses (max temp decreases)"""
        max_before = solver.u.max().item()
        solver.solve(max_iterations=100, save_every=101)
        max_after = solver.u.max().item()
        
        # Max temperature should decrease as heat spreads
        assert max_after < max_before
    
    def test_different_grid_sizes(self):
        """Test with different grid sizes"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        for n in [32, 64, 128]:
            solver = HeatEquationSolver(grid_size=n, device=device)
            assert solver.n == n
            assert solver.u.shape == (n, n)


class TestGPUAvailability:
    """Test GPU functionality"""
    
    def test_torch_available(self):
        """Test PyTorch is installed"""
        assert torch is not None
    
    def test_tensor_operations(self):
        """Test basic tensor operations"""
        x = torch.randn(100, 100)
        y = torch.randn(100, 100)
        z = torch.matmul(x, y)
        
        assert z.shape == (100, 100)
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_tensor(self):
        """Test GPU tensor creation"""
        x = torch.randn(100, 100, device="cuda")
        assert x.is_cuda
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_matmul(self):
        """Test GPU matrix multiplication"""
        A = torch.randn(256, 256, device="cuda")
        B = torch.randn(256, 256, device="cuda")
        C = torch.matmul(A, B)
        
        assert C.is_cuda
        assert C.shape == (256, 256)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
