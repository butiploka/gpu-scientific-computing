"""
Pytest configuration for GPU Scientific Computing Toolkit
"""

import pytest
import torch


def pytest_configure(config):
    """Configure pytest"""
    config.addinivalue_line(
        "markers", "gpu: marks tests as requiring GPU (deselect with '-m \"not gpu\"')"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


@pytest.fixture(scope="session")
def cuda_available():
    """Check if CUDA is available"""
    return torch.cuda.is_available()


@pytest.fixture
def gpu_device():
    """Get GPU device for tests"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        pytest.skip("CUDA not available")


@pytest.fixture
def cpu_device():
    """Get CPU device for tests"""
    return torch.device("cpu")
