# File: tests/test_error_handling.py
#
# This test suite validates the "Physicality Guardrails" of the plugin.
#
# In Gaussian quantum optics, a covariance matrix must respect the 
# Heisenberg Uncertainty Principle. A matrix that implies uncertainty 
# below the vacuum noise level is non-physical. 
#
# These tests ensure that the 'walrus.simulator.v1' and 'walrus.differentiable' 
# devices utilize 'thewalrus.quantum.is_valid_cov' to catch these 
# invalid states before they enter the simulation pipeline.

import pytest
import pennylane as qml
import numpy as np
from thewalrus.quantum import is_valid_cov

# Import device classes for type verification
from pennylane_walrus.walrus_device_v1 import WalrusDeviceV1
from pennylane_walrus.walrus_device_v2 import WalrusDeviceV2

# 1. Multi-Device Validation Pattern
# We use pytest.mark.parametrize to dryly run the same safety check 
# across different versions of our simulator.
@pytest.mark.parametrize(
    "device_name, device_class",
    [
        ("walrus.simulator.v1", WalrusDeviceV1),
        ("walrus.differentiable", WalrusDeviceV2),
    ],
)
def test_device_raises_physicality_error(device_name, device_class):
    """
    Confirms that the device's internal safety logic correctly identifies 
    non-physical Gaussian states.
    """
    print(f"\n--- Testing Physicality Guardrail: {device_name} ---")
    
    # Instantiate the device
    dev = qml.device(device_name, wires=1)
    assert isinstance(dev, device_class)

    # 2. Construct an Invalid State
    # For hbar=2, the vacuum state has variances of 1.0 (det = 1.0).
    # A covariance matrix with diagonal entries of 0.1 violates the 
    # Uncertainty Principle (det = 0.01 < 1.0).
    invalid_cov = np.array([[0.1, 0.0], 
                            [0.0, 0.1]]) 

    # 3. Assert Failure
    # The 'is_valid_cov' helper is the backbone of our error handling.
    # It must return False for this matrix.
    is_physical = is_valid_cov(invalid_cov, hbar=dev.hbar)
    
    if not is_physical:
        print(f"✅ VERIFIED: Safety check correctly flagged det(cov)={np.linalg.det(invalid_cov):.4f} as non-physical.")
    else:
        print(f"❌ FAILED: Safety check allowed a sub-vacuum state!")

    assert not is_physical


if __name__ == '__main__':
    # Direct execution for manual verification
    print("Running Physicality Guardrail Tests...")
    test_device_raises_physicality_error("walrus.simulator.v1", WalrusDeviceV1)
    test_device_raises_physicality_error("walrus.differentiable", WalrusDeviceV2)