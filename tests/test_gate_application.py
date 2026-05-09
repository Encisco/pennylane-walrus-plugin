# File: tests/test_gate_application.py
#
# This "White-Box" test validates the internal symplectic evolution of the 
# Phase 1 simulator. 
#
# Instead of just checking measurement results, this test inspects the 
# device's internal state dictionary after a gate application. It ensures 
# that the Squeezing gate correctly transforms the vacuum covariance 
# matrix according to the analytical laws of Gaussian quantum optics.

import pennylane as qml
import numpy as np

def test_squeezing_gate():
    """
    Validates that the Squeezing gate correctly modifies the covariance 
    matrix within the device's internal state.
    """
    print("\n--- Testing Symplectic Evolution: Squeezing Gate ---")

    # 1. Device Setup
    # Using the standard Phase 1 simulator with a single wire.
    dev = qml.device("walrus.simulator.v1", wires=1)

    # Test parameters: Squeezing magnitude (r) and phase (phi)
    squeezing_r = 0.5
    squeezing_phi = 0.123

    # 2. Circuit Execution
    # We apply a single Squeezing gate. Note: we must return a measurement 
    # for the QNode to execute, but our target is the internal 'dev._state'.
    @qml.qnode(dev)
    def circuit():
        qml.Squeezing(squeezing_r, squeezing_phi, wires=0)
        return qml.expval(qml.NumberOperator(0))

    circuit()

    # 3. State Extraction
    # Access the internal covariance matrix calculated by the device.
    final_cov = dev._state['cov']

    # 4. Analytical Verification
    # For a vacuum state (hbar=2, Cov=I) transformed by a Squeezing gate,
    # the resulting covariance matrix is Cov' = S I S^T = S S^T.
    # The expected entries are derived using double-angle identities:
    c = np.cosh(2 * squeezing_r)
    s = np.sinh(2 * squeezing_r)
    cp = np.cos(squeezing_phi)
    sp = np.sin(squeezing_phi)

    expected_cov = np.array([
        [c - s * cp, -s * sp],
        [-s * sp,    c + s * cp]
    ])

    # 5. Assertion
    # We use a standard numerical tolerance to account for floating-point precision.
    if np.allclose(final_cov, expected_cov):
        print("Success: The device's internal covariance matrix matches the analytical result.")
    else:
        print(" Error: Covariance matrix mismatch detected.")
        print(f"   Expected:\n{expected_cov}")
        print(f"   Actual:\n{final_cov}")
    
    assert np.allclose(final_cov, expected_cov)


if __name__ == '__main__':
    # Execute the test directly for manual validation
    test_squeezing_gate()