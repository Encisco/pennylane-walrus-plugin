# File: tests/validation_phase4.py
#
# This script provides a Comprehensive Validation for the Phase 4 
# 'walrus.simulator.v4' device. 
#
# Phase 4 introduces "State Injection," allowing users to bypass standard 
# gate evolution and directly specify the Gaussian state (mu, cov) to be 
# sampled. This script verifies that:
# 1. The custom 'PrepareGaussianState' operation is correctly handled.
# 2. The sampling engine produces physically accurate statistics for 
#    squeezed states (parity and mean photon number).

import pennylane as qml
import numpy as np
import sys
import os

# Ensure the local plugin module is discoverable
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import the custom state-generation and operation helpers
from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state
from pennylane_walrus.features.operations import PrepareGaussianState

print("--- System Validation: Phase 4 State-Injection Simulator ---")

# =============================================================================
#  SECTION 1: DEVICE INITIALIZATION AND STATE INJECTION
# =============================================================================
print("\n--- 1. Validating Device Setup and Injection Logic ---")

# --- Test A: Device Parameter Acceptance ---
try:
    # High-shot count is requested to minimize statistical variance in Test D.
    dev = qml.device("walrus.simulator.v4", wires=1, shots=5000)
    assert dev.shots.total_shots == 5000
    print("   > ✅ SUCCESS: Device loaded and shots parameter accepted.")
except Exception as e:
    print(f"   > ❌ FAILURE: Device initialization failed. Error: {e}")

# --- Test B: Injecting a Pre-computed Gaussian State ---
print("\n[Test B] Verifying PrepareGaussianState handling...")

# Construct a standard squeezed state (r=0.5) to inject
s_param = 0.5
cov_matrix, mu_vector = create_displaced_squeezed_state(s=s_param, num_modes=1)

@qml.qnode(dev)
def circuit_injection():
    """
    Directly prepares the device with a pre-defined covariance matrix 
    and mean vector using our device-native operation.
    """
    PrepareGaussianState(cov=cov_matrix, mu=mu_vector, wires=0)
    return qml.sample()

try:
    samples = circuit_injection()
    assert samples.shape == (5000, 1)
    print("   > ✅ SUCCESS: State-injection circuit executed correctly.")
except Exception as e:
    print(f"   > ❌ FAILURE: Circuit execution failed. Error: {e}")


# =============================================================================
#  SECTION 2: STATISTICAL GROUND-TRUTH VERIFICATION
# =============================================================================
print("\n--- 2. Verifying Sample Physics (Squeezed State Signature) ---")

# --- Test C: Parity Check (Quantum Signature) ---
# For a pure squeezed vacuum state, the photon-number distribution is 
# restricted to even integers (n = 0, 2, 4...).
num_odd_samples = np.sum(samples % 2 != 0)
fraction_odd = num_odd_samples / len(samples)

print(f"\n[Test C] Analyzing Photon Parity...")
if fraction_odd < 0.01: 
    # We allow a small tolerance (1%) for rare numerical artifacts in 
    # the Hafnian sampling engine.
    print(f"   > Odd samples detected: {num_odd_samples} ({fraction_odd:.2%})")
    print("   > ✅ SUCCESS: Distribution exhibits even-parity symmetry.")
else:
    print(f"   > ❌ FAILURE: Non-physical parity detected ({fraction_odd:.2%}).")


# --- Test D: Mean Photon Number (<n> = sinh^2(r)) ---
print("\n[Test D] Benchmarking Mean Photon Number...")

# 1. Empirical mean from the 5000 samples
mean_from_samples = np.mean(samples)

# 2. Theoretical expectation for a squeezed vacuum
theoretical_mean = np.sinh(s_param)**2

print(f"   > Empirical Mean:   {mean_from_samples:.6f}")
print(f"   > Theoretical Mean: {theoretical_mean:.6f}")

# 3. Statistical Comparison
# Given 5000 shots, the empirical mean should converge closely to the theory.
if np.allclose(mean_from_samples, theoretical_mean, atol=0.1):
    print("   > ✅ SUCCESS: Empirical mean is within tolerance of theoretical value.")
else:
    print("   > ❌ FAILURE: Statistical mean mismatch.")
    print(f"     Delta: {abs(mean_from_samples - theoretical_mean):.6f}")

print("\n--- Phase 4 Validation Complete ---")