# File: tests/validation_phase1_complete.py
#
# This script provides a rigorous validation of the 'walrus.simulator.v1' device.
# As the core numerical engine, Phase 1 must demonstrate absolute accuracy 
# in probability distributions and sampling geometry before higher-level 
# features (gradients, JAX integration) are introduced.
#
# Testing Pillars:
# 1. Geometry: Ensuring output tensors match (cutoff^wires) dimensionality.
# 2. Baseline Physics: Verifying vacuum state and multi-mode isolation.
# 3. Contract Enforcement: Validating that the device correctly blocks 
#    invalid measurement requests.

import pennylane as qml
import numpy as np
from thewalrus.quantum import is_valid_cov
from pennylane_walrus.walrus_device_v1 import WalrusDeviceV1

print("--- Comprehensive Validation: Phase 1 (Core Simulator) ---")

# =============================================================================
#  SECTION 1: DIMENSIONALITY & GEOMETRY
# =============================================================================

def validate_parameters():
    print("\n--- 1. Validating Tensor Geometry & Shot Handling ---")
    
    # --- Test A: Joint Probability Tensor Shape ---
    # NOTE: This test contains an INTENTIONAL FAILURE to verify the 
    # reporting logic of the validation suite.
    print("\n[Test A] Checking qml.probs tensor dimensionality...")
    dev_a = qml.device("walrus.simulator.v1", wires=2, cutoff=4)
    
    @qml.qnode(dev_a)
    def circuit_a():
        return qml.probs(wires=[0, 1])
        
    actual_shape = circuit_a().shape
    expected_shape = (5, 5) # INTENTIONAL ERROR: Real shape is (4, 4)
    
    if actual_shape == expected_shape:
        print(f"   > ✅ VERIFIED: Output shape {actual_shape} is correct.")
    else:
        print(f"   > ❌ INTENTIONAL FAIL: Shape mismatch detected.")
        print(f"     Expected {expected_shape}, but got {actual_shape}.")

    # --- Test B: Sampling Array Geometry ---
    print("\n[Test B] Checking qml.sample output shape (Shots vs Wires)...")
    dev_b = qml.device("walrus.simulator.v1", wires=2, shots=50)
    
    @qml.qnode(dev_b)
    def circuit_b():
        return qml.sample(wires=[0, 1])
        
    actual_shape_b = circuit_b().shape
    expected_shape_b = (50, 2)
    
    if actual_shape_b == expected_shape_b:
        print(f"   > ✅ VERIFIED: Sampling shape {actual_shape_b} matches (shots, wires).")
    else:
        print(f"   > ❌ FAILED: Shape mismatch! Expected {expected_shape_b}, got {actual_shape_b}.")


# =============================================================================
#  SECTION 2: PHYSICAL BASELINE (Fock Space Integrity)
# =============================================================================

def validate_physics():
    print("\n--- 2. Validating Physical Signatures ---")
    
    # --- Test C: Vacuum Baseline ---
    # The first rule of a quantum simulator: The vacuum must stay vacuum.
    print("\n[Test C] Verifying Vacuum State Probabilities...")
    dev_c = qml.device("walrus.simulator.v1", wires=2, cutoff=3)
    
    @qml.qnode(dev_c)
    def vacuum_circuit():
        return qml.probs(wires=[0, 1])
        
    probs = vacuum_circuit()
    expected_probs = np.zeros((3, 3))
    expected_probs[0, 0] = 1.0 # P(0,0) = 1.0
    
    if np.allclose(probs, expected_probs):
        print("   > ✅ VERIFIED: Simulation correctly identifies unevolved vacuum.")
    else:
        print("   > ❌ FAILED: Non-zero probability detected in unevolved state.")

    # --- Test D: Mode Isolation (Crosstalk Check) ---
    # We entangle wires 0 and 2. Wire 1 should remain untouched.
    print("\n[Test D] Multi-Mode Correlation & Isolation Check...")
    dev_d = qml.device("walrus.simulator.v1", wires=3, cutoff=3)
    
    @qml.qnode(dev_d)
    def tms_circuit():
        qml.TwoModeSqueezing(0.5, 0.0, wires=[0, 2])
        return qml.probs(wires=[0, 1, 2])
        
    probs_3d = tms_circuit()
    # Sum over all outcomes for wires 0 and 2 to isolate wire 1.
    prob_in_wire1 = np.sum(probs_3d[:, 1:, :])
    
    if np.isclose(prob_in_wire1, 0):
        print("   > ✅ VERIFIED: Mode isolation maintained (Wire 1 remained vacuum).")
    else:
        print("   > ❌ FAILED: Numerical crosstalk detected in unaddressed wire.")


# =============================================================================
#  SECTION 3: ROBUSTNESS & SAFETY
# =============================================================================

def validate_error_handling():
    print("\n--- 3. Validating Defensive Logic ---")
    
    # --- Test E: Shot Requirement Enforcement ---
    print("\n[Test E] Enforcing 'shots' for sampling measurements...")
    try:
        dev_e = qml.device("walrus.simulator.v1", wires=1, shots=None)
        @qml.qnode(dev_e)
        def circuit_e():
            return qml.sample()
        circuit_e()
        print("   > ❌ FAILED: Sampling was permitted without shots.")
    except qml.QuantumFunctionError as e:
        print(f"   > ✅ VERIFIED: Correctly raised QuantumFunctionError: '{e}'")

    # --- Test F: Physicality Guardrails ---
    print("\n[Test F] Validating Heisenberg Limit Check...")
    invalid_cov = np.array([[0.1, 0], [0, 0.1]]) # Det < 1 (hbar=2)

    if not is_valid_cov(invalid_cov, hbar=2):
        print("   > ✅ VERIFIED: Safety check correctly flagged non-physical state.")
    else:
        print("   > ❌ FAILED: Safety check allowed a sub-vacuum state.")


if __name__ == '__main__':
    validate_parameters()
    validate_physics()
    validate_error_handling()
    print("\n--- Phase 1 Validation Suite Complete ---")