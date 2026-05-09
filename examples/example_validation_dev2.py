# File: validation_phase2_complete.py
#
# This is a Cross-Validation and Benchmarking script for Phase 2.
# It ensures that our 'walrus.differentiable' device produces physically 
# accurate results and correct analytical gradients by comparing it 
# against 'default.gaussian'—Xanadu's trusted reference simulator.
#
# NOTE: PennyLane maps the string "walrus.differentiable" to the 
# WalrusDeviceV2 class via the plugin registration system.

import pennylane as qml
from pennylane import numpy as pnp
import numpy as np

# Import the class to ensure it's in the namespace and the path is valid.
from pennylane_walrus.walrus_device_v2 import WalrusDeviceV2

print("--- Comprehensive Validation for Phase 2: walrus.differentiable ---")
device_name = "walrus.differentiable"

# --- Test Parameters ---
# We use 'requires_grad=True' to enable Autograd for these variables.
r_val = pnp.array(0.543, requires_grad=True)
alpha_val = pnp.array(0.4 - 0.3j, requires_grad=True)

# =============================================================
#  Section 1: Physical Correctness (Benchmarking)
# =============================================================
def validate_physics():
    """
    Compares the Walrus plugin against the reference simulator for 
    both the forward pass (values) and the backward pass (gradients).
    """
    print("\n--- Section 1: Validating Physical Correctness vs. Reference ---")
    
    dev_ours = qml.device(device_name, wires=1)
    dev_ref = qml.device("default.gaussian", wires=1) # The "Gold Standard" reference

    # --- Test A: NumberOperator (Squeezed State) ---
    # This test verifies that our analytical formula for <n> is correct.
    print("\n[Test A] Benchmarking qml.expval(qml.NumberOperator)...")
    
    @qml.qnode(dev_ours)
    def circuit_ours_n(r):
        qml.Squeezing(r, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))
        
    @qml.qnode(dev_ref)
    def circuit_ref_n(r):
        qml.Squeezing(r, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))

    # 1. Check Forward Pass: Do the expectation values match?
    val_ours = circuit_ours_n(r_val)
    val_ref = circuit_ref_n(r_val)
    if pnp.allclose(val_ours, val_ref):
        print("  > ✅ VERIFIED: Expectation value matches reference.")
    else:
        print(f"  > ❌ FAILED: Value mismatch! Ours: {val_ours}, Ref: {val_ref}")
        
    # 2. Check Backward Pass: Do the gradients (d<n>/dr) match?
    # This proves that our device is truly "differentiable."
    grad_ours = qml.grad(circuit_ours_n)(r_val)
    grad_ref = qml.grad(circuit_ref_n)(r_val)
    if pnp.allclose(grad_ours, grad_ref):
        print("  > ✅ VERIFIED: Gradient matches reference.")
    else:
        print(f"  > ❌ FAILED: Gradient mismatch! Ours: {grad_ours}, Ref: {grad_ref}")

    # --- Test B: QuadX (Displaced State) ---
    # Verifies the mean-vector (mu) evolution and quadrature measurement.
    print("\n[Test B] Benchmarking qml.expval(qml.QuadX)...")
    
    @qml.qnode(dev_ours)
    def circuit_ours_x(a):
        qml.Displacement(a, 0.0, wires=0)
        return qml.expval(qml.QuadX(0))
        
    @qml.qnode(dev_ref)
    def circuit_ref_x(a):
        qml.Displacement(a, 0.0, wires=0)
        return qml.expval(qml.QuadX(0))

    val_ours = circuit_ours_x(alpha_val)
    val_ref = circuit_ref_x(alpha_val)
    if pnp.allclose(val_ours, val_ref):
        print("  > ✅ VERIFIED: Expectation value matches reference.")
    else:
        print(f"  > ❌ FAILED: Value mismatch! Ours: {val_ours}, Ref: {val_ref}")


# =============================================================
#  Section 2: Safety & Error Handling
# =============================================================

def validate_error_handling():
    """
    Verifies that the device's internal safety mechanisms correctly 
    identify non-physical quantum states.
    """
    print("\n--- Section 2: Validating Error Handling ---")
    
    print("\n[Test C] Checking for error on non-physical state...")
    from thewalrus.quantum import is_valid_cov

    # 1. Construct a non-physical covariance matrix. 
    # (A state with uncertainty below the Heisenberg limit).
    invalid_cov = np.array([[0.1, 0], [0, 0.1]])

    # 2. Verify that 'is_valid_cov' (used inside our device) catches it.
    if not is_valid_cov(invalid_cov, hbar=2):
        print("  > ✅ VERIFIED: The safety check correctly identifies the non-physical state.")
    else:
        print("  > ❌ FAILED: The safety check allowed an invalid state!")


if __name__ == '__main__':
    validate_physics()
    validate_error_handling()
    print("\n--- Phase 2 Validation Script Finished ---")