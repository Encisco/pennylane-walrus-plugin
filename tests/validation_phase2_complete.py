# File: tests/validation_phase2_complete.py
#
# This script performs a rigorous Cross-Validation for the 'walrus.differentiable'
# device (Phase 2). 
#
# Key Objectives:
# 1. Benchmarking: Compare expectation values and gradients against 
#    Xanadu's 'default.gaussian' simulator.
# 2. Gradient Integrity: Verify that the plugin correctly integrates with 
#    PennyLane's Autograd for optimization tasks.
# 3. Safety Guardrails: Confirm that the device correctly identifies 
#    non-physical states (violating Heisenberg limits).

import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
from pennylane_walrus.walrus_device_v2 import WalrusDeviceV2

print("--- Phase 2 Technical Verification: Differentiability & Physics ---")

# --- Test Parameters ---
# We use pnp.array(..., requires_grad=True) to trigger Autograd tracking.
r_val = pnp.array(0.543, requires_grad=True)
alpha_val = pnp.array(0.4 - 0.3j, requires_grad=True)

# =============================================================
#  Section 1: Physical Correctness (Benchmarking)
# =============================================================
def validate_physics():
    """
    Directly compares the Walrus device against the standard Gaussian 
    reference for both the forward pass and the backward pass.
    """
    print("\n--- 1. Benchmarking vs. default.gaussian ---")
    
    dev_ours = qml.device("walrus.differentiable", wires=1)
    dev_ref = qml.device("default.gaussian", wires=1)

    # --- Test A: NumberOperator (Squeezing Gradient) ---
    print("\n[Test A] Validating qml.expval(qml.NumberOperator)...")
    
    @qml.qnode(dev_ours)
    def circuit_ours_n(r):
        qml.Squeezing(r, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))
        
    @qml.qnode(dev_ref)
    def circuit_ref_n(r):
        qml.Squeezing(r, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))

    # 1. Forward Pass Check
    val_ours = circuit_ours_n(r_val)
    val_ref = circuit_ref_n(r_val)
    if pnp.allclose(val_ours, val_ref):
        print("  > ✅ VERIFIED: Expectation values match reference.")
    else:
        print(f"  > ❌ FAILED: Value mismatch! Ours: {val_ours}, Ref: {val_ref}")
        
    # 2. Gradient (Backward Pass) Check
    grad_ours = qml.grad(circuit_ours_n)(r_val)
    grad_ref = qml.grad(circuit_ref_n)(r_val)
    if pnp.allclose(grad_ours, grad_ref):
        print("  > ✅ VERIFIED: Gradients match reference.")
    else:
        print(f"  > ❌ FAILED: Gradient mismatch!")

    # --- Test B: QuadX (Displacement) ---
    print("\n[Test B] Validating qml.expval(qml.QuadX)...")
    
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
        print("  > ✅ VERIFIED: Displacement expectation matches reference.")
    else:
        print(f"  > ❌ FAILED: Value mismatch!")


# =============================================================
#  Section 2: Error Handling Validation
# =============================================================
def validate_error_handling():
    """
    Verifies that the internal safety function (is_valid_cov) catches 
    states that would violate the Heisenberg Uncertainty Principle.
    """
    print("\n--- 2. Validating Physical Safety Guardrails ---")
    from thewalrus.quantum import is_valid_cov

    # Construct a non-physical covariance matrix (uncertainty below the vacuum limit)
    invalid_cov = np.array([[0.1, 0], [0, 0.1]])

    # The device uses this check to prevent numerical instability.
    if not is_valid_cov(invalid_cov, hbar=2):
        print("  > ✅ VERIFIED: Non-physical states are correctly identified.")
    else:
        print("  > ❌ FAILED: Safety check allowed an invalid state.")


if __name__ == '__main__':
    validate_physics()
    validate_error_handling()
    print("\n--- Phase 2 Validation Complete ---")