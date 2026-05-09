# File: tests/validation_phase3.py
# 
# Paradigm: Circuit-Based (Experimental)
# Status:   PARTIALLY FUNCTIONAL / BLOCKED
#
# POST-MORTEM & DIAGNOSTIC NOTES:
# -------------------------------
# This device (walrus.advanced) was designed as a JAX-native, end-to-end 
# differentiable simulator featuring a custom hand-written VJP for the 
# Hafnian function.
#
# CHALLENGES ENCOUNTERED:
# 1. ARCHITECTURAL INCOMPATIBILITY: Initial development was blocked by 
#    a version-specific PennyLane-JAX interface bug (IndexError). While 
#    rebuilding the software environment bypassed this, deeper issues remain.
#
# 2. CONVENTION MISMATCH: A persistent discrepancy in TwoModeSqueezing 
#    gradients suggests a final internal mismatch between custom JAX logic 
#    and The Walrus’s mathematical conventions for multi-mode states.
#
# 3. THE "CATALYST" CONTEXT: Xanadu released 'Catalyst' during the 
#    final stages of this project. Catalyst represents the high-performance 
#    JIT-compilation path that addresses many of the interface bottlenecks 
#    documented here. As such, this device serves as a valuable 
#    "Proof-of-Concept" of pre-Catalyst custom-gradient architecture.


"""
VALIDATION STATUS: EXPERIMENTAL / PROOF-OF-CONCEPT
--------------------------------------------------
This phase documents a close look into JAX-native photonic simulation.
Expected behaviors include:

1. SUCCESS (Type D*): Single-mode Gaussian state initialization and gradients.
2. DISCREPANCY (Type B): Multi-mode forward-pass values (TMS/BS) deviate from 
   reference simulators due to quadrature convention mismatches.
3. INACCURACY (Type C): Multi-mode gradients calculate successfully but are 
   physically inaccurate as they differentiate the erroneous Type B state.
   *see Appendic of documentation for Types
"""

import pennylane as qml
from pennylane import numpy as pnp
import jax
import jax.numpy as jnp
from jax import config

# High-precision is required for stable JAX gradients in CV quantum systems.
config.update("jax_enable_x64", True)

print("--- Diagnostic Validation: Phase 3 JAX-Analytical Backend ---")
print("NOTE: This device is currently in a 'Blocked' state (See Section 5.8).")

# =============================================================================
#  SECTION 1: HAIFNIAN GRADIENT (Identity Measurement Hack)
# =============================================================================
# This measurement is a special-purpose path that returns the differentiable 
# Hafnian. While functional for single-mode, multi-mode remains unstable.

def diagnostic_tms_grad():
    """
    DIAGNOSTIC: Two-Mode Squeezing Gradient.
    EXPECTED STATUS: DISCREPANCY.
    Current Findings: Discrepancy likely due to quadrature convention 
    mismatch in multi-mode JAX representations.
    """
    print("\n--- Diagnostic 1: Two-Mode Squeezing Gradient ---")
    dev = qml.device("walrus.advanced", wires=2)
    r_val = 0.25

    @qml.qnode(dev, interface="jax")
    def circuit_analytical(r):
        qml.TwoModeSqueezing(r, 0.0, wires=[0, 1])
        # Returns the differentiable Hafnian of the final covariance matrix.
        return qml.expval(qml.Identity(wires=[0, 1]))

    try:
        print("   Attempting analytical gradient calculation...")
        grad_analytical = jax.grad(circuit_analytical)(jnp.array(r_val))
        print(f"   > Result: {grad_analytical:.8f}")
    except Exception as e:
        print(f"   > ❌ BLOCKED: Interface/Architectural Error: {e}")

# =============================================================================
#  SECTION 2: BEAMSPLITTER GRADIENT
# =============================================================================

def diagnostic_beamsplitter_grad():
    """
    DIAGNOSTIC: Beamsplitter Theta Gradient.
    EXPECTED STATUS: NON-FUNCTIONAL.
    Finding: Gradient is currently accessible but numerically inaccurate 
    under current JAX-Walrus synchronization.
    """
    print("\n--- Diagnostic 2: Beamsplitter Gradient ---")
    dev = qml.device("walrus.advanced", wires=2)
    theta_val = 0.7

    @qml.qnode(dev, interface="jax")
    def circuit_analytical(theta):
        qml.Squeezing(0.5, 0.0, wires=0)
        qml.Beamsplitter(theta, 0.0, wires=[0, 1])
        return qml.expval(qml.Identity(wires=[0, 1]))

    try:
        grad_analytical = jax.grad(circuit_analytical)(jnp.array(theta_val))
        print(f"   > Result: {grad_analytical:.8f}")
    except Exception as e:
        print(f"   > ❌ BLOCKED: {e}")

if __name__ == '__main__':
    diagnostic_tms_grad()
    diagnostic_beamsplitter_grad()
    print("\n--- Diagnostic Session Complete: Review Section 5.8 for Next Steps ---")