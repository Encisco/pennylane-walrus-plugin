# File: validation_cutoff.py
#
# This script validates the 'cutoff' parameter across the Walrus plugin suite.
#
# In CV quantum simulation, the 'cutoff' defines the dimensionality of the 
# truncated Fock space for each mode. For a system with N modes and a 
# cutoff of C, the joint probability distribution 'qml.probs' must return 
# a tensor of shape (C, C, ..., C) with rank N.
#
# These tests verify:
# 1. Multi-mode tensor dimensionality (Shape consistency).
# 2. Physical ground-truth (Vacuum state P(0,0)=1.0).

import pennylane as qml
import numpy as np

print("--- Dimensionality & Physicality Validation: Fock Cutoff ---")

# =============================================================================
#  SECTION 1: TENSOR SHAPE CONSISTENCY
# =============================================================================

# --- Test Case A: Mid-range Cutoff (2 Wires) ---
wires_a = 2
cutoff_a = 4
print(f"\n[Test A] Validating {wires_a}-wire device with cutoff={cutoff_a}...")

dev_a = qml.device("walrus.simulator.v1", wires=wires_a, cutoff=cutoff_a)

@qml.qnode(dev_a)
def circuit_a():
    """Generates a joint probability distribution for a squeezed state."""
    qml.Squeezing(0.2, 0.0, wires=0)
    return qml.probs(wires=[0, 1])

probs_a = circuit_a()
expected_shape_a = (cutoff_a,) * wires_a # Result should be a 4x4 matrix

print(f"   > Output shape:   {probs_a.shape}")
print(f"   > Expected shape: {expected_shape_a}")
assert probs_a.shape == expected_shape_a
print("   > ✅ VERIFIED: Probability tensor rank and dimensions are correct.")


# --- Test Case B: Low Cutoff / High Mode Count (3 Wires) ---
# This tests the simulator's ability to handle higher-rank tensors.
wires_b = 3
cutoff_b = 2
print(f"\n[Test B] Validating {wires_b}-wire device with cutoff={cutoff_b}...")

dev_b = qml.device("walrus.simulator.v1", wires=wires_b, cutoff=cutoff_b)

@qml.qnode(dev_b)
def circuit_b():
    """Generates a rank-3 probability tensor with inter-mode entanglement."""
    qml.Squeezing(0.2, 0.0, wires=0)
    qml.Beamsplitter(0.5, 0.1, wires=[0, 1])
    return qml.probs(wires=range(wires_b))

probs_b = circuit_b()
expected_shape_b = (cutoff_b,) * wires_b # Result should be (2, 2, 2)

print(f"   > Output shape:   {probs_b.shape}")
print(f"   > Expected shape: {expected_shape_b}")
assert probs_b.shape == expected_shape_b
print("   > ✅ VERIFIED: High-rank probability tensor dimensionality is correct.")

# =============================================================================
#  SECTION 2: PHYSICAL CORRECTNESS (VACUUM BASELINE)
# =============================================================================

# --- Test Case C: Vacuum State Integrity ---
# Every quantum simulator must, at a minimum, correctly represent the vacuum.
wires_c = 2
cutoff_c = 3
print(f"\n[Test C] Validating Vacuum State Baseline ({wires_c} wires, cutoff={cutoff_c})...")

dev_c = qml.device("walrus.simulator.v1", wires=wires_c, cutoff=cutoff_c)

@qml.qnode(dev_c)
def vacuum_circuit():
    """Returns probabilities for an unevolved vacuum state."""
    return qml.probs(wires=[0, 1])

probs_c = vacuum_circuit()

# Analytical Vacuum: P(0,0) = 1.0, all other entries = 0.0
expected_probs_c = np.zeros((cutoff_c, cutoff_c))
expected_probs_c[0, 0] = 1.0

print("   > Simulated Probabilities:\n", np.round(probs_c, 4))
print("   > Theoretical Expectation:\n", expected_probs_c)

# High-precision check for physical integrity
assert np.allclose(probs_c, expected_probs_c)
print("   > ✅ VERIFIED: Vacuum state probabilities match the physical ground truth.")