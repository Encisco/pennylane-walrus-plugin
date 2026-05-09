# File: examples/ex_test_tracking.py
#
# This diagnostic script validates "State Tracking" for the 
# 'walrus.advanced' (JAX-native) device.
#
# In Gaussian quantum optics, a state is entirely described by its first 
# and second moments. This script verifies the fundamental physical 
# distinction between two types of transformations:
# 1. Displacement: Shifts the mean vector (center of the state) 
#    without affecting the covariance (noise/shape).
# 2. Squeezing: Reshapes the covariance matrix (uncertainty) 
#    without shifting the mean vector.

import pennylane as qml
import numpy as np
from jax import config

# Critical for Quantum Simulations: JAX defaults to float32, which can 
# lead to significant numerical drift in quantum circuits. 
# Enabling x64 ensures the precision required for high-fidelity simulation.
config.update("jax_enable_x64", True)

# We use the Phase 3 JAX-native device to ensure its state-tracking 
# logic is fully compatible with JAX transformations.
dev = qml.device("walrus.advanced", wires=1)

# --- Test 1: Tracking Displacement (Phase Space Shift) ---

@qml.qnode(dev)
def displacement_circuit(alpha):
    """Evolves the state using a Displacement gate."""
    qml.Displacement(alpha, 0.0, wires=0)
    return qml.state()

print("--- Testing Phase Space Tracking: Displacement ---")
print("Initial Vacuum State:")
state_vac = displacement_circuit(0.0)
print(f"  mu  = {state_vac['mu']}")
print(f"  cov = \n{np.round(state_vac['cov'], 4)}\n")

# A displacement alpha=0.5 should shift the mean vector while 
# leaving the covariance matrix at the vacuum noise level (hbar/2).
print("State after Displacement (alpha=0.5):")
state_disp = displacement_circuit(0.5)
print(f"  mu  = {state_disp['mu']}  <-- [Shifted]")
print(f"  cov = \n{np.round(state_disp['cov'], 4)}  <-- [Constant (Vacuum Noise)]")
print("-" * 60)


# --- Test 2: Tracking Squeezing (Noise Reshaping) ---

@qml.qnode(dev)
def squeezing_circuit(r):
    """Evolves the state using a Squeezing gate."""
    qml.Squeezing(r, 0.0, wires=0)
    return qml.state()

print("\n--- Testing Phase Space Tracking: Squeezing ---")
print("Initial Vacuum State:")
state_vac = squeezing_circuit(0.0)
print(f"  mu  = {state_vac['mu']}")
print(f"  cov = \n{np.round(state_vac['cov'], 4)}\n")

# Squeezing r=0.5 should keep the state centered at the origin (mu=0) 
# while dramatically reshaping the covariance matrix (reducing noise 
# in X and increasing it in P).
print("State after Squeezing (r=0.5):")
state_sq = squeezing_circuit(0.5)
print(f"  mu  = {state_sq['mu']}  <-- [Constant (Centered)]")
print(f"  cov = \n{np.round(state_sq['cov'], 4)}  <-- [Reshaped (Squeezed)]")
print("-" * 60)