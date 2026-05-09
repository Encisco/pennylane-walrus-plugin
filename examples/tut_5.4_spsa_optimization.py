# File: examples/tut_5.4_spsa_optimization.py
# This script demonstrates a gradient-free optimization using the SPSA algorithm.
# The goal is to find the optimal squeezing parameter 'r' that maximizes the
# probability of "heralding" a state by measuring exactly two photons on one mode.

import pennylane as qml
from pennylane import numpy as np
from pennylane_walrus.features.operations import PrepareGaussianState
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state # <-- Typo corrected here

# --- 1. Setup ---
dev = qml.device("walrus.threshold_simulator", wires=2, cutoff=12)
num_steps = 100
optimizer = qml.SPSAOptimizer(maxiter=num_steps)

# --- 2. Workflow ---
@qml.qnode(dev)
def get_joint_probs(r):
    # Use np.abs(r) to handle SPSA's exploration of negative values
    cov, mu = create_two_mode_squeezed_state(r=np.abs(r)) # <-- Typo corrected here
    PrepareGaussianState(cov=cov, mu=mu, wires=[0, 1])
    return qml.probs(wires=[0, 1])

def cost_fn(r):
    probs_matrix = get_joint_probs(r)
    # The output 'probs_matrix' is a 2D array of shape (cutoff, cutoff).
    # probs_matrix[n0, n1] is the probability of measuring n0 photons on wire 0
    # and n1 photons on wire 1. To find the total probability of measuring n1=2,
    # we sum over all possible outcomes for wire 0, hence the slice [:, 2].
    heralding_prob = np.sum(probs_matrix[:, 2])
    return -heralding_prob

# --- 3. Optimization Loop ---
r = np.array(0.5)

print("--- Starting Optimization (SPSA Gradient-Free Method) ---")
print("Goal: Find squeezing 'r' that maximizes the probability of heralding")

for step in range(num_steps):
    r = optimizer.step(cost_fn, r)
    
    if step % 5 == 0:
        prob = -cost_fn(r)
        print(f"Step {step:2d}: r = {np.abs(r):.6f}, Heralding Probability = {prob:.6f}")

print("\n--- Optimization Complete ---")
print(f"Optimal squeezing parameter: r = {np.abs(r):.6f}")
print(f"Maximum heralding probability: {-cost_fn(r):.6f}")