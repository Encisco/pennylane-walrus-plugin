# File: tests/validation_phase5_optimizer.py
#
# This script serves as a high-level Integration Test for the Phase 5 
# 'walrus.threshold_simulator' device. 
#
# The Objective: Find the optimal squeezing magnitude (r) that maximizes 
# the probability of heralding a specific Fock state (|2>). 
#
# This represents a "closed-loop" optimization workflow. We use the 
# SPSA (Simultaneous Perturbation Stochastic Approximation) optimizer, 
# which is the industry standard for optimizing noisy or complex 
# quantum cost landscapes.

import pennylane as qml
from pennylane import numpy as np
import sys
import os

# Ensure the local version of the plugin is used for validation
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state
from pennylane_walrus.features.operations import PrepareGaussianState
from thewalrus import quantum as tw_quantum

print("--- System Integration Test: SPSA Optimization for Heralding ---")

# =============================================================================
#  SECTION 1: THEORETICAL BENCHMARK (Brute Force Sweep)
# =============================================================================
# Before running the optimizer, we calculate the "Ground Truth" by 
# performing a fine-grained sweep across the parameter space.
print("\n--- 1. Establishing Theoretical Maximum P(n=2) ---")

r_values = np.linspace(0, 2.0, 100)
heralding_probs = []

for r_val in r_values:
    # Generate the state vector for the Two-Mode Squeezed Vacuum
    cov, mu = create_two_mode_squeezed_state(r=r_val)
    joint_probs = tw_quantum.probabilities(mu, cov, cutoff=20)
    
    # Marginalize to find the probability of measuring 2 photons in Mode 1
    # This involves summing the joint distribution over Mode 0 (axis 0).
    marginal_probs_mode1 = np.sum(joint_probs, axis=0)
    heralding_probs.append(marginal_probs_mode1[2]) 

theoretical_opt_r = r_values[np.argmax(heralding_probs)]
max_prob = np.max(heralding_probs)

print(f"   > Theoretical Optimum: r = {theoretical_opt_r:.4f}")
print(f"   > Max Probability: P(n=2) = {max_prob:.6f}")


# =============================================================================
#  SECTION 2: CLOSED-LOOP OPTIMIZATION (SPSA)
# =============================================================================
print("\n--- 2. Validating Optimizer Convergence ---")

# Initialize the Phase 5 Dual-Mode Device
dev = qml.device("walrus.threshold_simulator", wires=2, cutoff=20)
num_steps = 100
optimizer = qml.SPSAOptimizer(maxiter=num_steps)

@qml.qnode(dev)
def get_joint_probs(r):
    """
    QNode to extract the joint probability distribution.
    Includes a safety wrapper to ensure the optimizer respects the 
    physical constraint that squeezing (r) must be non-negative.
    """
    cov, mu = create_two_mode_squeezed_state(r=np.abs(r))
    PrepareGaussianState(cov=cov, mu=mu, wires=[0, 1])
    return qml.probs(wires=[0, 1])

def cost_fn(r):
    """
    The cost function to minimize. 
    Since we want to maximize the probability, we return its negative.
    """
    probs_matrix = get_joint_probs(r)
    # Target: Probability of finding 2 photons in the second mode
    heralding_prob = np.sum(probs_matrix[:, 2])
    return -heralding_prob

# Start with a sub-optimal initial guess
r_initial = np.array(0.1, requires_grad=True)
r_optimized = r_initial

print(f"   > Starting Optimization from r = {r_initial}...")

for step in range(num_steps):
    r_optimized = optimizer.step(cost_fn, r_optimized)
    if (step + 1) % 20 == 0:
        current_p = -cost_fn(r_optimized)
        print(f"     Step {step+1:3d}: r = {np.abs(r_optimized):.4f}, P(n=2) = {current_p:.6f}")

final_prob = -cost_fn(r_optimized)
final_r = np.abs(r_optimized)

# =============================================================================
#  SECTION 3: CONVERGENCE VERIFICATION
# =============================================================================
print(f"\n--- 3. Final Results ---")
print(f"   > Optimizer r: {final_r:.4f}")
print(f"   > Target r:    {theoretical_opt_r:.4f}")

if np.allclose(final_r, theoretical_opt_r, atol=0.2):
    print("\n✅ SUCCESS: The SPSA optimizer converged to the theoretical optimum.")
else:
    print("\n❌ FAILURE: Optimizer failed to find the correct maximum probability.")

print("\n--- Phase 5 Validation Script Finished ---")