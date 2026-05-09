# File: examples/example_vqe_harmonic_oscillator.py
#
# This script demonstrates a Variational Quantum Eigensolver (VQE) workflow 
# using the 'walrus.differentiable' (Phase 2) device. 
#
# The Goal: Find the ground state energy of the Quantum Harmonic Oscillator.
# The Hamiltonian: H = hbar * omega * (n + 1/2)
#
# In this optimization, we use an ansatz consisting of Squeezing and 
# Displacement gates. The VQE algorithm should drive these parameters 
# toward zero, identifying the vacuum state as the true ground state.

import pennylane as qml
from pennylane import numpy as np

# Import the device class (Plugin registration check)
from pennylane_walrus.walrus_device_v2 import WalrusDeviceV2

# 1. Physical Constants and Hamiltonian Setup
# For the QHO, the ground state energy is analytically E_0 = 1/2 * hbar * omega.
dev = qml.device("walrus.differentiable", wires=1)
hbar = dev.hbar
omega = 1.0

# Hamiltonian terms: H = c0 * n + c1 * I
coeffs = [hbar * omega, 0.5 * hbar * omega]
theoretical_gs_energy = 0.5 * hbar * omega

# 2. Ansatz and Observation QNode
# We structure the expectation value calculation using a specific QNode 
# for the NumberOperator. This approach ensures maximum compatibility 
# with various PennyLane versions and optimizer types.

@qml.qnode(dev)
def number_operator_circuit(params):
    """
    Applies the variational ansatz: a Squeezing gate followed by Displacement.
    Returns the expectation value of the NumberOperator <n>.
    """
    r, phi_s, d, phi_d = params
    qml.Squeezing(r, phi_s, wires=0)
    qml.Displacement(d, phi_d, wires=0)
    return qml.expval(qml.NumberOperator(0))

# 3. Variational Cost Function
def cost_fn(params):
    """
    Reconstructs the total energy expectation value <H> from the 
    individual terms of the Hamiltonian:
    <H> = hbar * omega * <n> + 1/2 * hbar * omega * <I>
    """
    # The expectation value of the Identity operator <I> is always 1.0.
    expval_n = number_operator_circuit(params)
    total_energy = coeffs[0] * expval_n + coeffs[1] * 1.0
    return total_energy

# 4. Optimization Loop
# We use the Adam optimizer to minimize the energy expectation value.
# Starting with non-zero parameters to give the optimizer 'room' to work.
opt = qml.AdamOptimizer(stepsize=0.1)
initial_params = np.array([0.5, 0.2, -0.4, 0.1], requires_grad=True)
steps = 100

print(f"--- VQE Optimization: Quantum Harmonic Oscillator ---")
print(f"Device: {dev.short_name} (hbar={hbar})")
print(f"Starting parameters: {initial_params}\n")

params = initial_params
for i in range(steps):
    params, cost = opt.step_and_cost(cost_fn, params)
    if (i + 1) % 10 == 0:
        print(f"Step {i+1:3d} | <H> = {cost:.8f} | <n> = {(cost - coeffs[1])/coeffs[0]:.6f}")

# 5. Final Results and Convergence Check
print("\n--- Final VQE Results ---")
print(f"Optimized Energy: {cost:.8f}")
print(f"Theoretical GS:   {theoretical_gs_energy:.8f}")
print(f"Numerical Error:  {abs(cost - theoretical_gs_energy):.2e}")

print("\n--- Physics Verification ---")
print("The QHO ground state is the vacuum (|0>), requiring zero displacement and zero squeezing.")
print(f"Final Squeezing (r):    {params[0]:.6f} (Expected: 0.0)")
print(f"Final Displacement (d): {params[2]:.6f} (Expected: 0.0)")