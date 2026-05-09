# File: examples/tut_5.1_plot_nongaussian_wigner.py

# This script simulates the creation of a complex, non-Gaussian quantum state from an 
# initial  entangled state using a technique called heralding. It then plots the state's Wigner # function, whose negative regions provide definitive visual proof of #the state's non-classical # nature.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
import qutip
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state

# --- 1. Create the initial entangled Gaussian state ---
r_param = 0.9
cov, mu = create_two_mode_squeezed_state(r=r_param)
cutoff = 10

print("--- Preparing a non-Gaussian state via photon subtraction ---")

# --- 2. HERALD THE NON-GAUSSIAN STATE ---

# Heralding is a technique where we measure one part of an entangled system (mode 'n')
# to "herald" or prepare a desired state in the other part (mode 'm').
# The 'postselection' dictionary tells the simulator which mode to measure.
#
# General Rule for our 2-mode system: postselection = {n: k}
# This simulates measuring 'k' photons on mode 'n' and returns the state of the other mode.
#
# Example 1: To get the state of mode 0, we measure mode 1.
# postselection = {1: 2}
#
# Example 2: To get the state of mode 1, we measure mode 0.
# postselection = {0: 2}

# For this tutorial, we will measure mode 1 to prepare a state in mode 0.

postselection = {1: 2} # Post-select on 2 photons in mode 1 (our 'n')
heralded_state_vector = quantum.state_vector(
    mu, cov, post_select=postselection, normalize=True, cutoff=cutoff
)

print("✅ Non-Gaussian state created successfully!")
print("Now generating Wigner function plot...")

# --- 3. PLOT THE WIGNER FUNCTION USING QUTIP ---
q_state = qutip.Qobj(heralded_state_vector, dims=[[cutoff], [1]])
x_range = np.linspace(-5, 5, 200)
p_range = np.linspace(-5, 5, 200)
wigner_data = qutip.wigner(q_state, x_range, p_range, g=2)

fig, ax = plt.subplots(figsize=(8, 8))
contour = ax.contourf(x_range, p_range, wigner_data, levels=100, cmap="RdBu_r")
ax.set_aspect("equal")
fig.colorbar(contour, ax=ax)
ax.set_xlabel("x quadrature", fontsize=14)
ax.set_ylabel("p quadrature", fontsize=14)
ax.set_title("Wigner Function of a Heralded Non-Gaussian State", fontsize=16)

plt.savefig("nongaussian_wigner.png")
print("\n✅ Plot saved to nongaussian_wigner.png")
plt.show()