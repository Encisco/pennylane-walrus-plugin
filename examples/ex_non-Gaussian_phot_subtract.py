# File: examples/8_plot_nongaussian_wigner.py
#
# This advanced example demonstrates the generation and visualization of 
# Non-Gaussian states via Heralding (Post-selection).
#
# The Workflow:
# 1. Start with a Gaussian entangled state: Two-Mode Squeezed Vacuum (TMSV).
# 2. Perform a "heralding" measurement: We post-select on finding exactly 
#    2 photons in Mode 1.
# 3. Analyze the result: Due to the quantum correlations in the TMSV, 
#    Mode 0 collapses into a non-Gaussian state (specifically, a Fock state |2>).
# 4. Visualization: We plot the Wigner function to observe the non-classical 
#    features (negativity) of the heralded state.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
import qutip
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state

# 1. Generate the Source Entanglement
# We create a Two-Mode Squeezed Vacuum state. The squeezing parameter 'r' 
# determines the strength of the correlations between the two modes.
r_param = 0.9
cov, mu = create_two_mode_squeezed_state(r=r_param)
cutoff = 10 # Fock-space truncation for the heralded state vector

# 2. Heralding / Post-Selection Logic
# We 'herald' a state in Mode 0 by defining a successful measurement 
# outcome in Mode 1. Here, we look for n=2 photons.
# The 'quantum.state_vector' utility from The Walrus handles the 
# partial trace and renormalization automatically.
postselection = {1: 2} 
heralded_state_vector = quantum.state_vector(
    mu, cov, post_select=postselection, normalize=True, cutoff=cutoff
)

# 3. Phase-Space Visualization (Wigner Function)
# We use QuTiP to transform the state vector into a Wigner distribution.
# The Wigner function provides a complete quasiprobability distribution 
# of the state in the (x, p) phase space.
q_state = qutip.Qobj(heralded_state_vector, dims=[[cutoff], [1]])
x_range = np.linspace(-5, 5, 200)
p_range = np.linspace(-5, 5, 200)

# Calculate Wigner data (g=2 corresponds to the hbar=2 convention)
wigner_data = qutip.wigner(q_state, x_range, p_range, g=2)

# 4. Plotting
fig, ax = plt.subplots(figsize=(8, 8))
contour = ax.contourf(x_range, p_range, wigner_data, levels=100, cmap="RdBu_r")
ax.set_aspect("equal")
fig.colorbar(contour, ax=ax, label="Wigner Function Value")

ax.set_xlabel("x quadrature", fontsize=12)
ax.set_ylabel("p quadrature", fontsize=12)
ax.set_title(f"Wigner Function: Heralded State (Post-selected on n=2)", fontsize=14)

# Fock states (n > 0) are characterized by negative regions in the Wigner 
# function—a definitive signature of non-classicality.
print("--- Non-Gaussian State Heralding Complete ---")
print(f"Heralded Mode 1 outcome: {postselection[1]} photons")
print("✅ Wigner plot generated. Look for negativity (blue regions) near the origin.")

plt.savefig("nongaussian_wigner.png")
plt.show()