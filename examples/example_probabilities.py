# File: examples/example_probabilities.py
#
# This script demonstrates the 'qml.probs' measurement on the 
# 'walrus.simulator.v1' device. 
#
# It calculates the Fock-basis probability distribution for a single-mode 
# displaced squeezed state. This is a classic "non-trivial" state in 
# quantum optics: while a pure squeezed state contains only even photon 
# numbers, adding a displacement 'breaks' this symmetry, populating 
# both even and odd photon number states.

import pennylane as qml
from pennylane import numpy as np

# 1. Device Initialization
# When calculating probabilities, 'shots=None' is used to request the 
# exact analytical distribution. The 'cutoff' parameter is essential 
# here as it defines the dimension of the Fock-space truncation.
dev = qml.device("walrus.simulator.v1", wires=1, cutoff=10)

@qml.qnode(dev)
def displaced_squeezed_probabilities(s_r, disp_alpha):
    """
    Constructs a displaced squeezed state and returns the 
    marginal probability distribution in the Fock basis.
    """
    # Apply squeezing magnitude 's_r'
    qml.Squeezing(s_r, 0.0, wires=0)
    
    # Apply displacement magnitude 'disp_alpha'
    qml.Displacement(disp_alpha, 0.0, wires=0)
    
    # Return P(n) for n = 0, 1, ..., cutoff-1
    return qml.probs(wires=0)

# 2. Execution and Analysis
# Parameters chosen to show a clear distribution spread
squeezing = 0.4
displacement = 0.3
probs = displaced_squeezed_probabilities(squeezing, displacement)

print(f"--- Fock Basis Distribution (r={squeezing}, alpha={displacement}) ---")
for n, p in enumerate(probs):
    # Visualize the probability with a simple text-based bar
    bar = "█" * int(p * 50)
    print(f"  P({n:1d}): {p:.6f} {bar}")

# 3. Summation Check
# Truncation error check: The sum should be close to 1.0. If it is significantly 
# lower, the 'cutoff' needs to be increased to capture the tail of the state.
total_p = np.sum(probs)
print(f"\nTotal Probability (Sum): {total_p:.6f}")

if not np.isclose(total_p, 1.0, atol=1e-3):
    print("Warning: Truncation error detected. Consider increasing the cutoff.")
else:
    print("Success: The Fock-space truncation is sufficient for this state.")