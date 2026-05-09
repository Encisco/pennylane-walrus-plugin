# File: examples/example_sampling.py
#
# This script demonstrates the PNR (Photon Number Resolving) sampling 
# capabilities of the 'walrus.simulator.v1' device. 
#
# It simulates a fundamental experiment in quantum optics: the generation 
# of a Two-Mode Squeezed Vacuum (TMSV). In this state, photons are 
# generated in pairs, leading to a "twin-beam" correlation where the 
# photon count in Mode 0 must always match the count in Mode 1.

import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

# 1. Device Initialization
# We request 1000 shots. A cutoff of 15 is chosen to ensure the 
# Fock-space truncation does not cut off the tail of the distribution 
# for a squeezing parameter of r=1.0.
dev = qml.device("walrus.simulator.v1", wires=2, shots=1000, cutoff=15)

@qml.qnode(dev)
def tmsv_sampling_circuit(r_val):
    """
    Prepares a Two-Mode Squeezed Vacuum state and performs 
    simultaneous PNR measurement on both modes.
    """
    # Prepare the entangled state with squeezing magnitude 'r'
    qml.TwoModeSqueezing(r_val, 0.0, wires=[0, 1])
    
    # Return independent photon-number samples for each wire
    return qml.sample(wires=[0, 1])

# 2. Execution
# Run the simulation with r=1.0 (representing significant squeezing)
r = 1.0
samples = tmsv_sampling_circuit(r)

# 3. Verification of Quantum Correlations
# For a TMSV state, the photon-number outcomes n_0 and n_1 are 
# perfectly correlated (n_0 = n_1).
print(f"--- TMSV Twin-Beam Correlation Check (r={r}) ---")
print("First 10 samples [Mode 0, Mode 1]:")

for i in range(10):
    n0, n1 = samples[i]
    # Check for perfect correlation
    is_twin = "✅" if n0 == n1 else "❌"
    print(f"  Sample {i:02d}: [{n0}, {n1}] {is_twin}")

# 4. Statistical Analysis and Visualization
# While the modes are correlated, the marginal distribution of a single 
# mode follows a thermal (Bose-Einstein) distribution.
plt.figure(figsize=(8, 5))
plt.hist(samples[:, 0], bins=np.arange(0, 11) - 0.5, rwidth=0.8, color='skyblue', edgecolor='black')
plt.xlabel("Photon Number (n)")
plt.ylabel("Frequency")
plt.title(f"Marginal Photon Distribution of TMSV (Mode 0, r={r})")
plt.xticks(np.arange(0, 11))
plt.grid(axis='y', alpha=0.3)

print("\nClose the plot window to finish the script.")
plt.show()