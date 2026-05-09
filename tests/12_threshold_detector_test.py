# File: 12_threshold_detector_test.py
#
# This script performs a comparative analysis between ideal and realistic 
# photonic measurements using the 'walrus.threshold_simulator'.
#
# The Experiment: We encode a 5-node graph into a Gaussian state and 
# attempt to identify the densest subgraph using GBS.
#
# The Variables:
# 1. PNR (Photon Number Resolving): Detectors return the exact number 
#    of photons (0, 1, 2, 3...). High-information but hardware-intensive.
# 2. Threshold Detectors: Detectors only return binary "clicks" (0 or 1). 
#    Low-information but the current standard for near-term hardware.

import numpy as np
from thewalrus import quantum
import pennylane as qml
from collections import Counter
from pennylane_walrus.features.operations import PrepareGaussianState

# --- 1. Graph Topology & Encoding ---
# Node 2 is the central 'hub' of this graph.
adj_matrix = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 1],
    [0, 0, 1, 0, 1],
    [0, 0, 1, 1, 0]
])
num_modes = adj_matrix.shape[0]
mu = np.zeros(2 * num_modes)
scaling_factor = 0.7
cov = quantum.adj_to_qmat(adj_matrix, scaling_factor)

# --- 2. Simulation A: The "Gold Standard" (PNR Detectors) ---
print("--- [Simulation A] Perfect PNR Resolution (n = 0, 1, 2...) ---")

# Default detector_type is usually "pnr"
dev_pnr = qml.device("walrus.threshold_simulator", wires=num_modes, shots=5000)

@qml.qnode(dev_pnr)
def sample_with_pnr():
    PrepareGaussianState(cov=cov, mu=mu, wires=range(num_modes))
    return qml.sample()

samples_pnr = sample_with_pnr()
# Filter for "high-photon" events (total photons across modes >= 3)
pnr_high_clicks = [tuple(s) for s in samples_pnr if sum(s) >= 3]

if pnr_high_clicks:
    most_common_pnr = Counter(pnr_high_clicks).most_common(1)[0][0]
    pnr_subgraph = [i for i, click in enumerate(most_common_pnr) if click > 0]
    print(f"   > PNR Pattern:   {most_common_pnr}")
    print(f"   > PNR Subgraph:  {pnr_subgraph}")
else:
    print("   > No high-photon events detected.")


# --- 3. Simulation B: Realistic Hardware (Threshold Detectors) ---
print("\n--- [Simulation B] Binary Threshold Resolution (n = 0 or 1) ---")

# Explicitly switching the device logic to binary thresholding
dev_threshold = qml.device(
    "walrus.threshold_simulator", 
    wires=num_modes, 
    shots=5000, 
    detector_type="threshold"
)

@qml.qnode(dev_threshold)
def sample_with_threshold():
    PrepareGaussianState(cov=cov, mu=mu, wires=range(num_modes))
    return qml.sample()

samples_threshold = sample_with_threshold()
# Filter for "high-click" events (total clicks across modes >= 3)
threshold_high_clicks = [tuple(s) for s in samples_threshold if sum(s) >= 3]

if threshold_high_clicks:
    most_common_threshold = Counter(threshold_high_clicks).most_common(1)[0][0]
    threshold_subgraph = [i for i, click in enumerate(most_common_threshold) if click > 0]
    print(f"   > Threshold Pattern:  {most_common_threshold}")
    print(f"   > Threshold Subgraph: {threshold_subgraph}")
else:
    print("   > No high-click events detected.")

print("\n✅ Hardware Resolution Comparison Complete.")