# File: examples/ex_find_dense_subgraphs.py
#
# This example demonstrates an industry-relevant application of GBS: 
# identifying dense subgraphs.
#
# The Problem: Finding the densest subgraph (a subset of nodes with the 
# most edges between them) is a computationally challenging task.
#
# The GBS Solution: By encoding the adjacency matrix of a graph into a 
# Gaussian state, the probability of obtaining a specific photon-counting 
# pattern (sample) is related to the Hafnian of the subgraph. High-click 
# events (samples with many photons) are statistically biased toward 
# dense subgraphs, allowing GBS to act as a heuristic for this problem.

import numpy as np
from thewalrus import quantum
import pennylane as qml
from collections import Counter

# Using our custom operation to inject the graph-encoded Gaussian state
from pennylane_walrus.features.operations import PrepareGaussianState

# --- 1. Graph Encoding ---
# We define a 5-node graph. Node 2 is the most connected (the 'hub').
adj_matrix = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 1],
    [0, 0, 1, 0, 1],
    [0, 0, 1, 1, 0]
])
num_modes = adj_matrix.shape[0]
mu = np.zeros(2 * num_modes)

# The scaling factor 'c' determines the mean photon number.
# Too high, and the state becomes non-physical; too low, and we get no clicks.
scaling_factor = 0.7
cov = quantum.adj_to_qmat(adj_matrix, scaling_factor)

# --- 2. GBS Execution (Phase 4 Simulator) ---
# We use the state-injection simulator with 5000 shots to gather 
# sufficient statistics for the subgraph distribution.
dev = qml.device("walrus.simulator.v4", wires=num_modes, shots=5000)

@qml.qnode(dev)
def sample_graph_state():
    """Injects the Gaussian state encoded with graph topology."""
    PrepareGaussianState(cov=cov, mu=mu, wires=range(num_modes))
    return qml.sample()

# --- 3. Running the Simulation ---
print(f"--- GBS Graph Analysis: Dense Subgraph Identification ---")
print(f"Graph Size: {num_modes} nodes | Samples: 5000")

samples = sample_graph_state()

# --- 4. Post-Processing & Heuristic Analysis ---
# GBS theory suggests that 'high-click' samples (patterns with many photons) 
# are most likely to represent the densest areas of the graph.

# Filter samples for 'high-click' events (total photons >= 3)
samples_as_tuples = [tuple(s) for s in samples]
high_click_samples = [s for s in samples_as_tuples if sum(s) >= 3]

print(f"High-click events detected: {len(high_click_samples)}")

if high_click_samples:
    # Identify the most frequent pattern among high-click events
    most_common_high_click = Counter(high_click_samples).most_common(1)[0][0]
    
    # Map the photon clicks back to node indices
    subgraph_nodes = [i for i, click in enumerate(most_common_high_click) if click > 0]
    
    print("\n--- GBS Heuristic Result ---")
    print(f"Most frequent high-click pattern: {most_common_high_click}")
    print(f"Identified Dense Subgraph Nodes:  {subgraph_nodes}")
    print(f"Note: Node 2 (the graph hub) is expected to be present in dense samples.")
else:
    print("\n No high-click events detected. Increase the scaling_factor or shot count.")