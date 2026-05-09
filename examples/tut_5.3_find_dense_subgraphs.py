# File: examples/tut_5.3_find_dense_subgraphs.py
# This script encodes a graph's structure into a quantum state and then runs a
# Gaussian Boson Sampling (GBS) simulation. The most frequent high-photon
# measurement outcomes are then used to identify and visualize the graph's
# densest subgraph.

import numpy as np
import pennylane as qml
from thewalrus import quantum
from collections import Counter
import networkx as nx
import matplotlib.pyplot as plt
from pennylane_walrus.features.operations import PrepareGaussianState

def main():
    """Main function to run the GBS experiment, analysis, and visualization."""
    
    # --- 1. Define the Graph ---
    adj_matrix = np.array([
        [0, 1, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 1, 0, 1, 1],
        [0, 0, 1, 0, 1],
        [0, 0, 1, 1, 0]
    ])
    graph = nx.from_numpy_array(adj_matrix)

    # --- 2. Encode the Graph into a Quantum State ---
    num_modes = adj_matrix.shape[0]
    mu = np.zeros(2 * num_modes)
    scaling_factor = 0.7
    cov = quantum.adj_to_qmat(adj_matrix, scaling_factor)

    # --- 3. Set up and Run the GBS Simulation ---
    dev = qml.device("walrus.simulator.v4", wires=num_modes, shots=5000)

    @qml.qnode(dev)
    def sample_graph_state():
        PrepareGaussianState(cov=cov, mu=mu, wires=range(num_modes))
        return qml.sample()

    print("\n--- Running GBS simulation to find dense subgraphs ---")
    samples = sample_graph_state()
    print(f"✅ Generated {len(samples)} samples from the graph state.")

    # --- 4. Analyze the Results to Find the Subgraph ---
    subgraph_nodes = []
    samples_as_tuples = [tuple(s) for s in samples]
    high_click_samples = [s for s in samples_as_tuples if sum(s) >= 3]

    if high_click_samples:
        most_common_high_click = Counter(high_click_samples).most_common(1)[0][0]
        subgraph_nodes = [i for i, click in enumerate(most_common_high_click) if click > 0]
        
        print("\n--- Analysis Complete ---")
        print(f"The most frequent 'high-click' sample pattern is: {most_common_high_click}")
        print(f"This corresponds to the subgraph with nodes: {subgraph_nodes}")
    else:
        print("\nNo high-click events were detected.")

    # --- 5. Visualize the Graph with the Result ---
    # Get the edges that are part of the identified subgraph
    subgraph_object = graph.subgraph(subgraph_nodes)
    subgraph_edges = list(subgraph_object.edges())
    
    # Create a list of widths for all edges in the original graph
    edge_widths = []
    for edge in graph.edges():
        # If an edge is in our result, make it thick
        if edge in subgraph_edges or (edge[1], edge[0]) in subgraph_edges:
            edge_widths.append(3.0)
        else:
            edge_widths.append(0.5)

    # Draw the graph using the custom widths
    plt.figure(figsize=(8, 8))
    pos = nx.kamada_kawai_layout(graph) # Calculate node positions
    
    nx.draw_networkx_nodes(graph, pos, node_color='skyblue', node_size=700)
    nx.draw_networkx_edges(graph, pos, width=edge_widths, edge_color='gray')
    nx.draw_networkx_labels(graph, pos, font_weight='bold')
    
    plt.title("Input Graph with Densest Subgraph Highlighted", fontsize=16)
    plt.savefig("output_graph_highlighted.png")
    print("\n✅ Graph visualization with highlighted result saved to output_graph_highlighted.png")
    plt.show()

# --- Execution Guard ---
if __name__ == "__main__":
    main()