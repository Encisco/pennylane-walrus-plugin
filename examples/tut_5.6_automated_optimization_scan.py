# File: tut_5.6_automated_optimization_scan.py

# Enables 64-bit precision in JAX
from jax import config
config.update("jax_enable_x64", True)

import pennylane as qml
import jax
import jax.nn
import jax.numpy as jnp
import optax
import matplotlib.pyplot as plt

# =============================================================
#  Part 1: Core Functions
# =============================================================


wires = 4
dev = qml.device("walrus.advanced", wires=wires)
# Set the desired upper bound for the squeezing parameter
R_MAX = 3.0

# A purely classical helper function
def get_physical_r_values(params):
    a01, a23, a12 = params[0], params[2], params[4]
    r01 = R_MAX * jax.nn.sigmoid(a01)
    r23 = R_MAX * jax.nn.sigmoid(a23)
    r12 = R_MAX * jax.nn.sigmoid(a12)
    return r01, r23, r12

# The QNode ONLY performs the quantum computation
@qml.qnode(dev, interface="jax")
def quantum_circuit(params):
    r01, r23, r12 = get_physical_r_values(params)
    phi01, phi23, phi12 = params[1], params[3], params[5]
    qml.TwoModeSqueezing(r01, phi01, wires=[0, 1])
    qml.TwoModeSqueezing(r23, phi23, wires=[2, 3])
    qml.TwoModeSqueezing(r12, phi12, wires=[1, 2])
    return qml.expval(qml.Identity(wires=[0, 3]))

# The cost function combines the quantum result with a classical penalty
def cost_fn(params, lambda_penalty):
    hafnian_val = quantum_circuit(params)
    r01, r23, r12 = get_physical_r_values(params)
    penalty = lambda_penalty * (jnp.sinh(r01)**2 + jnp.sinh(r23)**2 + jnp.sinh(r12)**2)
    return -hafnian_val + penalty

# =============================================================
#  Part 2: Main Experiment Logic
# =============================================================
# We wrap the entire experiment in a main() function.

def main():
    """Runs the full hyperparameter scan and generates plots."""
    print("--- Tutorial 5.6: Automated Hyperparameter Scan ---")
    
    # Define the lambda values to scan over, covering the transition region
    lambda_scan_values = [1.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0]
    # Lists to store the final results for plotting
    final_r_results = []
    final_hafnian_results = []

    for current_lambda in lambda_scan_values:
        print(f"\n--- Running Optimization for Lambda = {current_lambda:.2f} ---")
        
        current_cost_fn = lambda p: cost_fn(p, current_lambda)
        
        # Setup optimizer for this run
        num_params = 6
        key = jax.random.PRNGKey(42)
        initial_params = jax.random.normal(key, shape=(num_params,), dtype=jnp.float64)
        optimizer = optax.adam(learning_rate=0.1)
        opt_state = optimizer.init(initial_params)
        grad_fn = jax.jit(jax.grad(current_cost_fn))
        
        params = initial_params
        for step in range(150):
            g = grad_fn(params)
            updates, opt_state = optimizer.update(g, opt_state)
            params = optax.apply_updates(params, updates)

        # After optimization, get and store the final results
        final_hafnian = quantum_circuit(params)
        final_r_values = get_physical_r_values(params)
        
        print(f"--> Complete. Final hafnian: {final_hafnian:.4f}, Final r01: {final_r_values[0]:.4f}")
        
        final_hafnian_results.append(final_hafnian)
        final_r_results.append(final_r_values[0])

# =============================================================
#  Part 3: Generate Plots
# =============================================================

    print("\n--- Generating Summary Plots ---")

    # Plot 1
    plt.figure(figsize=(10, 6))
    plt.plot(lambda_scan_values, final_r_results, 'o-', markerfacecolor='royalblue', markeredgecolor='black', markersize=8, color='skyblue')
    plt.xscale('log')
    plt.xlabel("Penalty Strength ($\lambda$)", fontsize=14)
    plt.ylabel("Final Optimized Squeezing ($r_{01}$)", fontsize=14)
    plt.title("Optimal Squeezing vs. Energy Cost", fontsize=16)
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('final_plot_r_vs_lambda.png')
    print("Plot 1 saved as final_plot_r_vs_lambda.png")

    # Plot 2
    # Plotting |Hafnian| vs lambda (taking the absolute value and handling potential zeros)
    abs_hafnian_results = [abs(h) if h != 0 else 1e-9 for h in final_hafnian_results] # Avoid log of zero
    plt.figure(figsize=(10, 6))
    plt.plot(lambda_scan_values, abs_hafnian_results, 'o-')
    plt.xscale('log')
    plt.yscale('log')
    plt.title("Absolute Value of Achieved Hafnian vs. Energy Cost")
    plt.xlabel("Penalty Strength (lambda)")
    plt.ylabel("Absolute Value of Final Optimized Hafnian")
    plt.savefig('final_plot_abs_hafnian_vs_lambda.png')
    print("Plot 2 saved as final_plot_abs_hafnian_vs_lambda.png")

# execution guard
if __name__ == "__main__":
    main()