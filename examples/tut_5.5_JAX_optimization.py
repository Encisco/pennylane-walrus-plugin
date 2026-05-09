# File: examples/tut_5.5_JAX_optimization.py

# This script shows a high-performance, gradient-based optimization using the
# experimental `walrus.advanced` device and the JAX ecosystem. It finds the
# optimal squeezing `r` to maximize the hafnian of a two-mode squeezed state.

# Enable 64-bit precision in JAX
from jax import config
config.update("jax_enable_x64", True)

import pennylane as qml
from pennylane import numpy as pnp
import jax
import jax.numpy as jnp
import optax

# 1. Setup the JAX-aware Device
dev = qml.device("walrus.advanced", wires=2)

# 2. Define the Differentiable Workflow
@qml.qnode(dev, interface="jax")
def circuit(r):
    qml.TwoModeSqueezing(r, 0.0, wires=[0, 1])
    # For this device, qml.expval(qml.Identity) returns the hafnian
    return qml.expval(qml.Identity(wires=[0, 1]))

@jax.jit
def cost_fn(r):
    return -circuit(r)

# 3. The JAX Optimization Loop
r = jnp.array(0.1, dtype=jnp.float64)
optimizer = optax.adam(learning_rate=0.1)
opt_state = optimizer.init(r)
grad_fn = jax.grad(cost_fn)

print("--- Starting JAX-based Hafnian Optimization ---")
for step in range(50):
    g = grad_fn(r)
    updates, opt_state = optimizer.update(g, opt_state)
    r = optax.apply_updates(r, updates)
    if step % 5 == 0:
        hafnian_val = -cost_fn(r)
        print(f"Step {step:2d}: r = {r:.6f}, Hafnian = {hafnian_val:.6f}")

print("\n--- Optimization Complete ---")
print(f"Optimal squeezing parameter: r = {r:.6f}")
print(f"Maximum Hafnian found: {-cost_fn(r):.6f}")