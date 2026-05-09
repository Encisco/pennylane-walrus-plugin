# File: tests/ph4-test_state_creation.py
#
# This utility test validates the 'Feature Layer' of the plugin.
#
# Specifically, it verifies the 'create_displaced_squeezed_state' helper.
# In Gaussian quantum optics, a state is defined by:
# 1. Covariance Matrix (2N x 2N): Encodes the noise and squeezing.
# 2. Mean Vector (2N): Encodes the displacement in phase space (x, p).
#
# Ensuring these are constructed with the correct dimensionality and 
# alignment is a prerequisite for successful Phase 4 'State Injection'.

import numpy as np
import sys
import os

# --- Boilerplate: Local Module Discovery ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state

print("--- Feature Validation: Gaussian State Generator ---")

# Test Parameters: 1-mode state (2D phase space)
s_param = 1.0
num_wires = 1
# Displacement vector: [x_shift, p_shift]
displacement = [0.5, -0.5]

print(f"\nGenerating {num_wires}-mode state | s={s_param} | displacement={displacement}")

cov_matrix, mu_vector = create_displaced_squeezed_state(
    s=s_param,
    mu_params=displacement,
    num_modes=num_wires
)

# --- Verification Phase ---

# 1. Covariance Matrix Geometry
# For N modes, the covariance matrix must be 2N x 2N.
print("\n[Check 1] Covariance Matrix Geometry")
print(np.round(cov_matrix, 4))
assert cov_matrix.shape == (2 * num_wires, 2 * num_wires)
print(f" > ✅ VERIFIED: Shape is correct ({cov_matrix.shape}).")

# 2. Mean Vector Geometry
# For N modes, the mean vector must be of length 2N.
print("\n[Check 2] Mean Vector Geometry")
print(mu_vector)
assert mu_vector.shape == (2 * num_wires,)
print(f" > ✅ VERIFIED: Shape is correct ({mu_vector.shape}).")

# 3. Value Mapping
# Ensures the displacement parameters were correctly mapped to the mu vector.
print("\n[Check 3] Parameter Mapping Integrity")
assert np.all(mu_vector == displacement)
print(" > ✅ VERIFIED: Mean vector correctly reflects displacement input.")

print("\n--- Feature Validation Complete ---")