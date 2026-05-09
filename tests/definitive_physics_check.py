# File: definitive_physics_check.py
# This script acts as a "ground truth" check. It bypasses any custom device
# logic and manually calculates the expected physical outcome of applying a
# TwoModeSqueezing gate to a vacuum state.

import numpy as np
from thewalrus import hafnian

def main():
    """Performs a manual check of the two-mode squeezing physics."""
    print("--- Definitive Physics Check ---")

    # Parameters
    r = 0.5
    phi = 0.0
    hbar = 2.0

    # 1. Define the initial vacuum state covariance matrix
    cov_vac = np.identity(4) * hbar / 2

    # 2. Define the physically correct symplectic matrix
    c = np.cosh(r)
    s = np.sinh(r)
    cp = np.cos(phi)
    sp = np.sin(phi)
    S_op = np.array([
        [c,    s*cp, 0,    s*sp],
        [s*cp, c,    s*sp, 0   ],
        [0,    s*sp, c,   -s*cp],
        [s*sp, 0,   -s*cp, c   ]
    ])

    # 3. Apply the gate transformation
    final_cov = S_op @ cov_vac @ S_op.T

    # 4. Calculate the hafnian of the resulting state
    final_hafnian = hafnian(final_cov)

    # 5. Compare to the known analytical result
    analytical_hafnian = np.tanh(r)

    print(f"\nHafnian from manual calculation: {final_hafnian:.8f}")
    print(f"Expected Analytical Value (tanh(r)): {analytical_hafnian:.8f}")

    if np.allclose(final_hafnian, analytical_hafnian):
        print("\n✅ SUCCESS: The manual calculation matches the analytical formula.")
        print("This confirms the underlying physics is correct.")
    else:
        print("\n❌ FAILURE: The manual calculation does not match the analytical formula.")

if __name__ == "__main__":
    main()