# File: pennylane_walrus/features/gkp_states.py
# This module provides utility functions for generating standard Gaussian 
# states in their covariance matrix and mean vector representations. 
#
# These utilities are designed to be used in conjunction with the 
# state-injection devices (WalrusDeviceV4 and V5). By automating the 
# construction of these matrices, we ensure that the physical 
# correlations and vacuum noise levels (hbar/2) are handled consistently.

from pennylane import numpy as np
from thewalrus.quantum import is_valid_cov

def create_displaced_squeezed_state(s, mu_params=None, num_modes=1, hbar=2):
    """
    Constructs the covariance matrix and mean vector for a displaced 
    squeezed state (a basic building block for CV quantum communication).

    Args:
        s (float): The squeezing parameter (s >= 0).
        mu_params (list or np.ndarray): Displacement parameters for each mode.
            Must be ordered as [x_0, x_1, ..., p_0, p_1, ...].
        num_modes (int): The number of modes (wires).
        hbar (float): The value of the reduced Planck constant.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Covariance matrix (2*num_modes x 2*num_modes)
            - Mean vector (2*num_modes)
    """
    if s < 0:
        raise ValueError("Squeezing parameter 's' must be non-negative.")

    # --- Covariance Matrix Construction ---
    # Squeezing reduces noise in one quadrature (x) and increases it in 
    # the other (p) to satisfy the Heisenberg uncertainty relation.
    var_x = (hbar / 2) * np.exp(-2 * s)
    var_p = (hbar / 2) * np.exp(2 * s)
    
    # Organize variances into the standard [x...x, p...p] quadrature order.
    variances = np.concatenate([np.full(num_modes, var_x), np.full(num_modes, var_p)])
    cov = np.diag(variances)

    # --- Mean Vector Construction ---
    if mu_params is None:
        # Default to the origin of phase space (vacuum center)
        mu = np.zeros(2 * num_modes)
    else:
        if len(mu_params) != 2 * num_modes:
            raise ValueError(f"mu_params must have length 2 * num_modes ({2 * num_modes}).")
        mu = np.array(mu_params)

    return cov, mu

def create_two_mode_squeezed_state(r, phi=0.0, hbar=2):
    """
    Constructs the covariance matrix for a Two-Mode Squeezed Vacuum (TMSV).
    
    The TMSV is a fundamental entangled state where the two modes are 
    correlated in their positions and anti-correlated in their momenta.
    This is the core state used in EPR-style experiments and entanglement swapping.

    Args:
        r (float): Squeezing magnitude (r >= 0).
        phi (float): Squeezing phase (angle of the squeezing in phase space).
        hbar (float): The value of the reduced Planck constant.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - 4x4 Covariance matrix representing the entangled modes.
            - 4-element zero mean vector (as it is a vacuum-centered state).
    """
    if r < 0:
        raise ValueError("Squeezing parameter 'r' must be non-negative.")

    # Trigonometric components for the symplectic transformation
    cp = np.cosh(2 * r)
    sp = np.sinh(2 * r) * np.cos(phi)
    spp = np.sinh(2 * r) * np.sin(phi)

    # Construct the 4x4 Covariance Matrix.
    # The off-diagonal blocks represent the inter-mode entanglement.
    # The structure follows the [x1, x2, p1, p2] quadrature convention.
    cov = (hbar / 2) * np.array([
        [   cp,    sp,    0,   spp],
        [   sp,    cp,   spp,    0],
        [    0,   spp,   cp,   -sp],
        [   spp,    0,   -sp,   cp]
    ])

    # TMSV has a zero mean (it is a centered Gaussian state)
    mu = np.zeros(4)

    return cov, mu