# File: pennylane_walrus/walrus_device_v1.py
# This device represents the "Phase 1" simulator. It is a gate-based device
# that simulates continuous-variable (CV) circuits using The Walrus backend.
# It evolves the quantum state by applying symplectic transformations to the 
# mean vector and covariance matrix. This device is particularly focused on 
# Gaussian Boson Sampling (GBS) and provides robust support for PNR sampling 
# and Fock-basis probability calculations.

import pennylane as qml
from pennylane.devices import Device, DefaultExecutionConfig
from pennylane.measurements import SampleMP, ProbabilityMP, StateMP, ExpectationMP
import numpy as np

# --- Core The Walrus Imports ---
from thewalrus.quantum import probabilities, is_valid_cov
from thewalrus.samples import generate_hafnian_sample # Note: No longer used for sampling
from thewalrus.symplectic import interferometer, two_mode_squeezing

class WalrusDeviceV1(Device):
    """Phase 1 Walrus GBS Simulator."""
    
    name = "Walrus GBS Simulator V1"
    short_name = "walrus.simulator.v1"
    author = "Lisa Encisco"
    version = "1.3.0" 
    operations = {"Squeezing", "Displacement", "Beamsplitter", "TwoModeSqueezing"}
    observables = {"NumberOperator"}

    def __init__(self, wires, shots=None, cutoff=10, hbar=2):
        super().__init__(wires=wires, shots=shots)
        self.cutoff = cutoff
        self.hbar = hbar
        self._state = {}

    def _get_squeezing_symplectic(self, r, phi):
        """Generates the symplectic transformation matrix for a Squeezing gate."""
        c, s, cp, sp = np.cosh(r), np.sinh(r), np.cos(phi), np.sin(phi)
        return np.array([[c - s * cp, -s * sp], [-s * sp, c + s * cp]])

    def _get_beamsplitter_symplectic(self, theta, phi):
        """Generates the symplectic transformation matrix for a Beamsplitter."""
        t = np.cos(theta)
        r = np.exp(1j * phi) * np.sin(theta)
        U = np.array([[t, -np.conj(r)], [r, t]])
        return interferometer(U)

    def _get_reduced_state(self, mu, cov, modes):
        """Extracts the mean vector and covariance matrix for a subset of modes."""
        num_wires = len(self.wires)
        # Ensure the final indices array is of integer type to prevent NumPy indexing errors.
        indices = np.concatenate([modes, modes + num_wires]).astype(int)
        return mu[indices], cov[np.ix_(indices, indices)]

    def _embed_transformation(self, op_wires, S, d=None):
        """Embeds a local symplectic transformation into the full system space."""
        num_wires = len(self.wires)
        T = np.identity(2 * num_wires)
        d_full = np.zeros(2 * num_wires)
        rows = np.concatenate([op_wires.toarray(), op_wires.toarray() + num_wires])
        T[np.ix_(rows, rows)] = S
        if d is not None:
            d_full[rows] = d
        return T, d_full

    def execute(self, circuits, execution_config=DefaultExecutionConfig):
        """Executes a batch of quantum circuits and returns the measurement results."""
        results = []
        for circuit in circuits:
            num_wires = len(self.wires)
            
            # Initialize the vacuum state
            mu = np.zeros(2 * num_wires)
            cov = np.identity(2 * num_wires) * self.hbar / 2

            # Evolve the state through the circuit operations
            for op in circuit.operations:
                d_op = None
                if op.name == "Squeezing":
                    S_op = self._get_squeezing_symplectic(*op.parameters)
                elif op.name == "Displacement":
                    a, phi = op.parameters
                    alpha = a * np.exp(1j * phi)
                    d_op = np.sqrt(2 * self.hbar) * np.array([np.real(alpha), np.imag(alpha)])
                    S_op = np.identity(2 * len(op.wires))
                elif op.name == "Beamsplitter":
                    S_op = self._get_beamsplitter_symplectic(*op.parameters)
                elif op.name == "TwoModeSqueezing":
                    S_op = two_mode_squeezing(*op.parameters)

                # Update global state via affine transformation
                S_full, d_full = self._embed_transformation(op.wires, S_op, d_op)
                mu = S_full @ mu + d_full
                cov = S_full @ cov @ S_full.T

            self._state = {'mu': mu, 'cov': cov}
            
            # Safety check: Ensure the resulting state remains physical
            if not is_valid_cov(cov, hbar=self.hbar):
                raise qml.QuantumFunctionError("The sequence of operations resulted in a non-physical covariance matrix.")

            res = []
            for measurement in circuit.measurements:
                if isinstance(measurement, SampleMP):
                    # --- Sampling Logic ---
                    if not self.shots:
                        raise qml.QuantumFunctionError("Shots must be specified for sampling.")

                    # Reduce the state to only the measured modes for efficiency
                    modes = measurement.wires.toarray()
                    mu_r, cov_r = self._get_reduced_state(mu, cov, modes)

                    # --- Robust Numba Workaround ---
                    # Explicitly cast to float64 to ensure compatibility with Numba-compiled backend code.
                    mu_r_safe = np.array(mu_r, dtype=np.float64)
                    cov_r_safe = np.array(cov_r, dtype=np.float64)
                    cutoff_safe = int(self.cutoff)
                    
                    # Compute joint probabilities in the Fock basis
                    probs = probabilities(mu_r_safe, cov_r_safe, cutoff=cutoff_safe)
                    
                    # Flatten and renormalize to handle cutoff truncation
                    flat_probs = probs.flatten()
                    prob_sum = np.sum(flat_probs)
                    if not np.isclose(prob_sum, 1.0):
                        flat_probs /= prob_sum
                    
                    # Generate photon number outcomes and sample based on probability weights
                    outcomes = np.array(list(np.ndindex(*probs.shape)))
                    sampled_indices = np.random.choice(
                        len(outcomes), size=self.shots.total_shots, p=flat_probs
                    )
                    
                    res.append(outcomes[sampled_indices])

                elif isinstance(measurement, ProbabilityMP):
                    # Return the full Fock-basis probability distribution
                    modes = measurement.wires.toarray()
                    mu_r, cov_r = self._get_reduced_state(mu, cov, modes)
                    res.append(probabilities(mu_r, cov_r, cutoff=self.cutoff))

                elif isinstance(measurement, StateMP):
                    # Return the Gaussian state parameters (mu and cov)
                    res.append(self._state)
                
                elif isinstance(measurement, ExpectationMP):
                    # Analytical calculation for the expectation value of the NumberOperator
                    obs = measurement.obs
                    if obs.name == "NumberOperator":
                        modes = obs.wires.toarray()
                        mu_r, cov_r = self._get_reduced_state(mu, cov, modes)
                        expval = (np.sum(mu_r**2) + np.trace(cov_r) - len(modes) * self.hbar) / (2 * self.hbar)
                        res.append(expval)
                    else:
                        raise NotImplementedError(f"Observable {obs.name} not supported.")
                
                else:
                    raise NotImplementedError(f"Measurement {measurement.__class__.__name__} not supported.")
            
            # Aggregate results for the circuit
            final_res = res[0] if len(res) == 1 else tuple(res)
            results.append(final_res)

        return tuple(results)