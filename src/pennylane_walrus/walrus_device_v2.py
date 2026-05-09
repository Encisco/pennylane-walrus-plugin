# File: pennylane_walrus/walrus_device_v2.py
# This device represents the "Phase 2" simulator. It is a gate-based device
# that calculates exact analytical expectation values and variances.
#
# By providing direct analytical formulas for observables, this device 
# allows PennyLane to compute gradients using built-in methods (like 
# parameter-shift or finite differences). This architecture is the 
# cornerstone for running Variational Quantum Algorithms (VQAs) 
# within the Walrus ecosystem.

import pennylane as qml
from pennylane.devices import Device, DefaultExecutionConfig
from pennylane.measurements import ExpectationMP
import numpy as np

# Core imports from The Walrus for symplectic physics and validation
from thewalrus.quantum import is_valid_cov
from thewalrus.symplectic import interferometer, two_mode_squeezing

class WalrusDeviceV2(Device):
    """Phase 2: Differentiable Walrus Simulator."""
    
    name = "Walrus Differentiable Simulator"
    short_name = "walrus.differentiable"
    author = "Lisa Encisco"
    version = "2.7.0" 
    
    # Supported Gaussian operations
    operations = {"Squeezing", "Displacement", "Beamsplitter", "TwoModeSqueezing"}
    
    # Supported observables for which analytical expectation values are implemented.
    # Note: "PolyXP" was removed to prioritize stable numerical gradient paths.
    observables = {"NumberOperator", "QuadX", "QuadP", "Identity", "Sum"}

    def __init__(self, wires, shots=None, hbar=2):
        super().__init__(wires=wires, shots=shots)
        self.hbar = hbar
        self._state = {}

    # --- Symplectic Transformation Helpers ---

    def _get_squeezing_symplectic(self, r, phi):
        """Returns the symplectic matrix for a single-mode squeezing transformation."""
        c, s, cp, sp = np.cosh(r), np.sinh(r), np.cos(phi), np.sin(phi)
        return np.array([[c - s * cp, -s * sp], [-s * sp, c + s * cp]])

    def _get_beamsplitter_symplectic(self, theta, phi):
        """Returns the symplectic matrix for a beamsplitter using the interferometer helper."""
        t = np.cos(theta)
        r = np.exp(1j * phi) * np.sin(theta)
        U = np.array([[t, -np.conj(r)], [r, t]])
        return interferometer(U)

    def _get_reduced_state(self, mu, cov, modes):
        """Extracts the reduced mean vector and covariance matrix for specific modes."""
        num_wires = len(self.wires)
        indices = np.concatenate([modes, modes + num_wires])
        return mu[indices], cov[np.ix_(indices, indices)]

    def _embed_transformation(self, op_wires, S, d=None):
        """Maps a local gate transformation into the full multi-mode symplectic space."""
        num_wires = len(self.wires)
        T = np.identity(2 * num_wires)
        d_full = np.zeros(2 * num_wires)
        rows = np.concatenate([op_wires.toarray(), op_wires.toarray() + num_wires])
        T[np.ix_(rows, rows)] = S
        if d is not None:
            d_full[rows] = d
        return T, d_full

    # --- Analytical Expectation Value Engine ---

    def _calculate_expval(self, obs, mu, cov):
        """
        Computes the expectation value of an observable analytically.
        These formulas allow for exact gradients without the noise of sampling.
        """
        modes = obs.wires.toarray()
        mu_r, cov_r = self._get_reduced_state(mu, cov, modes)
        num_modes_r = len(modes)

        if obs.name == "NumberOperator":
            # Formula: <n> = (Tr(cov) + |mu|^2 - M*hbar) / (2*hbar)
            return (np.trace(cov_r) + np.dot(mu_r, mu_r) - num_modes_r * self.hbar) / (2 * self.hbar)
        
        if obs.name == "QuadX":
            return mu_r[0]
        
        if obs.name == "QuadP":
            return mu_r[num_modes_r]
        
        if obs.name == "Identity":
            return 1.0
        
        raise NotImplementedError(f"Observable {obs.name} not supported.")

    def execute(self, circuits, execution_config=DefaultExecutionConfig):
        """Executes Gaussian circuits via symplectic evolution and analytical measurements."""
        results = []
        for circuit in circuits:
            num_wires = len(self.wires)
            
            # Initial Vacuum State
            mu = np.zeros(2 * num_wires)
            cov = np.identity(2 * num_wires) * self.hbar / 2

            # Gate-by-gate symplectic evolution
            for op in circuit.operations:
                d_op = None
                if op.name == "Squeezing":
                    S_op = self._get_squeezing_symplectic(*op.parameters)
                elif op.name == "Displacement":
                    a, phi = op.parameters
                    alpha = a * np.exp(1j * phi)
                    # Mapping displacement alpha to real/imaginary phase-space displacement
                    d_op = 2 * np.array([np.real(alpha), np.imag(alpha)])
                    S_op = np.identity(2 * len(op.wires))
                elif op.name == "Beamsplitter":
                    S_op = self._get_beamsplitter_symplectic(*op.parameters)
                elif op.name == "TwoModeSqueezing":
                    S_op = two_mode_squeezing(*op.parameters)

                S_full, d_full = self._embed_transformation(op.wires, S_op, d_op)
                mu = S_full @ mu + d_full
                cov = S_full @ cov @ S_full.T
            
            self._state = {'mu': mu, 'cov': cov}
            
            if not is_valid_cov(cov, hbar=self.hbar):
                raise qml.QuantumFunctionError("The state's covariance matrix is not valid.")

            # --- Measurement Processing ---
            res = []
            for m in circuit.measurements:
                if isinstance(m, ExpectationMP):
                    obs = m.obs
                    
                    # Support for composite observables (LinearCombinations/Hamiltonians)
                    # This is crucial for VQA cost functions.
                    if isinstance(obs, qml.Hamiltonian) or obs.name == "LinearCombination":
                        # Linearity of expectation values allows us to sum individual terms
                        expval = sum(
                            c * self._calculate_expval(o, mu, cov) for c, o in zip(*obs.terms())
                        )
                    else:
                        # Direct calculation for single observables
                        expval = self._calculate_expval(obs, mu, cov)
                    
                    res.append(expval)
                else:
                    raise NotImplementedError(f"Measurement {m.__class__.__name__} not supported.")
            
            results.append(res[0] if len(res) == 1 else tuple(res))

        return tuple(results)