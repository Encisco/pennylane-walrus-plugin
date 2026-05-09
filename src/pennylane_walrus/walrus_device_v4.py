# File: pennylane_walrus/walrus_device_v4.py
# This device represents the "Phase 4" simulator. It introduces a specialized
# "state-injection" paradigm designed for high-performance sampling.
#
# Instead of decomposing a circuit into individual gates, this device allows 
# a user to directly provide a Gaussian state's covariance matrix and mean 
# vector. This is particularly useful for Gaussian Boson Sampling (GBS) 
# research, where the target state is often pre-computed or derived from 
# external physical models.

import numpy as np
import pennylane as qml
from pennylane.devices import Device, DefaultExecutionConfig
from pennylane.measurements import SampleMP

# --- Core The Walrus Imports ---
# hafnian_sample_state is the optimized engine for generating photon-number
# samples directly from Gaussian parameters.
from thewalrus.samples import hafnian_sample_state

# Custom PennyLane operation used as a data container for the Gaussian state.
from .features.operations import PrepareGaussianState

class WalrusDeviceV4(Device):
    """
    State-Injection Walrus Simulator.
    
    Specializes in the direct preparation of Gaussian states followed by 
    high-fidelity sampling using perfect photon-number-resolving (PNR) detectors.
    """
    
    # --- 1. Device Metadata ---
    name = 'PennyLane-Walrus State Injection Simulator'
    short_name = 'walrus.simulator.v4'
    author = 'Lisa Encisco'
    version = '4.0.0'
    pennylane_requires = '>=0.41.0'

    # --- 2. Supported Operations and Observables ---
    # This device is specialized: it accepts state preparation but not gate evolution.
    operations = {"PrepareGaussianState"}
    observables = {"Samples"}

    def __init__(self, wires, shots=1000, cutoff=7, hbar=2):
        """
        Initializes the device with Fock space truncation and physical constants.

        Args:
            wires (int): Number of modes.
            shots (int): Default sample count.
            cutoff (int): Fock space truncation dimension for the sampler.
            hbar (float): The reduced Planck constant value.
        """
        super().__init__(wires=wires, shots=shots)
        self.hbar = hbar
        self.cutoff = cutoff
        self._state = {} # Container for mu and cov
        self.reset()

    def reset(self):
        """Resets the internal representation to the vacuum state."""
        num_wires = len(self.wires)
        # Vacuum: Diagonal covariance (hbar/2) and zero mean.
        self._state['cov'] = np.identity(2 * num_wires) * self.hbar / 2
        self._state['mu'] = np.zeros(2 * num_wires)
    
    # --- 3. Execution Pipeline ---
    def execute(self, circuits, execution_config=DefaultExecutionConfig):
        """
        Executes a batch of state-injection circuits.
        
        This method bypasses standard gate decomposition and directly 
        interfaces with the Walrus sampling engine.
        """
        results = []
        for circuit in circuits:
            self.reset()

            # --- 3a. State Preparation ---
            if not circuit.operations:
                # Default to sampling from vacuum if no state is injected.
                pass 
            elif isinstance(circuit.operations[0], PrepareGaussianState):
                prep_op = circuit.operations[0]
                
                # Extract pre-computed state parameters from the custom operation.
                self._state['cov'] = prep_op.hyperparameters['cov']
                self._state['mu'] = prep_op.hyperparameters['mu']
                
                # Enforcement: This device acts as a pure sampler for injected states.
                if len(circuit.operations) > 1:
                    raise NotImplementedError(
                        "Device v4 supports only a single PrepareGaussianState operation per circuit."
                    )
            else:
                raise NotImplementedError(
                    f"Unsupported operation: {circuit.operations[0].name}. "
                    "Use 'PrepareGaussianState' for this device."
                )

            # --- 3b. High-Performance Sampling ---
            n_samples = self.shots.total_shots
            samples = self.sample_gbs(self._state['cov'], self._state['mu'], n_samples)
            results.append(samples)

        return tuple(results)

    # --- 4. The Walrus Integration ---
    def sample_gbs(self, cov, mu, n_samples):
        """
        Wrapper for the Walrus hafnian_sample_state function.
        
        This generates PNR samples via the Hafnian of the state's 
        covariance matrix—the gold standard for GBS simulation.
        """
        return hafnian_sample_state(
            cov=cov,
            samples=n_samples,
            mean=mu,
            hbar=self.hbar,
            cutoff=self.cutoff
        )