# File: pennylane_walrus/walrus_device_v5.py
# This device represents the "Phase 5" simulator—the most feature-complete 
# state-based device in the suite. It extends the state-injection model 
# of Phase 4 by introducing realistic hardware simulation.
#
# A critical feature of this device is its dual-mode detector support:
# 1. PNR Detectors: Perfect photon-number-resolving simulation (Hafnian).
# 2. Threshold Detectors: Realistic binary "click/no-click" simulation 
#    using the Torontonian function—the standard model for current 
#    photonic quantum hardware.

import numpy as np
import pennylane as qml
from pennylane.devices import Device, DefaultExecutionConfig
from pennylane.measurements import SampleMP, ProbabilityMP

# Core The Walrus engines for dual-mode detection
from thewalrus.samples import hafnian_sample_state, torontonian_sample_state
from thewalrus import quantum

# Custom operation for injecting Gaussian states directly into the pipeline
from .features.operations import PrepareGaussianState

class WalrusDeviceV5(Device):
    """
    Dual-Mode State-Injection Simulator.
    
    Provides a high-performance interface for GBS research, supporting 
    both ideal PNR detection and hardware-realistic threshold detection.
    """
    
    # --- 1. Device Metadata ---
    name = 'PennyLane-Walrus Dual-Mode Simulator'
    short_name = 'walrus.threshold_simulator'
    author = 'Lisa Encisco'
    version = '5.0.0'
    pennylane_requires = '>=0.41.0'

    # --- 2. Supported Capabilities ---
    operations = {"PrepareGaussianState"}
    observables = {"Samples", "Probability"}

    def __init__(self, wires, shots=1000, detector_type="pnr", cutoff=7, hbar=2):
        """
        Initializes the device with a specific detector model.

        Args:
            wires (int): Number of modes.
            shots (int): Sample count.
            detector_type (str): "pnr" for exact counts, "threshold" for binary clicks.
            cutoff (int): Fock space truncation for PNR calculations.
            hbar (float): The reduced Planck constant.
        """
        super().__init__(wires=wires, shots=shots)
        self.hbar = hbar
        self.cutoff = cutoff

        # Hardware Model Validation
        if detector_type not in ["pnr", "threshold"]:
            raise ValueError("detector_type must be 'pnr' or 'threshold'.")
        self.detector_type = detector_type
        
        self._state = {}
        self.reset()

    def reset(self):
        """Resets to a standard multi-mode vacuum state."""
        num_wires = len(self.wires)
        self._state['cov'] = np.identity(2 * num_wires) * self.hbar / 2
        self._state['mu'] = np.zeros(2 * num_wires)

    # --- 3. Execution Pipeline ---
    def execute(self, circuits, execution_config=DefaultExecutionConfig):
        """
        Processes circuits by injecting Gaussian states and applying 
        the selected detector physics.
        """
        results = []
        for circuit in circuits:
            self.reset()

            # --- 3a. State Injection ---
            if not circuit.operations:
                pass # Vacuum state
            elif isinstance(circuit.operations[0], PrepareGaussianState):
                prep_op = circuit.operations[0]
                self._state['cov'] = prep_op.hyperparameters['cov']
                self._state['mu'] = prep_op.hyperparameters['mu']
            else:
                raise NotImplementedError(f"Unsupported operation: {circuit.operations[0].name}.")

            # --- 3b. Measurement & Robust Array Handling ---
            # "Unboxing" the state: We convert internal state objects to standard 
            # NumPy arrays. This is a critical stability fix that ensures 
            # compatibility with The Walrus backend, regardless of PennyLane's 
            # internal interface (Autograd/NumPy).
            mu_unboxed = np.array(self._state['mu'])
            cov_unboxed = np.array(self._state['cov'])

            measurement = circuit.measurements[0]

            if isinstance(measurement, SampleMP):
                # Execute dual-mode sampling helper
                n_samples = self.shots.total_shots
                samples = self.sample_gbs(cov_unboxed, mu_unboxed, n_samples)
                results.append(samples)

            elif isinstance(measurement, ProbabilityMP):
                # Generate full joint probability distribution in the Fock basis
                probs = quantum.probabilities(
                    mu_unboxed, cov_unboxed, cutoff=self.cutoff, hbar=self.hbar
                )
                
                # --- Probability Marginalization ---
                # To support measuring a subset of wires, we marginalize the joint 
                # distribution by summing over the axes of non-measured modes.
                all_wires = self.wires
                wires_to_keep = measurement.wires
                axes_to_sum_over = tuple(
                    all_wires.index(w) for w in all_wires if w not in wires_to_keep
                )

                if axes_to_sum_over:
                    marginal_probs = np.sum(probs, axis=axes_to_sum_over)
                    results.append(marginal_probs)
                else:
                    results.append(probs)
                
            else:
                raise NotImplementedError(f"Measurement {measurement.__class__.__name__} not supported.")

        return tuple(results)
            
    # --- 4. The Switch: Hafnian vs. Torontonian ---
    def sample_gbs(self, cov, mu, n_samples):
        """
        Generates samples based on the configured hardware model.
        """
        if self.detector_type == "pnr":
            # Perfect PNR Detectors (Hafnian Engine)
            # Returns integer photon counts: [0, 1, 2, ...]
            return hafnian_sample_state(
                cov=cov,
                samples=n_samples,
                mean=mu,
                hbar=self.hbar,
                cutoff=self.cutoff
            )
        
        # Realistic Threshold Detectors (Torontonian Engine)
        # Returns binary click patterns: [0, 1]
        return torontonian_sample_state(
            cov=cov,
            samples=n_samples,
            mu=mu,
            hbar=self.hbar
        )