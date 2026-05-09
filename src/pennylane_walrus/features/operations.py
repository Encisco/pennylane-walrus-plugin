# File: pennylane_walrus/features/operations.py
# This module defines custom PennyLane operations that extend the 
# standard gate set. These operations serve as "containers" for 
# passing complex state information (like covariance matrices) 
# into the PennyLane execution pipeline.

import pennylane as qml
from pennylane.operation import Operation

class PrepareGaussianState(Operation):
    """
    An extension operation that prepares a Gaussian state by directly 
    injecting its covariance matrix and mean vector.
    
    This operation is non-decomposable and is designed to be caught and 
    handled directly by specialized devices (e.g., WalrusDeviceV4/V5).
    """
    
    # Allows the operation to act on any number of modes (wires)
    num_wires = qml.operation.AnyWires

    def __init__(self, cov, mu, wires):
        """
        Initializes the state-injection operation.

        Args:
            cov (array): The 2N x 2N covariance matrix. Must follow the 
                "block ordering" convention (x1, x2, ..., p1, p2, ...).
            mu (array): The 2N mean vector in block ordering.
            wires (Sequence[int]): The wires (modes) that the state defines.
        """
        # Store state data as hyperparameters. Hyperparameters are ideal for 
        # large, non-trainable structural data that the device needs to 
        # access during the 'execute' phase.
        self._hyperparameters = {
            "cov": cov,
            "mu": mu
        }
        
        # We pass a placeholder or empty list for parameters because the 
        # state information is handled as metadata (hyperparameters) rather 
        # than trainable gate parameters.
        super().__init__(wires=wires)

    @staticmethod
    def compute_decomposition(*args, **kwargs):
        """
        Since this is a device-native 'atomic' operation for state injection, 
        it does not have a decomposition into standard gates.
        """
        raise NotImplementedError(
            "PrepareGaussianState is a device-native operation and cannot be "
            "decomposed into standard PennyLane gates."
        )

    def label(self, decimals=None, base_label=None, cache=None):
        """Defines the label used in circuit visualizations (e.g., qml.draw)."""
        return "PrepareGaussian"