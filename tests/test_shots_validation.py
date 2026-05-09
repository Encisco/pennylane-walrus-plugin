# File: tests/test_shots_validation.py
#
# This test validates the "Contract Enforcement" between the user's QNode 
# and the device's shot configuration.
#
# In PennyLane, a device can be initialized in "Analytic Mode" (shots=None).
# However, certain measurements—specifically qml.sample()—mathematically 
# require a finite number of shots to be meaningful. This test ensures 
# that the Walrus plugin correctly identifies this conflict and raises 
# a QuantumFunctionError with a clear, actionable message.

import pytest
import pennylane as qml
from pennylane_walrus.walrus_device_v1 import WalrusDeviceV1

def test_error_on_sampling_with_no_shots():
    """
    Confirms that requesting samples from an analytic device (shots=None) 
    properly triggers a framework-level error.
    """
    print("\n--- Testing Logic Guardrail: Sampling vs. Analytic Mode ---")
    
    # 1. Device Initialization
    # By default, many devices initialize with shots=None for exact 
    # expectation value calculations.
    dev = qml.device("walrus.simulator.v1", wires=1, shots=None)
    
    @qml.qnode(dev)
    def circuit():
        qml.Squeezing(0.5, 0.0, wires=0)
        return qml.sample()

    # 2. Error Assertion
    # We use pytest.raises to ensure that the PennyLane framework 
    # catches the invalid measurement request before execution.
    error_match = "Shots must be specified for sampling"
    
    print(f"   Attempting to sample from {dev.short_name} with shots={dev.shots}...")
    
    with pytest.raises(qml.QuantumFunctionError, match=error_match):
        circuit()
    
    print(" Success: QuantumFunctionError raised as expected for invalid sampling request.")

if __name__ == '__main__':
    # Direct execution for manual verification of the error-handling flow
    try:
        test_error_on_sampling_with_no_shots()
    except Exception as e:
        print(f" Test encountered an unexpected failure: {e}")