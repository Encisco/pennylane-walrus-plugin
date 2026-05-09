# File: tests/test_device_setup.py
#
# This is a fundamental "Smoke Test" for the PennyLane-Walrus plugin.
#
# Before testing physics or gradients, we must ensure that the plugin 
# is correctly registered within the PennyLane environment. This test 
# validates that PennyLane can discover the 'walrus.simulator.v1' 
# short-name and map it to the correct class instance.

import pennylane as qml
from pennylane_walrus.walrus_device_v1 import WalrusDeviceV1
import pytest

def test_device_discovery_and_creation():
    """
    Validates the plugin registration and class instantiation.
    """
    print("\n--- Testing Device Discovery and Instantiation ---")
    
    # 1. Plugin Discovery
    # This call relies on the 'entry_points' defined in setup.py.
    # If the plugin isn't installed correctly, this will raise a DeviceError.
    dev = qml.device("walrus.simulator.v1", wires=2)

    # 2. Type Integrity
    # Ensures the factory method returned the specific Phase 1 class.
    assert isinstance(dev, WalrusDeviceV1)
    
    # 3. Metadata and Configuration Verification
    # Verifies that the internal PennyLane 'short_name' is consistent 
    # and that default hyperparameters (like cutoff) are initialized.
    assert dev.short_name == "walrus.simulator.v1"
    assert dev.cutoff == 10 

    print("Success: Plugin registered and WalrusDeviceV1 instantiated correctly.")


if __name__ == '__main__':
    # Allowing for direct execution for quick manual verification
    test_device_discovery_and_creation()