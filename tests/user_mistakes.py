# File: tests/user_mistakes.py
#
# This "Chaos Test" suite validates the robustness of the plugin when 
# faced with common user errors. 
#
# A high-quality plugin should not only work correctly on the 'happy path' 
# but also provide clear, actionable error messages when a user:
# 1. Attempts to use hardware-incompatible gates (e.g., Qubit gates).
# 2. Requests more wires than the device has initialized.
#
# These tests ensure that the Walrus plugin integrates seamlessly with 
# PennyLane's internal validation systems.

import pennylane as qml
import numpy as np

# We focus on the Phase 1 simulator, but these guardrails apply to all versions.
device_name = "walrus.simulator.v1"

print(f"--- Defensive Testing: Error Handling for '{device_name}' ---")


# --- Scenario 1: Unsupported Operations (Qubit vs. CV) ---
# PennyLane-Walrus is a Continuous-Variable (CV) simulator. Using a 
# Qubit gate like 'Hadamard' should be blocked immediately.
print("\n1. Testing unsupported Qubit operation (qml.Hadamard)...")
try:
    dev1 = qml.device(device_name, wires=1)
    
    @qml.qnode(dev1)
    def circuit_bad_gate():
        qml.Hadamard(wires=0) 
        return qml.state()
    
    circuit_bad_gate()

except qml.DeviceError as e:
    # This error is raised because 'Hadamard' is not in our 
    # 'WalrusDeviceV1.operations' set.
    print(f"  > ✅ SUCCESS: Correctly raised a DeviceError.")
    print(f"  > Error message: '{e}'")
except Exception as e:
    print(f"  > ❌ FAILED: Caught unexpected error: {type(e).__name__}: {e}")


# --- Scenario 2: Wire Mismatch (Geometry Errors) ---
# If a device is initialized with 1 wire, attempting to apply a 
# 2-mode gate (like a Beamsplitter) should trigger a framework error.
print("\n2. Testing 2-mode gate on a 1-wire device...")
try:
    dev2 = qml.device(device_name, wires=1)
    
    @qml.qnode(dev2)
    def circuit_wrong_wires():
        # Beamsplitter requires wires=[0, 1], but dev2 only knows about wire 0.
        qml.Beamsplitter(0.5, 0.1, wires=[0, 1]) 
        return qml.state()

    circuit_wrong_wires()

except qml.QuantumFunctionError as e: 
    # This is caught by PennyLane's QNode validation before the device 
    # even attempts to execute the circuit.
    print(f"  > ✅ SUCCESS: Correctly raised a QuantumFunctionError.")
    print(f"  > Error message: '{e}'")
except Exception as e:
    print(f"  > ❌ FAILED: Caught unexpected error: {type(e).__name__}: {e}")

print("\n--- Defensive Testing Complete ---")