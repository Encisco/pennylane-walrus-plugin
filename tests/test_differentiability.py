# File: tests/test_differentiability.py
#
# This test suite validates the integration of the 'walrus.differentiable' 
# device into PennyLane's Automatic Differentiation (AD) pipeline.
#
# It specifically tests the calculation of the mean photon number <n>
# for a squeezed vacuum state and its derivative with respect to 
# the squeezing magnitude r.
#
# Mathematical Ground Truth:
# 1. Forward Pass: <n> = sinh(r)**2
# 2. Backward Pass (Gradient): d(<n>)/dr = sinh(2r)

import pennylane as qml
import pytest
from pennylane import numpy as np

def test_device_loading():
    """
    Verifies that the PennyLane device manager correctly discovers and 
    loads both the Phase 1 (Numerical) and Phase 2 (Differentiable) devices.
    """
    print("\n--- Testing Device Discovery and Loading ---")

    # Verify discovery of the Sampling device
    dev1 = qml.device('walrus.simulator.v1', wires=1)
    assert dev1.short_name == 'walrus.simulator.v1'

    # Verify discovery of the Differentiable device
    dev2 = qml.device('walrus.differentiable', wires=1)
    assert dev2.short_name == 'walrus.differentiable'

    print("✅ Success: Both plugin devices registered and loaded correctly!")


def test_number_operator_expval():
    """
    Validates the analytical expectation value calculation (Forward Pass).
    We test the mean photon number of a squeezed state: $\langle \hat{n} \rangle = \sinh^2(r)$.
    """
    print("\n--- Testing Analytical Expectation Values (Forward Pass) ---")
    
    dev = qml.device("walrus.differentiable", wires=1)
    r = 0.543 # Test parameter
    
    @qml.qnode(dev)
    def circuit(x):
        qml.Squeezing(x, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))

    # Analytical result for squeezed vacuum
    expected = np.sinh(r) ** 2
    result = circuit(r)
    
    print(f"   Calculated value: {result:.8f}")
    print(f"   Expected value:   {expected:.8f}")

    assert np.allclose(result, expected)
    print("✅ Success: Forward pass expectation value is physically correct.")


def test_squeezing_gradient():
    """
    Validates the gradient calculation (Backward Pass).
    We verify the derivative of the mean photon number: $d\langle n \rangle / dr = \sinh(2r)$.
    """
    print("\n--- Testing Analytical Gradients (Backward Pass) ---")

    dev = qml.device("walrus.differentiable", wires=1)
    
    # Mark 'r' as a trainable parameter for PennyLane's Autograd
    r = np.array(0.543, requires_grad=True)

    @qml.qnode(dev)
    def circuit(x):
        qml.Squeezing(x, 0.0, wires=0)
        return qml.expval(qml.NumberOperator(0))

    # Analytical gradient for mean photon number w.r.t squeezing magnitude
    # d/dr [sinh^2(r)] = 2 * sinh(r) * cosh(r) = sinh(2r)
    expected_grad = np.sinh(2 * r)
    
    # Compute the numerical gradient through the QNode
    grad_fn = qml.grad(circuit)
    grad = grad_fn(r)

    print(f"   Calculated gradient: {grad:.8f}")
    print(f"   Expected gradient:   {expected_grad:.8f}")

    assert np.allclose(grad, expected_grad)
    print("✅ Success: Gradient calculation matches analytical derivative.")


if __name__ == '__main__':
    # Execution block for manual verification
    test_device_loading()
    test_number_operator_expval()
    test_squeezing_gradient()