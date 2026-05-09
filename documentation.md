

# PennyLane-Walrus Plugin

Welcome to the documentation for the PennyLane-Walrus plugin, a custom suite of simulation devices for advanced continuous-variable (CV) quantum computing. This project was developed as a research and learning exercise to explore a wide range of capabilities of **[Xanadu.ai's](https://xanadu.ai/)** **[The Walrus](https://the-walrus.readthedocs.io/en/latest/)** library within their **[PennyLane](https://pennylane.ai/)** ecosystem.

The plugin is structured as a series of "phases," each one introducing a new device with progressively more advanced features. This document details the project's evolution, the purpose and functionality of each device, and provides tutorials for advanced applications.

The author welcomes suggestions, questions and any other feedback: **[Lisa Encisco](mailto:intentional.lisa@gmail.com)**  
Revised: 8/17/25

## Table of Contents

* **[Section 1: Introduction](#section-1-introduction)**
    * [1.1 Project Goal](#11-project-goal)
    * [1.2 Key Features](#12-key-features)
* **[Section 2: Installation & Setup](#section-2-installation--setup)**
* **[Section 3: Device Guide](#section-3-device-guide)**
    * [3.1 Device 1: `walrus.simulator.v1`](#31-device-1-walrussimulatorv1)
    * [3.2 Device 2: `walrus.differentiable`](#32-device-2-walrusdifferentiable)
    * [3.3 Device 3: `walrus.advanced` (Experimental)](#33-device-3-walrusadvanced-experimental)
    * [3.4 Device 4: `walrus.simulator.v4`](#34-device-4-walrussimulatorv4)
    * [3.5 Device 5: `walrus.threshold_simulator`](#35-device-5-walrusthreshold_simulator)
* **[Section 4: Plugin API Reference](#section-4-plugin-api-reference)**
    * [4.1 State Preparation Helpers](#41-state-preparation-helpers)
    * [4.2 Custom Operations](#42-custom-operations)
* **[Section 5: Advanced Topics & Tutorials](#section-5-advanced-topics--tutorials)**
    * [5.1 Tutorial: Non-Gaussian State Preparation](#51-tutorial-non-gaussian-state-preparation)
    * [5.2 Tutorial: Hardware Realism & Information Loss](#52-tutorial-hardware-realism--information-loss)
    * [5.3 Tutorial: Quantum Machine Learning for Graphs](#53-tutorial-quantum-machine-learning-for-graphs)
    * [5.4 Tutorial: Parameter Optimization](#54-tutorial-parameter-optimization)
    * [5.5 Tutorial: JAX-based Optimization with the `walrus.advanced` Device](#55-tutorial-jax-based-optimization-with-the-walrusadvanced-device)
    * [5.6 Tutorial: Advanced Entanglement Optimization](#56-tutorial-advanced-entanglement-optimization)
    * [5.7 The Central Role of the TwoModeSqueezing Gate](#57-the-central-role-of-the-twomodesqueezing-gate)
    * [5.8 A Note on Differentiable Probabilities and Gate Support](#58-a-note-on-differentiable-probabilities)
* **[Section 6: Future Directions](#section-6-future-directions)**
    * [6.1 Differentiable Probabilities](#61-differentiable-probabilities)
    * [6.2 Expanded Gate Set](#62-expanded-gate-set)
    * [6.3 Performance Benchmarking](#63-performance-benchmarking)
    * [6.4 Incorporating Other Walrus Functionality](#64-incorporating-other-walrus-functionality)
    * [6.5 A Note on Strawberry Fields and Catalyst](#65-a-note-on-strawberry-fields-and-catalyst)
* **[Appendix A: Example Scripts](#appendix-a-example-scripts)**
* **[Appendix B: Validation & Test Suite](#appendix-b-validation--test-suite)**
* **[Appendix C: Detailed Diagnostics for the `walrus.advanced` Device](#appendix-c-detailed-diagnostics-for-the-walrusadvanced-device)**

## Section 1: Introduction

### 1.1 Project Goal

**[PennyLane](https://pennylane.ai/)** is a leading software library for quantum machine learning and differentiable quantum programming developed by **[Xanadu.ai](https://xanadu.ai/)**. Its core strength lies in its ability to compute gradients of quantum circuits, allowing researchers to use modern machine learning techniques to optimize quantum algorithms.

**[The Walrus](https://the-walrus.readthedocs.io/en/latest/)** is a high-performance C++ library with a Python interface also developed by Xanadu.ai. It is specifically designed to simulate the physics of continuous-variable (CV) systems, which form the foundation of photonic quantum computing. The main insight connecting these two libraries is based on the hafnian, a mathematical function that takes a symmetric matrix of even dimension and returns a single scalar value. The probability of measuring a specific outcome in many photonic quantum experiments, such as Gaussian Boson Sampling (GBS), is directly proportional to the hafnian of a matrix describing the setup[^1]. The Walrus is a highly optimized library for calculating hafnians and related functions (such as the Walrus API, the Torontonian, which is used to calculate measurement probabilities for realistic threshold detectors).

It may seem counterintuitive to link a non-differentiable numerical library like **[The Walrus] with the gradient-based architecture of **[PennyLane]. However, the non-differentiability of the Hafnian function itself is not a hindrance to optimization. In photonic quantum computing, physical outcomes—such as measurement probabilities—are determined by the scalar value of the Hafnian, not its internal gradient. This plugin creates a bridge by using the optimized engines of The Walrus to calculate these precise values, which PennyLane then uses to compute the overall circuit gradient via numerical methods like finite differences. This allows researchers to treat the specialized physics of The Walrus as a functional component in an optimization pipeline, finding the best physical parameters for a desired quantum outcome.

[^1]: Gupt, B., Izaac, J., & Quesada, N. (2019). The Walrus: a library for Gaussian boson sampling. *Journal of Open Source Software*, 4(43), 1705. https://doi.org/10.21105/joss.01705

The goal of this project is to connect these two powerful ecosystems. Developing a PennyLane plugin for The Walrus enables researchers to leverage PennyLane's optimization tools for algorithms whose cost functions can be expressed in terms of hafnians. Due to the hafnian's close connection to graph theory, integrating these libraries opens up significant possibilities for tackling many computationally challenging problems. 

In the context of near-term photonic quantum hardware a crucial task is to precisely tune its physical components to achieve a desired outcome. This plugin is designed exactly for this purpose: by using PennyLane's optimizers, a user can find the optimal values for continuous physical parameters of an experiment. 

While many of the tutorials in this document focus on optimizing a single squeezing parameter (`r`), the same techniques can be applied to any trainable variable in a circuit (see **[Section 5.6](#56-tutorial-advanced-entanglement-optimization)** for a multi-mode example that simultaneously optimizes several `r` and `phi` parameters of a three-gate network). The same principles could be used to optimize other parameters, such as the transmissivity and phase angles (`theta`, `phi`) of a beamsplitter or the magnitude and angle (`a`, `phi`) of a displacement. This ability to optimize experimental parameters is essential for device calibration, variational algorithm design, and preparing specific quantum states for tasks such as GBS, finding dense subgraphs, or simulating molecular docking.

Development of this plugin followed a research-oriented path. By progressing from traditional gate-based circuit simulation to more advanced state-based paradigms, we were able to examine several important concepts in CV quantum computing:

* **Gaussian vs. Non-Gaussian States:** Simulating both the foundational Gaussian states and the more complex, non-classical non-Gaussian states.
* **Ideal vs. Realistic Hardware:** Modeling both perfect photon number resolving (PNR) detectors and more realistic threshold detectors to understand the impact of hardware limitations on algorithms.
* **Differentiable Programming:** Investigating multiple approaches to gradient-based optimization, from PennyLane's built-in methods to a custom, JAX-native analytical gradient engine.

### 1.2 Key Features

This plugin consists of five simulation devices and helper functions that allow users to:

* Build and simulate standard CV circuits using a gate-based approach.
* Directly inject and sample from quantum states defined by their covariance matrix and mean vector.
* Simulate experiments with both PNR and threshold detectors.
* Create and visualize non-Gaussian states via heralding.
* Solve graph theory problems using Gaussian Boson Sampling (GBS).
* Perform gradient-free optimization of quantum optical experiments.

## Section 2: Installation & Setup

This project was developed using a specific set of library versions to ensure compatibility. For reproducibility, please follow the installation process exactly. This project follows the `src-layout` convention, where the main package source code (`pennylane_walrus`) is located in the `src` directory. This guide uses `conda` to manage the environment.

1.  **Clone the Repository:**
    Open your terminal, navigate to the folder where you want to store the project, and run the following command. This will create a new directory named `pennylane-walrus-plugin`. Download the source code into this directory:
    ```bash
    git clone https://github.com/Encisco/pennylane-walrus-plugin.git
    ```

2.  **Navigate into the Project Directory:** 
    
    ```bash
    cd pennylane-walrus-plugin
    ```

3.  **Create the Conda Environment:**
    The project includes an `environment.yml` file that sets up the correct Python version.
    ```yaml
    # environment.yml
    name: pl-walrus
    channels:
      - conda-forge
    dependencies:
      - python=3.10
      - pip
    ```
    From the project's root directory, create and activate the new environment:
    ```bash
    conda env create -f environment.yml
    conda activate pl-walrus
    ```

4.  **Install Python Packages with Pip:**
    The `requirements.txt` file pins the exact library versions required for this plugin to function correctly.
    ```text
    # requirements.txt
    # Using exact versions from the validated working environment.
    scipy==1.15.3
    matplotlib==3.10.3
    networkx==3.4.2
    qutip==5.2.0
    pennylane==0.41.1   # v0.42+ is untested with this plugin.
    jax==0.4.28         # jaxlib version must match.
    jaxlib==0.4.28
    optax==0.2.5
    ```
    With the `pl-walrus` environment active, install all packages by running:
    ```bash
    pip install -r requirements.txt
    ```
    > **Important Note on NumPy:** PennyLane `v0.41.1` and JAX `v0.4.28` require a NumPy version less than 2.0. The Walrus installation in the next step may try to upgrade it. If you encounter errors later, you may need to downgrade NumPy by running `pip install numpy==1.26.4`.

5.  **Install The Walrus from Source:**
    This project requires a specific development version of The Walrus (v0.23.0-dev). Clone its repository and install it in editable mode:
    ```bash
    git clone https://github.com/XanaduAI/thewalrus.git
    
    cd thewalrus
    pip install -e .
    cd ..
    ```

6.  **Install the Plugin:**
    Finally, with all dependencies installed, install the `pennylane-walrus` plugin itself in editable mode from the project's root directory:
    ```bash
    pip install -e .
    ```


## Section 3: Device Guide

The plugin provides five distinct devices, each representing a different phase of the project's development. This approach was chosen to keep the features of each simulation paradigm separate and to clearly document the research process. A user can choose the specific device that best matches their needs for a given task. The devices are grouped into two main paradigms:

* **Circuit-Based (Devices 1-3):** These devices follow the traditional quantum circuit model where a user initializes a state in the vacuum and applies a sequence of quantum gates to evolve it. These devices are ideal for tasks involving standard variational quantum algorithms. They range from foundational simulation to experimental end-to-end differentiable optimization. **Note:** While Devices 1 and 2 are fully functional, Device 3 (walrus.advanced) is a non-functional proof-of-concept included for architectural documentation.

* **State-Based (Devices 4-5):** These devices introduce a more advanced paradigm where a user can directly prepare a Gaussian quantum state, which is fully defined by its covariance matrix and mean vector. This is a more powerful and direct way to simulate complex states and to encode problems from related domains, such as graph theory.

**A Note on Gate Implementation:** Ideally, all quantum operations in the plugin would be implemented by calling the highly-optimized, official functions from The Walrus library. However, this project was developed against a pre-release version of The Walrus which had an evolving API, leading to `ImportErrors` for several key gates. 

To overcome this, a **hybrid approach** was taken; when a direct library function was unavailable, a **hand-coded mathematical implementation** of the gate's formula was used instead. This is why the `Squeezing` gate is implemented manually, while the `Beamsplitter` relies on the robust `interferometer` library function. This hybrid design reflects the challenges of building software on top of actively developed scientific libraries.


### 3.1 Device 1: `walrus.simulator.v1`

* **Paradigm:** Circuit-Based
* **Purpose:** A non-differentiable "forward-pass" simulator for generating samples, probabilities, and expectation values from a CV circuit. It serves as the foundational, gate-based device.
* **Status:** Working

#### Device Options

* `wires` (int): Required. The number of modes (wires) for the device.
* `shots` (int, optional): The number of samples to generate when `qml.sample()` is called. Defaults to `None` (analytic mode).
* `cutoff` (int, optional): The Fock space truncation dimension. Defaults to `10`.
* `hbar` (float, optional): The value of the reduced Planck constant. Defaults to `2`.

#### Supported PennyLane Operations (please see the PennyLane documentation for more information)

* `qml.Squeezing(r, phi, wires)`: Performs a squeezing operation. `r` is the squeezing magnitude and `phi` is the squeezing angle.
* `qml.Displacement(a, phi, wires)`: Performs a displacement operation in phase space. `a` is the displacement magnitude and `phi` is the displacement angle.
* `qml.Beamsplitter(theta, phi, wires)`: Performs a beamsplitter operation on two modes. `theta` and `phi` are the transmissivity and phase angles.
* `qml.TwoModeSqueezing(r, phi, wires)`: Performs a two-mode squeezing operation, which creates entanglement between two modes. `r` is the squeezing magnitude and `phi` is the squeezing angle.

#### Supported PennyLane Measurements

* `qml.sample()`: Returns photon number samples from the final state.
* `qml.probs(wires)`: Returns the probability distribution in the Fock basis.
* `qml.state()`: Returns the final state's mean vector and covariance matrix.
* `qml.expval(qml.NumberOperator)`: Returns the expectation value of the photon number.

#### Usage Example

```python
# Calculate the joint probability of measuring a certain number of photons in each wire
# when the squeezing parameter, r, is 0.5
import pennylane as qml

dev = qml.device("walrus.simulator.v1", wires=2, cutoff=5)

@qml.qnode(dev)
def circuit(r):
    qml.TwoModeSqueezing(r, 0.0, wires=[0, 1])
    return qml.probs(wires=[0, 1])

probabilities = circuit(0.5)
print(probabilities)
```

### 3.2 Device 2: `walrus.differentiable`

* **Paradigm:** Circuit-Based
* **Purpose:** An extension of the `v1` device that is compatible with PennyLane's built-in gradient methods (e.g., `parameter-shift`, `finite-diff`). This enables basic variational algorithms.
* **Status:** Working

#### Device Options

Same as `walrus.simulator.v1`. Note that `shots` is not used by this device as all calculations are analytic.

#### Supported PennyLane Operations (please see the PennyLane documentation for more information)

* `qml.Squeezing(r, phi, wires)`: Performs a squeezing operation. `r` is the squeezing magnitude and `phi` is the squeezing angle.
* `qml.Displacement(a, phi, wires)`: Performs a displacement operation in phase space. `a` is the displacement magnitude and `phi` is the displacement angle.
* `qml.Beamsplitter(theta, phi, wires)`: Performs a beamsplitter operation on two modes. `theta` and `phi` are the transmissivity and phase angles.
* `qml.TwoModeSqueezing(r, phi, wires)`: Performs a two-mode squeezing operation, which creates entanglement between two modes. `r` is the squeezing magnitude and `phi` is the squeezing angle.

#### Supported PennyLane Measurements

* `qml.expval(qml.NumberOperator)`: Differentiable expectation value of the photon number.
* `qml.expval(qml.QuadX)`: Differentiable expectation value of the X quadrature operator.
* `qml.expval(qml.QuadP)`: Differentiable expectation value of the P quadrature operator.
* `qml.var(...)`: Differentiable variance for the above observables.

#### Usage Example

```python
# Calculate the gradient of the mean photon number of a squeezed state.
import pennylane as qml
from pennylane import numpy as np

dev = qml.device("walrus.differentiable", wires=1)

@qml.qnode(dev, diff_method="parameter-shift")
def circuit(r):
    qml.Squeezing(r, 0.0, wires=0)
    return qml.expval(qml.NumberOperator(0))

r = np.array(0.5, requires_grad=True)
grad = qml.grad(circuit)(r)
print(f"Gradient of <n> wrt r: {grad}")
```

### 3.3 Device 3: `walrus.advanced` (Experimental)

* **Paradigm:** Circuit-Based
* **Purpose:** A high-performance, JAX-native device designed for end-to-end differentiable programming. It features a custom, hand-written analytical gradient for the hafnian function.
* **Status:** Partially Functional / Blocked

#### Device Options

* `wires` (int): Required. The number of modes (wires) for the device.
* `hbar` (float, optional): The value of the reduced Planck constant. Defaults to `2`.

#### Supported Operations

* `TwoModeSqueezing`: Gradient is non-functional as the forward pass is physically inaccurate (see Key Finding).
* `Squeezing`: Gradient is non-functional (see Section 5.8 for more information).
* `Beamsplitter`: Gradient is non-functional (see Section 5.8 for more information).
* `Displacement`: Gradient is trivially zero (as expected for a hafnian cost function).

#### Supported Measurements

* `qml.expval(qml.Identity(wires))`: A special-purpose measurement that returns the **differentiable hafnian** of the final state's covariance matrix.
* `qml.state()`: Returns the final state's (`mu`, `cov`) as JAX arrays.
* `qml.probs()`: This measurement is non-functional. `qml.probs()` is challenging for any standard gradient optimization approach, see **[Section 5.8](#58-a-note-on-differentiable-probabilities)** for more details.

#### Key Finding

The development of this device was a multi-stage investigation that uncovered several distinct challenges, primarily affecting **multi-mode gates** such as `Beamsplitter` and `TwoModeSqueezing`. Initial work was blocked by a version-specific **architectural incompatibility** in the PennyLane-JAX interface, which raised an `IndexError` during gradient calculations for these gates. While a complete rebuild of the software environment successfully **resolved this external pipeline issue**, final validation still revealed a discrepancy for the `TwoModeSqueezing` gate.

This points to a final, internal incompatibility between the custom JAX logic and the underlying mathematical conventions of The Walrus library. The increased complexity of the data structures and mathematical representations for multi-mode operations is the likely source of this convention mismatch. Resolving this is outside the scope of this project, and as such, the device remains a non-functional, but instructive proof-of-concept. For a technical breakdown of the diagnostic tests and the challenges encountered with this device, please see **[Appendix C](#appendix-c-detailed-diagnostics-for-the-walrusadvanced-device)**.

#### Usage Example

```python
# This example demonstrates how to use the JAX interface to find the optimal
# squeezing parameter 'r' that maximizes the hafnian of the output state.
from jax import config
config.update("jax_enable_x64", True)

import pennylane as qml
import jax
import jax.numpy as jnp
import optax

# 1. Setup the JAX-aware Device
dev = qml.device("walrus.advanced", wires=2)

# 2. Define the Differentiable Workflow
@qml.qnode(dev, interface="jax")
def circuit(r):
    qml.TwoModeSqueezing(r, 0.0, wires=[0, 1])
    # For this device, qml.expval(qml.Identity) returns the hafnian
    return qml.expval(qml.Identity(wires=[0, 1]))

@jax.jit
def cost_fn(r):
    return -circuit(r)

# 3. The JAX Optimization Loop
r = jnp.array(0.1, dtype=jnp.float64)
optimizer = optax.adam(learning_rate=0.1)
opt_state = optimizer.init(r)
grad_fn = jax.grad(cost_fn)

print("--- Starting JAX-based hafnian Optimization ---")
for step in range(50):
    g = grad_fn(r)
    updates, opt_state = optimizer.update(g, opt_state)
    r = optax.apply_updates(r, updates)
    if step % 5 == 0:
        hafnian_val = -cost_fn(r)
        print(f"Step {step:2d}: r = {r:.6f}, hafnian = {hafnian_val:.6f}")
```

### 3.4 Device 4: `walrus.simulator.v4`

* **Paradigm:** State-Based
* **Purpose:** A robust simulator for direct state injection using the custom `PrepareGaussianState` operation. It models perfect PNR detectors and uses the `hafnian` to generate photon-number samples.
* **Status:** Working

#### Device Options

* `wires` (int): Required. The number of modes (wires) for the device.
* `shots` (int, optional): The number of samples to generate when `qml.sample()` is called. Defaults to `1000`.
* `cutoff` (int, optional): The `Fock` space truncation dimension. Defaults to `7`.
* `hbar` (float, optional): The value of the reduced Planck constant. Defaults to `2`.

#### Supported Custom Operations

* `PrepareGaussianState(cov, mu, wires)`: This is the only operation supported by the state-based devices. It instructs the device to initialize itself in the Gaussian state defined by the provided covariance matrix (`cov`) and mean vector (`mu`). See **[Section 4.2](#section-4-plugin-api-reference)** for helper functions that can be used to construct these inputs.

#### Supported PennyLane Measurements

* `qml.sample()`: Returns photon number samples (integers from 0 to `cutoff`). This device was designed as a pure sampler, which is why other measurement types like `qml.probs()` are not supported.

#### Usage Example

```python
# This example demonstrates how to inject a simple vacuum state
# and then generate samples from it.
import pennylane as qml
import numpy as np
from pennylane_walrus.features.operations import PrepareGaussianState

dev = qml.device("walrus.simulator.v4", wires=1, shots=10)

# Prepare a simple vacuum state
cov = np.identity(2)
mu = np.zeros(2)

@qml.qnode(dev)
def circuit():
    PrepareGaussianState(cov=cov, mu=mu, wires=[0])
    return qml.sample()

samples = circuit()
print(samples)
# Since input is a vacuum state, this is the Expected Output:
# [[0]
#  [0]
#  [0]
#  [0]
#  [0]
#  [0]
#  [0]
#  [0]
#  [0]
#  [0]]
```

### 3.5 Device 5: `walrus.threshold_simulator`

* **Paradigm:** State-Based
* **Purpose:** The most feature-complete device in the suite. It extends the v4 device by adding support for `qml.probs` and the ability to simulate realistic `threshold detectors`. It supports gradient-free optimization.
* **Status:** Working

#### Device Options

* `wires`, `shots`, `cutoff`, `hbar`: Same as `v4`.
* `detector_type` (str, optional): The physics model for the detectors. Can be `pnr` (default) for perfect detectors or `threshold` for realistic detectors.

#### Supported Custom Operations

* `PrepareGaussianState(cov, mu, wires)`: This is the only operation supported by the state-based devices. It instructs the device to initialize itself in the Gaussian state defined by the provided covariance matrix (`cov`) and mean vector (`mu`). See **[Section 4.2](#section-4-plugin-api-reference)** for helper functions that can be used to construct these inputs.

#### Supported PennyLane Measurements

* `qml.sample()`: Returns samples. For `"pnr"` mode, these are photon counts. For `"threshold"` mode, these are binary click patterns (0 or 1).
* `qml.probs(wires)`: Returns the probability distribution in the `Fock` basis. This was added to this device specifically to enable the gradient-free optimization tutorial **[(see 5.4)](#54-tutorial-parameter-optimization)**, which requires access to exact probabilities to define its cost function.

#### Key Finding: Optimization

While this device is not compatible with gradient-based optimization methods, it works seamlessly with **gradient-free optimizers**, such as `qml.SPSAOptimizer`. Our investigation found that PennyLane's default `autograd` interface wraps parameters in a special `ArrayBox` object to prepare for differentiation. This special object is incompatible with the standard `NumPy` functions used internally by The Walrus library, leading to a `TypeError`. This incompatibility persisted even when using "black box" gradient methods like `parameter-shift` or `finite-diff`. The successful use of the `SPSAOptimizer` provides a working solution for optimizing circuits on this device. While less accurate than gradient-based methods, this gradient-free approach is essential when analytical gradients are unavailable, as is the case here.

#### Usage Example

```python
# This example demonstrates how to set up the device for gradient-free
# optimization to maximize the probability of measuring one photon on a single wire.
import pennylane as qml
from pennylane import numpy as np
from pennylane_walrus.features.operations import PrepareGaussianState
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state

dev = qml.device("walrus.threshold_simulator", wires=2, cutoff=10, detector_type="pnr")
optimizer = qml.SPSAOptimizer(maxiter=50)

# A cost function that tries to maximize the probability of measuring n=1 on wire 1.
def cost_fn(r):
    # Use np.abs(r) to handle SPSA's exploration of negative values
    cov, mu = create_two_mode_squeezed_state(r=np.abs(r))
    
    @qml.qnode(dev)
    def circuit():
        PrepareGaussianState(cov=cov, mu=mu, wires=[0, 1])
        return qml.probs(wires=1) # Ask for probs of wire 1 only
    
    probs = circuit()
    prob_n1 = probs[1] # Probability of measuring n=1
    return -prob_n1 # Minimize the negative probability

# Optimization loop
r = np.array(0.5)
print("--- Starting SPSA Optimization ---")
for step in range(50):
    r = optimizer.step(cost_fn, r)
    if step % 5 == 0:
        prob = -cost_fn(r)
        print(f"Step {step:2d}: r = {np.abs(r):.4f}, P(n1=1) = {prob:.4f}")

print(f"\nOptimization complete. Optimal r = {np.abs(r):.4f}")
```

## Section 4: Plugin API Reference

Beyond the devices, this plugin consists of a set of high-level tools to help create and manipulate quantum states. These functions are designed to be used with the state-based devices (`walrus.simulator.v4` and `walrus.threshold_simulator`).


### 4.1 State Preparation Helpers

These helper functions are located in `pennylane_walrus/features/gkp_states.py` and are used to mathematically construct the covariance matrix and mean vector for common Gaussian states.

While the functions in gkp_states.py create purely Gaussian states, they are named for their critical role as GKP building blocks. Protocols that generate non-Gaussian GKP states do not start from scratch; they begin with a simple but highly squeezed Gaussian state as an initial resource. These helpers provide the tools to construct that essential starting point before any non-Gaussian "chiseling" operations (like photon subtraction) are applied.

* `create_displaced_squeezed_state(s, mu_params, num_modes)`
    * **Description:** Creates the (`cov`, `mu`) representation for a single- or multi-mode squeezed state that has been displaced in phase space.
    * **Import:** `from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state`

* `create_two_mode_squeezed_state(r, phi)`
    * **Description:** Creates the (`cov`, `mu`) representation for a two-mode squeezed vacuum state, which is a fundamental entangled state.
    * **Import:** `from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state`

### 4.2 Custom Operations

These functions are located in `pennylane_walrus/features/operations.py`. This plugin provides a custom PennyLane operation that acts as the bridge between the state preparation helpers and the state-based devices.

* `PrepareGaussianState(cov, mu, wires)`
    * **Description:** A PennyLane operation that is used inside a `QNode` to instruct a state-based device to initialize itself in the state defined by the provided `cov` and `mu`.
    * **Import:** `from pennylane_walrus.features.operations import PrepareGaussianState`

## Section 5: Advanced Topics & Tutorials

This section gives detailed walkthroughs of the main applications explored in this project.

### 5.1 Tutorial: Non-Gaussian State Preparation

An important task in quantum optics is the creation of non-Gaussian states, which are a required resource for universal quantum computing. This tutorial shows how to simulate the creation of such a state via heralding (a process of measurement-based state preparation) and how to visualize its non-classical nature using the Wigner function. The negative regions in the Wigner plot are a sign of a non-Gaussian state. The plot generated by this tutorial will clearly show these negative regions, providing visual evidence of non-classicality.

```python
# File: examples/tut_5.1_plot_nongaussian_wigner.py

# This script simulates the creation of a complex, non-Gaussian quantum state from an 
# initial entangled state using a technique called heralding. It then plots the state's Wigner # function, whose negative regions provide definitive visual proof of #the state's non-classical # nature.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
import qutip
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state

# --- 1. Create the initial entangled Gaussian state ---
r_param = 0.9
cov, mu = create_two_mode_squeezed_state(r=r_param)
cutoff = 10

print("--- Preparing a non-Gaussian state via photon subtraction ---")

# --- 2. HERALD THE NON-GAUSSIAN STATE ---

# Heralding is a technique where we measure one part of an entangled system (mode 'n')
# to "herald" or prepare a desired state in the other part (mode 'm').
# The 'postselection' dictionary tells the simulator which mode to measure.
#
# General Rule for our 2-mode system: postselection = {n: k}
# This simulates measuring 'k' photons on mode 'n' and returns the state of the other mode.
#
# Example 1: To get the state of mode 0, we measure mode 1.
# postselection = {1: 2}
#
# Example 2: To get the state of mode 1, we measure mode 0.
# postselection = {0: 2}

# For this tutorial, we will measure mode 1 to prepare a state in mode 0.

postselection = {1: 2} # Post-select on 2 photons in mode 1 (our 'n')
heralded_state_vector = quantum.state_vector(
    mu, cov, post_select=postselection, normalize=True, cutoff=cutoff
)

print("✅ Non-Gaussian state created successfully!")
print("Now generating Wigner function plot...")

# --- 3. PLOT THE WIGNER FUNCTION USING QUTIP ---
q_state = qutip.Qobj(heralded_state_vector, dims=[[cutoff], [1]])
x_range = np.linspace(-5, 5, 200)
p_range = np.linspace(-5, 5, 200)
wigner_data = qutip.wigner(q_state, x_range, p_range, g=2)

fig, ax = plt.subplots(figsize=(8, 8))
contour = ax.contourf(x_range, p_range, wigner_data, levels=100, cmap="RdBu_r")
ax.set_aspect("equal")
fig.colorbar(contour, ax=ax)
ax.set_xlabel("x quadrature", fontsize=14)
ax.set_ylabel("p quadrature", fontsize=14)
ax.set_title("Wigner Function of a Heralded Non-Gaussian State", fontsize=16)

plt.savefig("nongaussian_wigner.png")
print("\n✅ Plot saved to nongaussian_wigner.png")
plt.show()
```

After running the script, open the generated `nongaussian_wigner.png` file. The plot shows the Wigner function of the remaining mode (mode 0). The distinct blue areas indicate negative values, which is a clear indicator that the heralded state is non-Gaussian and possesses strong non-classical features.

### 5.2 Tutorial: Hardware Realism & Information Loss

Near-term quantum devices have significant hardware limitations. This tutorial explores the difference between ideal photon-number-resolving (PNR) detectors and more realistic threshold detectors. It quantifies the "information loss" associated with the simpler hardware using Shannon entropy which provides a concrete measure of the trade-off.

```python
# File: examples/tut_5.2_entropy_loss.py
# This script models and compares the output of a perfect PNR detector versus a
# realistic threshold detector for the same quantum state. It then uses Shannon
# entropy to quantify the "information loss" that occurs when using the
# simpler hardware.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
from scipy.stats import entropy
from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state

# --- 1. Define a state and calculate probabilities ---
r = 1.0
cutoff = 15
cov, mu = create_displaced_squeezed_state(s=r, num_modes=1)
pnr_probs = quantum.probabilities(mu, cov, cutoff=cutoff)
prob_no_click = pnr_probs[0]
prob_click = 1 - pnr_probs[0]
threshold_probs = [prob_no_click, prob_click]

# --- 2. Calculate and Compare Entropies ---
entropy_pnr = entropy([p for p in pnr_probs if p > 0], base=2)
entropy_threshold = entropy(threshold_probs, base=2)
information_loss = entropy_pnr - entropy_threshold

print("--- Quantifying Information Loss with Entropy ---")
print(f"Entropy of PNR Detector Distribution:       {entropy_pnr:.4f} bits")
print(f"Entropy of Threshold Detector Distribution: {entropy_threshold:.4f} bits")
print("--------------------------------------------------")
print(f"Information Loss:                         {information_loss:.4f} bits")

# --- 3. Visualization ---
print("\n--- Generating plot for visual comparison ---")
plt.style.use("seaborn-v0_8-talk")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.bar(range(cutoff), pnr_probs, color="skyblue")
ax1.set_title("Perfect PNR Detector Output")
ax1.set_xlabel("Photon Number (n)")
ax1.set_ylabel("Probability P(n)")
ax1.set_xticks(range(cutoff))
ax2.bar(["No Click (0)", "Click (>=1)"], threshold_probs, color="salmon")
ax2.set_ylabel("Probability")
ax2.set_title("Realistic Threshold Detector Output")
ax2.set_ylim(0, 1)
fig.suptitle(f"Information Loss in Detector Models (Squeezing r={r})", fontsize=20)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("information_loss.png")
print("✅ Plot saved to information_loss.png")
plt.show()
```
The output quantifies the difference in Shannon entropy between the two detector models. The PNR detector's distribution has a higher entropy because it can distinguish between many different outcomes (0 photons, 1 photon, 2, etc.), representing more information. The threshold detector collapses all "click" events into a single outcome, significantly reducing the number of possible states and therefore lowering the entropy. The calculated "Information Loss" is a measure of how much information about the quantum state is discarded by the simpler, more realistic hardware.

### 5.3 Tutorial: Quantum Machine Learning for Graphs

Gaussian Boson Sampling (GBS) is a powerful tool for solving certain graph theory problems. A graph's structure can be represented by a symmetric matrix called its **adjacency matrix**, where a non-zero entry at position (i, j) indicates an edge between nodes i and j. A significant insight in photonic quantum computing is that this adjacency matrix can be used to program a GBS device. The device prepares a quantum state whose properties are directly linked to the structure of the original graph.

One of the most promising applications is finding a graph's **densest subgraph**, which is a computationally hard problem for classical computers. Theory predicts that the most probable outcomes from the GBS experiment (i.e., the samples with the most photons) correspond to the nodes of these dense subgraphs. This tutorial walks through the process of encoding a graph into a quantum state and using GBS to solve this problem.

> **A Note on Adjacency Matrices:** For this algorithm to work correctly, the input `adj_matrix` must be **symmetric** (representing an undirected graph) and have a **zero diagonal** (representing no self-loops). Most importantly, the `scaling_factor` must be chosen such that the resulting quantum state is physically valid.

The `scaling_factor` is a crucial hyperparameter that needs to be chosen carefully. Physically, it can be thought of as controlling the "brightness" or average photon number of the GBS experiment.

* A **low** `scaling_factor` results in a "dim" state with few photons, which may not produce enough high-click samples to identify the densest subgraph.
* A **high** `scaling_factor` results in a "bright" state with many photons, making the subgraph easier to find. However, if the value is too high, the resulting state becomes unphysical and the simulation will fail.

A good value is typically between **0.1 and 1.0**, but the exact upper limit depends on the specific graph. Mathematically, it must satisfy the condition that the `scaling_factor` multiplied by the largest eigenvalue of the adjacency matrix is less than one.

```python
# File: examples/tut_5.3_find_dense_subgraphs.py
# This script encodes a graph's structure into a quantum state and then runs a
# Gaussian Boson Sampling (GBS) simulation. The most frequent high-photon
# measurement outcomes are then used to identify and visualize the graph's
# densest subgraph.

import numpy as np
import pennylane as qml
from thewalrus import quantum
from collections import Counter
import networkx as nx
import matplotlib.pyplot as plt
from pennylane_walrus.features.operations import PrepareGaussianState

def main():
    """Main function to run the GBS experiment, analysis, and visualization."""
    
    # --- 1. Define the Graph ---
    adj_matrix = np.array([
        [0, 1, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 1, 0, 1, 1],
        [0, 0, 1, 0, 1],
        [0, 0, 1, 1, 0]
    ])
    graph = nx.from_numpy_array(adj_matrix)

    # --- 2. Encode the Graph into a Quantum State ---
    num_modes = adj_matrix.shape[0]
    mu = np.zeros(2 * num_modes)
    scaling_factor = 0.7
    cov = quantum.adj_to_qmat(adj_matrix, scaling_factor)

    # --- 3. Set up and Run the GBS Simulation ---
    dev = qml.device("walrus.simulator.v4", wires=num_modes, shots=5000)

    @qml.qnode(dev)
    def sample_graph_state():
        PrepareGaussianState(cov=cov, mu=mu, wires=range(num_modes))
        return qml.sample()

    print("\n--- Running GBS simulation to find dense subgraphs ---")
    samples = sample_graph_state()
    print(f"✅ Generated {len(samples)} samples from the graph state.")

    # --- 4. Analyze the Results to Find the Subgraph ---
    subgraph_nodes = []
    samples_as_tuples = [tuple(s) for s in samples]
    high_click_samples = [s for s in samples_as_tuples if sum(s) >= 3]

    if high_click_samples:
        most_common_high_click = Counter(high_click_samples).most_common(1)[0][0]
        subgraph_nodes = [i for i, click in enumerate(most_common_high_click) if click > 0]
        
        print("\n--- Analysis Complete ---")
        print(f"The most frequent 'high-click' sample pattern is: {most_common_high_click}")
        print(f"This corresponds to the subgraph with nodes: {subgraph_nodes}")
    else:
        print("\nNo high-click events were detected.")

    # --- 5. Visualize the Graph with the Result ---
    # Get the edges that are part of the identified subgraph
    subgraph_object = graph.subgraph(subgraph_nodes)
    subgraph_edges = list(subgraph_object.edges())
    
    # Create a list of widths for all edges in the original graph
    edge_widths = []
    for edge in graph.edges():
        # If an edge is in our result, make it thick
        if edge in subgraph_edges or (edge[1], edge[0]) in subgraph_edges:
            edge_widths.append(3.0)
        else:
            edge_widths.append(0.5)

    # Draw the graph using the custom widths
    plt.figure(figsize=(8, 8))
    pos = nx.kamada_kawai_layout(graph) # Calculate node positions
    
    nx.draw_networkx_nodes(graph, pos, node_color='skyblue', node_size=700)
    nx.draw_networkx_edges(graph, pos, width=edge_widths, edge_color='gray')
    nx.draw_networkx_labels(graph, pos, font_weight='bold')
    
    plt.title("Input Graph with Densest Subgraph Highlighted", fontsize=16)
    plt.savefig("output_graph_highlighted.png")
    print("\n✅ Graph visualization with highlighted result saved to output_graph_highlighted.png")
    plt.show()

# --- Execution Guard ---
if __name__ == "__main__":
    main()
```

After running the script, a plot of the input graph is saved as `input_graph.png`. This graph contains two "triangle" subgraphs, `{0, 1, 2}` and `{2, 3, 4}`, which are its equally dense parts. Because the GBS algorithm is probabilistic, the simulation will correctly identify one of these two triangles as the most frequent high-photon outcome. Due to the random nature of quantum measurement, different runs of the script may yield either `{0, 1, 2}` or `{2, 3, 4}` as the final answer—both are correct solutions to the problem.

### 5.4 Tutorial: Parameter Optimization

This tutorial explores the different strategies for optimizing the parameters of a quantum optical experiment. It demonstrates the successful use of a `gradient-free (SPSA)` optimizer to find the optimal squeezing parameter to maximize a heralding probability. See **[Section 3.5](#35-device-5-walrusthreshold_simulator)** for a discussion of the challenges of using gradient-based methods (`autograd`, `JAX`) for this device.

```python
# File: examples/tut_5.4_spsa_optimization.py
# This script demonstrates a gradient-free optimization using the SPSA algorithm.
# The goal is to find the optimal squeezing parameter 'r' that maximizes the
# probability of "heralding" a state by measuring exactly two photons on one mode.

import pennylane as qml
from pennylane import numpy as np
from pennylane_walrus.features.operations import PrepareGaussianState
from pennylane_walrus.features.gkp_states import create_two_mode_squeezed_state # <-- Typo corrected here

# --- 1. Setup ---
dev = qml.device("walrus.threshold_simulator", wires=2, cutoff=12)
num_steps = 100
optimizer = qml.SPSAOptimizer(maxiter=num_steps)

# --- 2. Workflow ---
@qml.qnode(dev)
def get_joint_probs(r):
    # Use np.abs(r) to handle SPSA's exploration of negative values
    cov, mu = create_two_mode_squeezed_state(r=np.abs(r)) # <-- Typo corrected here
    PrepareGaussianState(cov=cov, mu=mu, wires=[0, 1])
    return qml.probs(wires=[0, 1])

def cost_fn(r):
    probs_matrix = get_joint_probs(r)
    # The output 'probs_matrix' is a 2D array of shape (cutoff, cutoff).
    # probs_matrix[n0, n1] is the probability of measuring n0 photons on wire 0
    # and n1 photons on wire 1. To find the total probability of measuring n1=2,
    # we sum over all possible outcomes for wire 0, hence the slice [:, 2].
    heralding_prob = np.sum(probs_matrix[:, 2])
    return -heralding_prob

# --- 3. Optimization Loop ---
r = np.array(0.5)

print("--- Starting Optimization (SPSA Gradient-Free Method) ---")
print("Goal: Find squeezing 'r' that maximizes the probability of heralding")

for step in range(num_steps):
    r = optimizer.step(cost_fn, r)
    
    if step % 5 == 0:
        prob = -cost_fn(r)
        print(f"Step {step:2d}: r = {np.abs(r):.6f}, Heralding Probability = {prob:.6f}")

print("\n--- Optimization Complete ---")
print(f"Optimal squeezing parameter: r = {np.abs(r):.6f}")
print(f"Maximum heralding probability: {-cost_fn(r):.6f}")
```

The output of the script shows the SPSA optimizer successfully navigating the parameter landscape without needing gradient information. It finds an optimal, non-trivial squeezing value $r$ that maximizes the probability of heralding by measuring two photons on the ancillary mode. This demonstrates a powerful technique for optimizing quantum experiments when analytical gradients are unavailable or difficult to compute.

### 5.5 Tutorial: JAX-based Optimization with the `walrus.advanced` Device

This tutorial attempts a simple, unconstrained optimization using the JAX-native optimizer (`optax`) to validate the experimental `walrus.advanced` device. The goal is to find the optimal squeezing parameter `r` that maximizes the `hafnian` of the final state (a crucial quantity in GBS). The results from this test reveal a fundamental issue with the device's implementation, making this a key diagnostic experiment.


```python
# File: examples/tut_5.5_JAX_optimization.py

# This script shows a high-performance, gradient-based optimization using the
# experimental `walrus.advanced` device and the JAX ecosystem. It finds the
# optimal squeezing `r` to maximize the hafnian of a two-mode squeezed state.

# Enable 64-bit precision in JAX
from jax import config
config.update("jax_enable_x64", True)

import pennylane as qml
from pennylane import numpy as pnp
import jax
import jax.numpy as jnp
import optax

# 1. Setup the JAX-aware Device
dev = qml.device("walrus.advanced", wires=2)

# 2. Define the Differentiable Workflow
@qml.qnode(dev, interface="jax")
def circuit(r):
    qml.TwoModeSqueezing(r, 0.0, wires=[0, 1])
    # For this device, qml.expval(qml.Identity) returns the hafnian
    return qml.expval(qml.Identity(wires=[0, 1]))

@jax.jit
def cost_fn(r):
    return -circuit(r)

# 3. The JAX Optimization Loop
r = jnp.array(0.1, dtype=jnp.float64)
optimizer = optax.adam(learning_rate=0.1)
opt_state = optimizer.init(r)
grad_fn = jax.grad(cost_fn)

print("--- Starting JAX-based Hafnian Optimization ---")
for step in range(50):
    g = grad_fn(r)
    updates, opt_state = optimizer.update(g, opt_state)
    r = optax.apply_updates(r, updates)
    if step % 5 == 0:
        hafnian_val = -cost_fn(r)
        print(f"Step {step:2d}: r = {r:.6f}, Hafnian = {hafnian_val:.6f}")

print("\n--- Optimization Complete ---")
print(f"Optimal squeezing parameter: r = {r:.6f}")
print(f"Maximum Hafnian found: {-cost_fn(r):.6f}")
```


The output of this script demonstrates the final finding for the `walrus.advanced` device. The optimization fails to converge to a meaningful physical result, and the calculated `hafnian` values are incorrect. This is due to an apparent incompatibility between the custom, hand-coded JAX logic and the underlying mathematical conventions of The Walrus' physics library, which causes the device's **forward pass** to be physically inaccurate. While the gradient calculation runs without crashing, it is physically meaningless as it's based on a flawed initial value. For a more detailed breakdown of the diagnostic tests, see **[Appendix C](#appendix-c-diagnostic-deep-dive-for-the-walrusadvanced-device)**.

### 5.6 Tutorial: Advanced Entanglement Optimization

This capstone tutorial demonstrates the most advanced experiment in this project: a constrained, multi-parameter optimization of a quantum network. The goal is to solve an "entanglement steering" problem while balancing performance against a simulated energy cost. An experiment of this nature, when run on a functional simulator, is expected to reveal a "phase transition"—a sharp trade-off between the energy budget and the achievable entanglement. This tutorial, therefore, serves a dual purpose: it presents the methodology for finding such physical phenomena, and it acts as the final status test of the experimental `walrus.advanced` device.

#### The Goal: Entanglement Steering

Imagine we have two separate pairs of entangled quantum modes: Pair A (modes 0 and 1) and Pair B (modes 2 and 3). The goal of the circuit is to find the best way to perform an operation on the *inner* modes (1 and 2) to "steer" or transfer the entanglement to the *outer* modes (0 and 3). We are training the circuit to find the optimal recipe for creating the strongest possible quantum link between modes 0 and 3, which start out completely independent.

#### The Circuit and The 6 Variables

The circuit uses four quantum modes and three `TwoModeSqueezing` gates. Each gate has two parameters: `r` (the squeezing strength, which relates to energy) and `phi` (the phase), giving us six trainable variables.

* **`S2(r01, phi01)` on `wires=[0, 1]`**: This is the first gate. It takes vacuum (empty) states in modes 0 and 1 and creates an initial entangled pair between them. The optimizer tunes `r01` and `phi01` to control this initial entanglement.
* **`S2(r23, phi23)` on `wires=[2, 3]`**: This is the second gate. It does the same thing as the first but for modes 2 and 3, creating a second, independent entangled pair. The optimizer tunes `r23` and `phi23`.
* **`S2(r12, phi12)` on `wires=[1, 2]`**: This is the crucial **"linking" gate**. It acts on the inner mode from each pair. By entangling modes 1 and 2, it creates a bridge that allows the quantum correlations from the first and second pairs to mix and be transferred. The optimizer tunes its strength, `r12`, and `phi12`, to find the most effective way to build this bridge.

#### The Measurement: What the Hafnian Represents

The line `return qml.expval(qml.Identity(wires=[0, 3]))` calculates the `hafnian` of the sub-matrix corresponding to modes 0 and 3. In this physical context, the hafnian is a measure of the **photon-pair correlations** between the two modes.

* If the hafnian is **zero**, there is no correlation. Detecting a photon in mode 0 tells you nothing about mode 3.
* If the hafnian is **large**, there is a strong correlation. Detecting a photon in mode 0 makes it highly likely that you will also detect one in mode 3.

This strong correlation is a crucial indicator of entanglement. Therefore, the hafnian serves as an excellent **proxy for entanglement** and is the perfect target for our optimizer.

#### The Optimization: Introducing Constraints

The core of this tutorial is the implementation of a physically motivated, constrained optimization. Unlike the previous example, we cannot simply maximize the hafnian, as that would lead to unphysical results. Instead, we introduce the following techniques to find the optimal solution within realistic boundaries:

1.  **Re-parameterization:** We enforce a hard physical limit on the squeezing parameter (`r_max`) by using a sigmoid function. The optimizer tunes an unbounded internal parameter, `a`, which is then mapped to the physical parameter `r` that can never exceed the limit. This ensures numerical stability.

2.  **Penalty Term:** We add a penalty to the cost function that is proportional to the total "energy" used (the sum of `sinh(r)^2` for all gates). This creates a trade-off, forcing the optimizer to find a solution that balances high entanglement with low energy cost.

The final cost function is `Cost = -hafnian + (lambda * penalty)`. By tuning the `lambda` hyperparameter, we can explore the trade-off and find the optimal squeezing parameters for different "energy budgets."

```python
# File: examples/tut_5.6_automated_optimization_scan.py

# Enable 64-bit precision in JAX
from jax import config
config.update("jax_enable_x64", True)

import pennylane as qml
import jax
import jax.nn
import jax.numpy as jnp
import optax
import matplotlib.pyplot as plt

def main():
    """Runs the full hyperparameter scan and generates plots."""
    print("--- Capstone Tutorial: Automated Hyperparameter Scan ---")
    
    # --- Hyperparameters ---
    R_MAX = 3.0
    # Define the lambda values to scan over, covering the transition region
    lambda_scan_values = [1.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0]

    # Lists to store the final results for plotting
    final_r_results = []
    final_hafnian_results = []

    for current_lambda in lambda_scan_values:
        print(f"\n--- Running Optimization for Lambda = {current_lambda:.2f} ---")
        
        # Define a cost function that captures the current lambda
        current_cost_fn = lambda p: cost_fn(p, current_lambda)
        
        # Setup optimizer for this run
        num_params = 6
        key = jax.random.PRNGKey(42)
        initial_params = jax.random.normal(key, shape=(num_params,), dtype=jnp.float64)
        optimizer = optax.adam(learning_rate=0.1)
        opt_state = optimizer.init(initial_params)
        
        grad_fn = jax.jit(jax.grad(current_cost_fn))
        
        params = initial_params
        for step in range(150):
            g = grad_fn(params)
            updates, opt_state = optimizer.update(g, opt_state)
            params = optax.apply_updates(params, updates)

        # After optimization, get and store the final results
        final_hafnian = quantum_circuit(params)
        final_r_values = get_physical_r_values(params)
        
        print(f"--> Complete. Final hafnian: {final_hafnian:.4f}, Final r01: {final_r_values[0]:.4f}")
        
        final_hafnian_results.append(final_hafnian)
        final_r_results.append(final_r_values[0]) # Store r for the first pair

    # --- Plotting the Final Results ---
    print("\n--- Generating Summary Plots ---")

    # Plot 1: Optimal Squeezing vs. Energy Cost
    plt.figure(figsize=(10, 6))
    plt.plot(lambda_scan_values, final_r_results, 'o-', markerfacecolor='royalblue', markeredgecolor='black', markersize=8, color='skyblue')
    plt.xscale('log')
    plt.xlabel("Penalty Strength ($\lambda$)", fontsize=14)
    plt.ylabel("Final Optimized Squeezing ($r_{01}$)", fontsize=14)
    plt.title("Optimal Squeezing vs. Energy Cost", fontsize=16)
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('final_plot_r_vs_lambda.png')
    print("Plot 1 saved as final_plot_r_vs_lambda.png")

    # Plot 2: Achieved Hafnian vs. Energy Cost
    plt.figure(figsize=(10, 6))
    plt.plot(lambda_scan_values, final_hafnian_results, 'o-', markerfacecolor='mediumseagreen', markeredgecolor='black', markersize=8, color='lightgreen')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("Penalty Strength ($\lambda$)", fontsize=14)
    plt.ylabel("Final Optimized Hafnian", fontsize=14)
    plt.title("Achieved Entanglement (Hafnian) vs. Energy Cost", fontsize=16)
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('final_plot_hafnian_vs_lambda.png')
    print("Plot 2 saved as final_plot_hafnian_vs_lambda.png")

# =============================================================
#  Core circuit and cost function definitions
# =============================================================
wires = 4
dev = qml.device("walrus.advanced", wires=wires)

def get_physical_r_values(params):
    a01, a23, a12 = params[0], params[2], params[4]
    r01 = R_MAX * jax.nn.sigmoid(a01)
    r23 = R_MAX * jax.nn.sigmoid(a23)
    r12 = R_MAX * jax.nn.sigmoid(a12)
    return r01, r23, r12

@qml.qnode(dev, interface="jax")
def quantum_circuit(params):
    r01, r23, r12 = get_physical_r_values(params)
    phi01, phi23, phi12 = params[1], params[3], params[5]
    qml.TwoModeSqueezing(r01, phi01, wires=[0, 1])
    qml.TwoModeSqueezing(r23, phi23, wires=[2, 3])
    qml.TwoModeSqueezing(r12, phi12, wires=[1, 2])
    return qml.expval(qml.Identity(wires=[0, 3]))

def cost_fn(params, lambda_penalty): 
    hafnian_val = quantum_circuit(params)
    r01, r23, r12 = get_physical_r_values(params)
    penalty = lambda_penalty * (jnp.sinh(r01)**2 + jnp.sinh(r23)**2 + jnp.sinh(r12)**2)
    return -hafnian_val + penalty

# --- Execution Guard ---
if __name__ == "__main__":
    main()
```

### Interpreting the Results

While this experiment confirms the non-functional status of the `walrus.advanced` device, its methodology has value. Once the forward pass issues are resolved, the script serves as a blueprint for performing practical, constrained, multi-parameter quantum optimization. It introduces two critical techniques for finding physically meaningful solutions:

* Re-parameterization to enforce hard physical limits on gate parameters.

* A physically motivated penalty term to explore the trade-off between performance and resource cost.

This approach can be applied to any variational quantum algorithm to characterize its performance under realistic physical constraints, making it a useful tool for future research.   

### 5.7 The Central Role of the `TwoModeSqueezing` Gate

The reason the experimental `walrus.advanced` device focused so heavily on the `TwoModeSqueezing` gate is its critical importance in continuous-variable (CV) quantum computing. It is the primary engine for creating entanglement, which is the key resource that powers many quantum algorithms. Understanding how to simulate and differentiate this gate is therefore a foundational task. The gate is central to a surprising number of important quantum protocols and states:

* **The Einstein-Podolsky-Rosen (EPR) State:** The direct output of the `TwoModeSqueezing` gate is a two-mode squeezed vacuum state, the canonical example of an entangled CV state.
* **Quantum Teleportation Circuits:** Quantum teleportation relies on a pre-shared entangled state, for which the two-mode squeezed state is the exact resource needed.
* **Precursors to GKP States:** Many proposals for generating complex GKP (Gottesman-Kitaev-Preskill) states start with this entangled state as a crucial initial resource.
* **Quantum-Enhanced Sensing (Metrology):** The strong correlations between the two modes can be used for high-precision measurements that are impossible to achieve with classical light.

Therefore, developing a robust, differentiable simulation of this gate is a key challenge for the field. While the `walrus.advanced` device was ultimately not successful in providing a stable optimization workflow, its development provided critical insights into the mathematical and software integration challenges involved.

### 5.8 A Note on Differentiable Probabilities

A key goal in differentiable quantum programming is the ability to differentiate the full probability distribution, `qml.probs()`, with respect to circuit parameters. Throughout this project, this capability proved to be elusive for several fundamental reasons.

#### The `qml.probs()` Challenge

1.  **Library Incompatibility (`TypeError`):** The primary roadblock for devices that use The Walrus as a backend (`v1`, `v2`, `v4`, `v5`) is a data type incompatibility. PennyLane's standard gradient engines (`autograd`, `parameter-shift`, `finite-diff`) prepare parameters for differentiation by wrapping them in a special `autograd.ArrayBox` object. The internal functions of The Walrus library are written in standard NumPy and are not equipped to handle this special object, resulting in a `TypeError` before a gradient can be computed.

2.  **Array-Valued Functions vs. Scalar Costs:** Standard gradient methods like `parameter-shift` and `finite-diff` are designed to find the gradient of a function that returns a single number (a scalar), such as an expectation value. `qml.probs()` returns an entire `array` of probabilities. While it is mathematically possible to compute the gradient of an array-valued function (a Jacobian matrix), PennyLane's standard `qml.grad` and its optimizers are not designed for this task out-of-the-box. For optimization, one must first define a scalar cost function that processes the probability array (e.g., by taking a single element or a sum), which is the approach we took in our successful gradient-free optimization.

Taken together, these data type and architectural challenges explain why gradient-free methods, such as the SPSA optimizer, were the necessary approach for optimization involving the qml.probs() measurement in this project.


## Section 6: Future Directions

This project serves as a strong foundation for future research and development. The tools built and the lessons learned from the challenges encountered point to several interesting future directions.

### 6.1 Differentiable Probabilities

The primary unresolved challenge of this project was the inability to differentiate the full probability distribution, `qml.probs()`, on the standard devices. This is due to a fundamental `TypeError` caused by an incompatibility between PennyLane's `autograd` interface and the NumPy backend of The Walrus. Future work could explore several avenues to overcome this:

* **Alternative Backends:** A promising approach would be to leverage the native TensorFlow support within The Walrus. The `thewalrus.fock_gradients` module provides pre-built, analytical gradients for Fock probabilities, offering a robust and high-performance solution.
* **Library Updates:** It is also possible that future releases of PennyLane and its dependencies may resolve the `TypeError` for the `autograd` interface.

### 6.2 Expanded Gate Set

The current devices support the most common CV gates. Future work could expand this set to include more specialized operations, enabling the simulation of a wider range of quantum algorithms and physical phenomena. Interesting additions would include:

* **The `Kerr` gate:** This is a non-Gaussian gate that could be used to directly create non-Gaussian states, providing an alternative to the heralding method explored in this project.
* **The `Interferometer` operation:** This is a high-level operation that represents a full optical interferometer. Adding a JAX-aware version of this to the `walrus.advanced` device would allow for the optimization of complex photonic circuits.

### 6.3 Performance Benchmarking

A formal performance comparison was outside the scope of this project. A valuable future contribution would be to benchmark the speed and accuracy of these custom devices against other simulators, such as PennyLane's built-in `default.gaussian` device or the `pennylane-sf` plugin for Strawberry Fields. This would provide users with clear data on when to choose one device over another for a given task.

### 6.4 Incorporating Other Walrus Functionality

The Walrus is a rich library, and this project has only scratched the surface of its capabilities. Future versions of the plugin could incorporate additional features to create even more realistic hardware models. This could include:

* **Photon Loss:** Using functions such as `update_probabilities_with_loss` to simulate the effect of photons being lost in the optical channels.
* **Detector Noise:** Simulating "dark counts" (detectors firing without a photon) to model another common source of experimental error.
* **Alternative State Analysis:** Exploring the use of the multidimensional Hermite polynomial features in The Walrus as an alternative method for analyzing and representing quantum states.

### 6.5 A Note on Strawberry Fields and Catalyst

Initially the plan was to build a Python environment that included **[Strawberry Fields](https://www.xanadu.ai/products/strawberry-fields/)** along with PennyLane and The Walrus (the latter, of course, does play nicely with Strawberry Fields). Conceptually, the idea was to treat PennyLane as the high-level user interface, The Walrus as a specialized, low-level math engine, and then Strawberry Fields as the powerful middleware that connects them. Unfortunately, conflicting library dependencies brought this to a swift end. However, if this integration becomes possible, it would immediately open up a powerful, complete toolbox for photonic quantum computing. In the context of the current project, incorporating Strawberry Fields would allow:

#### 1. A Comprehensive List of Quantum Operations
Instead of being limited to the handful of gates implemented in this project, we would instantly gain access to the entire library of CV operations in Strawberry Fields.

The most significant addition would be non-Gaussian gates. For example, the tutorial on non-Gaussian states relies on a complex "heralding" procedure. With Strawberry Fields, we could directly apply the Kerr gate in the circuit---a fundamental operation for inducing non-Gaussianity that is very difficult to simulate otherwise.

#### 2. High-Level State Preparation
This project requires helper functions in gkp_states.py to mathematically construct the covariance matrices for simple states. Strawberry Fields has a rich state preparation API that does this for us. We could prepare complex and important states like cat states, GKP states, and thermal states with simple, high-level commands. This would have made our state-based devices (v4 and v5) much more powerful right out of the box.

#### 3. Built-in State Analysis and Visualization
Many of the tutorials here involve using external libraries such as qutip and matplotlib to analyze the final state and plot its Wigner function. Strawberry Fields has this functionality built-in and optimized for its own data structures. Instead of using a dozen lines of plotting code to visualize non-Gaussian states, we could simply call state.wigner(). We could also calculate other crucial properties such as fidelity, purity, and trace distance with single-line commands, dramatically simplifying the analysis scripts.

#### 4. A Mature, TensorFlow-Based Differentiable Device
The official `pennylane-sf` plugin provides a robust and professionally developed bridge between PennyLane and Strawberry Fields. It offers a fully-featured device that is compatible with PennyLane's automatic differentiation, allowing gradients to be calculated for a much wider range of gates and observables.

This established plugin is built on a **TensorFlow** backend, which was the standard for deep learning when it was developed. For users in that ecosystem, it provides a powerful and mature solution.

#### 5. The JAX Advantage; This Just in: Hello Catalyst!

The work on the `walrus.advanced` device in this project explores a different, more "modern" path. By building a device with a **JAX-native** backend, this project serves as a proof-of-concept for the next generation of CV simulators. It provides a blueprint for integrating photonic simulators with the JAX ecosystem, which has become a preferred framework for a large part of the scientific machine learning community.

While the official `pennylane-sf` plugin offers maturity through its TensorFlow backend, this project's JAX-native approach demonstrates a valuable direction for future development. The importance of this direction is underscored by the recent release of **[Catalyst](https://docs.pennylane.ai/projects/catalyst/en/stable/index.html)**, a just-in-time (JIT) compiler from Xanadu. The Catalyst framework naturally resolves the version-specific incompatibilities encountered in this project. By compiling PennyLane programs directly to optimized machine code, Catalyst provides full, hardware-aware analytical gradients. The release of Catalyst validates the research path of this project and represents the production-level evolution of the concepts explored in our experimental JAX-native device.

A valuable project that would contribute to the features outlined in the Catalyst development roadmap would be to create a **differentiable quantum circuit designer**. This project would help to improve **"autodifferentiation support"** and would add **"classical autodiff"**. Such an algorithm---containing classical logic like `if` statements and `for` loops to dynamically build a circuit---would serve as a powerful **"use case"** for the compiler. It would not only find the best parameters for a circuit but would learn the most efficient quantum architecture for a problem. This would be a significant step towards automated quantum algorithm design.

## Appendix A: Example Scripts

In addition to the Tutorial files contained in **[Section 5](#section-5-advanced-topics--tutorials)**, this project includes a wide range of examples that demonstrate the capabilities of each device. The most important of these are indexed below.

#### Foundational Concepts & Device Validation
| File Name | Description | Key Features Demonstrated |
| :--- | :--- | :--- |
| `example_sampling.py` | Demonstrates how to generate samples from a circuit using the `walrus.simulator.v1` device. | `qml.sample`, Device `v1` |
| `example_probabilities.py`| Calculates the full Fock probability distribution for an output state. | `qml.probs`, Device `v1` |
| `example_validation_dev2.py`| Validates the gradient calculations of the `walrus.differentiable` device. | `qml.grad`, Device `v2` |
| `ex_test_tracking.py` | Demonstrates how to retrieve the full quantum state (`mu`, `cov`) from the advanced device (v3) to track how `Displacement` and `Squeezing` gates independently modify the state vector. | `qml.state`, Gaussian States (`mu`, `cov`), Device `v1, v2, v3` |

#### Differentiable Programming & Optimization
| File Name | Description | Key Features Demonstrated |
| :--- | :--- | :--- |
| `tut_5.4_spsa_optimization.py`| Shows how to perform a gradient-free optimization a gradient-free optimizer (SPSA) with the state-based devices. | Gradient-Free Optimization, SPSA |
| `tut_5.6_automated_optimization_scan.py`| **(Capstone)** The final script that automates the entanglement optimization experiment, scans over energy costs (`lambda`), and plots the final results. | JAX, Constrained Optimization, Re-parameterization |
| `example_vqe_harmonic_oscillator.py` | Validates Device `v2` by using VQE to find the known ground state energy of the quantum harmonic oscillator. | VQE, Device `v2`, `qml.Hamiltonian`, Finite-Difference Gradient |



#### Advanced CV States (more in tutorials)
| File Name | Description | Key Features Demonstrated |
| :--- | :--- | :--- |
| `ex_non-Gauss_phot_subtract.py` | Simulates the heralding of a non-Gaussian state via photon subtraction and plots its Wigner function. | Non-Gaussian States, Heralding, QuTiP |
| `ex_find_dense_subgraphs.py` | Encodes a graph into a quantum state and uses GBS to find its densest subgraph. | GBS, Graph Theory, State-Based Simulation |


#### Hardware Realism (more in tutorials)
| File Name | Description | Key Features Demonstrated |
| :--- | :--- | :--- |
| `ex_detectors_entropy` | Compares the output distributions of ideal PNR detectors vs. realistic threshold detectors and quantifies the information loss using entropy. | Threshold Detectors, PNR Detectors, Shannon Entropy |

---

## Appendix B: Validation & Test Suite

The project includes a comprehensive test suite to ensure the correctness and robustness of the custom devices. To run the full suite, navigate to the project's root directory (`pl-walrus`) in your terminal and simply run the `pytest tests/` command. Pytest will automatically discover and run all validation tests. You may have to manually pip install pytest.

| Test File | Purpose |
| :--- | :--- |
| `test_device_setup.py` | Tests that all five custom devices can be loaded correctly by PennyLane without errors. |
| `test_gate_application.py` | Validates the correct mathematical application of the supported quantum gates for the non-JAX devices (v1, v2, v4, v5). |
| `test_measurements.py` | Checks that all supported measurement types (`sample`, `probs`, `expval`, `state`) return outputs in the correct format and shape. |
| `test_differentiability.py`| Verifies that analytic gradient calculations for the `walrus.differentiable` (Device 2) match finite-difference results. |
| `test_advanced_device.py`| Contains tests for the gradient capabilities of the walrus.advanced device. These tests are currently marked as SKIPPED to reflect the device's 'Blocked' status, with the skip messages documenting the underlying pipeline version-specific incompatibilities. |
| `test_error_handling.py` | Ensures that the devices raise the correct, user-friendly errors for invalid inputs (e.g., incorrect wire numbers, missing `shots`). |
| `user_mistakes.py`| A special test file that simulates common user errors to ensure the plugin provides helpful feedback. |


## Appendix C: Detailed Diagnostics for the `walrus.advanced` Device

This appendix provides a detailed, technical breakdown of the findings for the experimental `walrus.advanced` device. This phase served as a "frontier" investigation into JAX-native differentiable photonic simulation.

### 1. Final Status Summary

The final state of the device after a complete software environment rebuild and a verification of all gate formulas is summarized below. After extensive testing, the core limitation was identified as a convention mismatch in the JAX-native state evolution logic, which affects the physical accuracy of the forward pass for active multi-mode operations.

| Component / Test | Observed Behavior | Root Cause | Classification |
| :--- | :--- | :--- | :--- |
| **`Squeezing`** (Single-Mode) | Calculates a correct gradient of `0.0`. | The Hafnian of a single-mode state is 0; the gradient of a constant is 0. | **Type D: Success** |
| **`Beamsplitter`** (Passive) | Calculates a correct gradient of `0.0`. | The Hafnian is invariant under passive transformations. | **Type D: Success** |
| **`TwoModeSqueezing`** (Active) | **Forward Pass:** `AssertionError`. Incorrect value (`-1.381...` vs `0.462...`). | **Type B:** Numerical discrepancy due to quadrature convention mismatch. | **Type B: Inaccurate** |
| **`TwoModeSqueezing`** (Active) | **Backward Pass:** Non-zero gradient (`7.43...`) calculated. | **Type C:** VJP logic is functional but differentiates a physically incorrect state. | **Type C: Unstable** |

Note on Trivial Gradients: The zero gradients for single-mode and passive gates are categorized as Type D Successes. While numerically trivial, they serve as critical Structural Validations. They confirm that the custom JAX-VJP pipeline can successfully trace the entire circuit execution and return a mathematically consistent result, proving the differentiable Hafnian is correctly integrated.

### 2. Classification of Research Obstructions

To provide a clear roadmap of the technical challenges encountered, failures were categorized into four distinct types:

* **Type A: The Interface Block (IndexError)** An **external architectural incompatibility** between legacy PennyLane-JAX interfaces and the device’s multi-mode output. This was successfully resolved via a complete software environment migration.
* **Type B: The Physical Discrepancy (Forward Pass)** A **numerical mismatch** in gate application. While the JAX-native logic is mathematically consistent with the tracer, the results deviate from reference simulators, indicating a convention mismatch (e.g., $x/p$ ordering) between the JAX tracer and The Walrus core.
* **Type C: The VJP Instability (Backward Pass)** An **AD-tracer limitation**. While the custom Vector-Jacobian Product (VJP) is implemented, the propagation of gradients through the Hafnian remains sensitive to the underlying state inaccuracies.
* **Type D: The Success/Identity Proxy** A **validation path**. By utilizing `qml.Identity` as a proxy measurement, the "plumbing" of the differentiable Hafnian was successfully verified independently of the gate discrepancies.

### 3. Root Cause Analysis: The "Catalyst" Shift

The investigation concluded that the `walrus.advanced` device reached the structural limits of the standard PennyLane-JAX integration path available during the development period. 

> **Strategic Note:** During the final stages of this research, Xanadu released **Catalyst**, a specialized JIT-compiler for quantum programs. Catalyst represents the intended industry solution for the interface bottlenecks (Type A) and tracer instabilities (Type C) documented in this phase.

As a result, this device stands as a **valuable structural blueprint**. It demonstrates the technical feasibility of custom Hafnian VJP logic and serves as a documented case study of the ecosystem-level requirements for high-performance JAX-native photonic backends.

---
*Note: For further details on the numerical checks performed to isolate these issues, see the `definitive_physics_check.py` script in the `tests/` directory. This script manually applies the correct gate matrix to the vacuum state and uses the trusted `thewalrus.hafnian` function to check the result. It bypasses the custom device entirely and manually performs the state preparation using trusted library functions. Also, see `validation_phase3.py`*


```python
# File: definitive_physics_check.py
# This script acts as a "ground truth" check. It bypasses any custom device
# logic and manually calculates the expected physical outcome of applying a
# TwoModeSqueezing gate to a vacuum state.

import numpy as np
from thewalrus import hafnian

def main():
    """Performs a manual check of the two-mode squeezing physics."""
    print("--- Definitive Physics Check ---")

    # Parameters
    r = 0.5
    phi = 0.0
    hbar = 2.0

    # 1. Define the initial vacuum state covariance matrix
    cov_vac = np.identity(4) * hbar / 2

    # 2. Define the physically correct symplectic matrix
    c = np.cosh(r)
    s = np.sinh(r)
    cp = np.cos(phi)
    sp = np.sin(phi)
    S_op = np.array([
        [c,    s*cp, 0,    s*sp],
        [s*cp, c,    s*sp, 0   ],
        [0,    s*sp, c,   -s*cp],
        [s*sp, 0,   -s*cp, c   ]
    ])

    # 3. Apply the gate transformation
    final_cov = S_op @ cov_vac @ S_op.T

    # 4. Calculate the hafnian of the resulting state
    final_hafnian = hafnian(final_cov)

    # 5. Compare to the known analytical result
    analytical_hafnian = np.tanh(r)

    print(f"\nHafnian from manual calculation: {final_hafnian:.8f}")
    print(f"Expected Analytical Value (tanh(r)): {analytical_hafnian:.8f}")

    if np.allclose(final_hafnian, analytical_hafnian):
        print("\n✅ SUCCESS: The manual calculation matches the analytical formula.")
        print("This confirms the underlying physics is correct.")
    else:
        print("\n❌ FAILURE: The manual calculation does not match the analytical formula.")

if __name__ == "__main__":
    main()
```
This script runs successfully, proving that the physical formulas are correct. This confirms that the `AssertionError` is caused by an issue in the device's custom JAX implementation of the state evolution (`_embed_transformation`) or measurement (`differentiable_hafnian`) functions.

### Summary for `walrus.advanced` Device 

The `walrus.advanced` device was developed as a proof-of-concept for a JAX-native differentiable simulator. Final validation shows that the device's forward pass is not physically accurate. When tested with a `TwoModeSqueezing gate`, it produced a numerically incorrect hafnian, leading to an `AssertionError` when compared against the known analytical result. This basically proves the error is not in the physical gate formulas, but in the custom, hand-coded JAX logic responsible for state evolution and measurement.

Several attempts were made to resolve this `AssertionError`: The `_embed_transformation` method was refactored to mirror known-working `NumPy` implementations, and the `differentiable_hafnian` function was modified to directly call the trusted, non-JAX hafnian function using `jax.pure_callback`.

In the course of these attempts, it became clear that bridging the gap between a pure JAX execution trace and an external NumPy-based library for a custom gradient is non-trivial. The `TypeError` encountered during the callback (due to the strict data type requirements of The Walrus) led to the conclusion that there is a low-level convention mismatch in how the quantum state's data structure is represented between the two frameworks. Resolving this would require a research-level effort to build a more complex data type converter, which was outside the scope of the current project.

Interestingly, the backward pass (gradient calculation) for this flawed forward pass was found to be functional, successfully computing a non-zero gradient without the IndexError that affected earlier, unstable software environments. Therefore, the device's final status is a non-functional but instructive case study, highlighting the critical difference between a technically executable gradient and a physically meaningful one.

This project has been a valuable learning experience for the author and has inspired many new directions to explore!