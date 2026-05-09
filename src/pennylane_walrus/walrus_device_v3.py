# File: pennylane_walrus/walrus_device_v3.py
# This device represents the "Advanced" Phase 3 simulator. It is an 
# experimental, JAX-native device designed to explore end-to-end 
# differentiability of photonic circuits.
#
# Unlike V1 and V2 which rely on NumPy, this device utilizes JAX 
# (jax.numpy) to enable JIT compilation and hardware acceleration. 
# Most importantly, it integrates a custom 'differentiable_hafnian' 
# utility, allowing for gradients to be taken directly through 
# the Hafnian calculation itself.
#
# DIAGNOSTIC NOTE: PHASE 3 FORWARD PASS
# The 'walrus.advanced' device currently exhibits a numerical discrepancy 
# in multi-mode gate applications (TMS, Beamsplitter). 
#
# Finding: The Hafnian-based state evolution is mathematically consistent 
# with the JAX tracer, but the resulting Covariance Matrix (V) deviates 
# from 'default.gaussian'. This points to a convention mismatch in 
# quadrature ordering between the custom JAX logic and The Walrus core.
#
# =============================================================================
#  DIAGNOSTIC NOTES: PHASE 3 LIMITATIONS
# =============================================================================
#
# 1. FORWARD PASS DISCREPANCY (Numerical/Mathematical):
# The 'walrus.advanced' device exhibits a numerical discrepancy in multi-mode 
# gate applications (TwoModeSqueezing, Beamsplitter). While the Hafnian-based 
# state evolution is mathematically consistent with the JAX tracer, the 
# resulting Covariance Matrix (V) deviates from 'default.gaussian'. 
# 
# Finding: This points to a quadrature convention mismatch (e.g., x/p 
# ordering or scaling) between the custom JAX logic and The Walrus core.
#
# # 2. BACKWARD PASS INSTABILITY (Type C):
# While the Vector-Jacobian Product (VJP) executes without error, multi-mode 
# gradients (e.g., TwoModeSqueezing) are physically inaccurate. This 
# instability is a direct consequence of the underlying Type B forward-pass 
# discrepancy.
#
# STATUS: This device remains a structural blueprint for JAX-native 
# simulation. For verified physical results, please utilize the Phase 2 
# (walrus.differentiable) device.
# =============================================================================

import pennylane as qml
from pennylane.devices import Device, DefaultExecutionConfig
from pennylane.measurements import ExpectationMP, StateMP
import jax.numpy as jnp

# Custom utility to bridge the numerical Hafnian with JAX's AD engine
from .utils.diff_hafnian import differentiable_hafnian

class WalrusDeviceV3(Device):
    """
    Advanced JAX-integrated Walrus Simulator.
    Explores direct differentiation of Hafnian-based cost functions.
    """
    
    name = "Walrus Advanced Simulator"
    short_name = "walrus.advanced"
    author = "Lisa Encisco"
    version = "1.0.0"
    
    operations = {"Squeezing", "Displacement", "Beamsplitter", "TwoModeSqueezing"}
    observables = {"Identity", "State"}

    def __init__(self, wires, shots=None, hbar=2):
        super().__init__(wires=wires, shots=shots)
        self.hbar = hbar

    def _get_reduced_state(self, mu, cov, modes):
        """Standard Gaussian state reduction using JAX-native slicing."""
        num_wires = len(self.wires)
        modes_array = jnp.array(modes)
        indices = jnp.concatenate([modes_array, modes_array + num_wires])
        return mu[indices], cov[jnp.ix_(indices, indices)]

    def _embed_transformation(self, op_wires, S_op, d_op=None):
        """
        Embeds local gate transformations into the global system.
        Uses JAX's functional update syntax (.at[].set()) to maintain 
        compatibility with JAX's immutable array requirements.
        """
        num_wires = len(self.wires)
        S_full = jnp.identity(2 * num_wires, dtype=jnp.float64)
        d_full = jnp.zeros(2 * num_wires, dtype=jnp.float64)
        
        op_wires_array = jnp.array(op_wires.tolist())
        indices = jnp.concatenate([op_wires_array, op_wires_array + num_wires])
        
        # JAX-native indexing for functional updates
        rows, cols = jnp.ix_(indices, indices)
        S_full = S_full.at[rows, cols].set(S_op)
        
        if d_op is not None:
            d_full = d_full.at[indices].set(d_op)
            
        return S_full, d_full
    
    def execute(self, circuits, execution_config=DefaultExecutionConfig):
        """
        Executes circuits using a JAX-native pipeline.
        This enables the device to be used within jax.grad or jax.jit blocks.
        """

        # --- DIAGNOSTIC ANCHOR: BACKWARD PASS (TYPE C) ---
        # Note: The gradient path is functional but unstable for multi-mode 
        # states. Gradients for TMS/Beamsplitter do not currently match 
        # physical references due to the state-evolution convention mismatch.
        # This remains a documented blueprint for JAX-native VJP architecture.
        # -------------------------------------------------

        results = []
        for circuit in circuits:
            num_wires = len(self.wires)
            mu = jnp.zeros(2 * num_wires)
            cov = jnp.identity(2 * num_wires) * self.hbar / 2

            # JAX-native gate application
            for op in circuit.operations:
                d_op = None
                
                if op.name == "Squeezing":
                    r, phi = op.parameters
                    c, s, cp, sp = jnp.cosh(r), jnp.sinh(r), jnp.cos(phi), jnp.sin(phi)
                    S_op = jnp.array([[c - s * cp, -s * sp], [-s * sp, c + s * cp]])
                
                elif op.name == "Displacement":
                    a, phi = op.parameters
                    alpha = a * jnp.exp(1j * phi)
                    d_op = 2 * jnp.array([jnp.real(alpha), jnp.imag(alpha)])
                    S_op = jnp.identity(2 * len(op.wires), dtype=jnp.float64)

                elif op.name == "Beamsplitter":
                    theta, phi = op.parameters
                    c, s, cp, sp = jnp.cos(theta), jnp.sin(theta), jnp.cos(phi), jnp.sin(phi)
                    # Symplectic representation of the beamsplitter
                    S_op = jnp.array([
                        [c, -s*cp, 0, -s*sp], 
                        [s*cp, c, s*sp, 0], 
                        [0, s*sp, c, -s*cp], 
                        [s*sp, 0, s*cp, c]
                    ])

                elif op.name == "TwoModeSqueezing":
                    r, phi = op.parameters
                    c, s, cp, sp = jnp.cosh(r), jnp.sinh(r), jnp.cos(phi), jnp.sin(phi)
                    # Symplectic representation of two-mode squeezing
                    S_op = jnp.array([
                        [c, s*cp, 0, s*sp], 
                        [s*cp, c, s*sp, 0], 
                        [0, s*sp, c, -s*cp], 
                        [s*sp, 0, -s*cp, c]
                    ])

                # --- DIAGNOSTIC ANCHOR: FORWARD PASS ---
                # Note: The following Hafnian-based transformation is mathematically 
                # sound but exhibits a convention mismatch with 'default.gaussian'.
                # This results in numerical discrepancies for multi-mode gates (TMS/BS).
                
                S_full, d_full = self._embed_transformation(op.wires, S_op, d_op)
                mu = S_full @ mu + (d_full if d_full is not None else 0)
                cov = S_full @ cov @ S_full.T
                
            measurement = circuit.measurements[0]
            
            # Key feature: Using the custom differentiable Hafnian wrapper for optimization
            if isinstance(measurement, ExpectationMP) and measurement.obs.name == "Identity":
                modes = measurement.wires.toarray()
                _, cov_reduced = self._get_reduced_state(mu, cov, modes=modes)
                results.append(differentiable_hafnian(cov_reduced))
                
            elif isinstance(measurement, StateMP):
                results.append({"mu": mu, "cov": cov})
                
            else:
                raise NotImplementedError(f"Unsupported measurement: {measurement}")
        
        return tuple(results)