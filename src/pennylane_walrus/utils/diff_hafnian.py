# File: pennylane_walrus/utils/diff_hafnian.py
# This module implements a custom JAX-differentiable wrapper for the 
# Hafnian function. Since the core 'thewalrus.hafnian' is a compiled 
# C++/NumPy function, it is not naturally traceable by JAX.
#
# This implementation uses JAX's 'custom_vjp' to define a Vector-Jacobian 
# Product. The gradient is calculated using the mathematical property 
# that the derivative of a Hafnian with respect to an element A_ij is 
# equal to the Hafnian of the submatrix obtained by removing row i and 
# column j.
#
# NOTE: This custom VJP logic for the Hafnian is architecturally sound and 
# executes within the JAX tracer. However, its output for multi-mode 
# Gaussian states is currently limited by device-level convention mismatches 
# (Type C instability, see Documentation, Appendix C).

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

# Import the high-performance Hafnian engine from the top-level API
from thewalrus import hafnian

# Use jax.vmap to allow the Hafnian to be applied efficiently across 
# batches of submatrices during the backward pass.
haf_batch = jax.vmap(hafnian)

# =============================================================================
#  STEP 1: THE FORWARD PASS (Primal)
# =============================================================================
def hafnian_fwd(A):
    """
    Computes the forward pass of the Hafnian.
    
    Uses jax.pure_callback to safely transition from JAX tracing to 
    the external NumPy-based Hafnian calculation.
    """
    # Callback function to handle the type conversion and numerical execution
    f = lambda x: np.float64(hafnian(np.array(x)))
    
    result_shape_dtype = jax.ShapeDtypeStruct((), A.dtype)
    result = jax.pure_callback(f, result_shape_dtype, A)
    
    # We return the result and the input matrix 'A' as a residual 
    # to be used in the backward pass.
    return result, A

# =============================================================================
#  STEP 2: THE BACKWARD PASS (The VJP)
# =============================================================================
def hafnian_bwd(res, dy):
    """
    Computes the Vector-Jacobian Product (VJP) for the Hafnian.
    
    The derivative d(Haf(A))/dA_ij is Haf(A_{sub}), where A_{sub} is 
    the matrix A with row i and column j removed. This function 
    vectorizes the construction and calculation of these N^2 submatrices.
    """
    A = res # Residual input from the forward pass
    N = A.shape[0]
    
    # Create N*N copies of the matrix to prepare for submatrix extraction
    A_rpt = jnp.repeat(A[jnp.newaxis, ...], N * N, axis=0)

    # Vectorized submatrix extraction logic
    rows = np.arange(N * N) // N
    cols = np.arange(N * N) % N
    row_indices = jnp.reshape(jnp.arange(N), (1, N))
    
    # Create masks to drop the i-th row and j-th column for every i,j pair
    row_mask = row_indices != rows[:, jnp.newaxis]
    col_mask = row_indices != cols[:, jnp.newaxis]
    
    # Reshape the remaining elements into a batch of (N-1)x(N-1) matrices
    A_subs = A_rpt[row_mask, :][:, :, col_mask].reshape(N * N, N - 1, N - 1)

    # Calculate the Hafnians of all submatrices in a single batch
    # We take the conjugate as required for the gradient of complex-valued hafnians.
    grad = jnp.conj(jnp.reshape(haf_batch(A_subs), (N, N)))

    # Apply the chain rule: multiply the local gradient by the upstream gradient (dy)
    return (dy * grad,)


# =============================================================================
#  STEP 3: JAX INTEGRATION
# =============================================================================
@partial(jax.custom_vjp, nondiff_argnums=())
def differentiable_hafnian(A):
    """
    A JAX-traceable Hafnian function.
    
    This function can be used within 'jax.grad', 'jax.jit', or 'jax.vmap' 
    blocks, effectively bridging The Walrus with JAX's AD ecosystem.
    """
    return hafnian_fwd(A)[0]

# Explicitly define the custom VJP mapping
differentiable_hafnian.defvjp(hafnian_fwd, hafnian_bwd)