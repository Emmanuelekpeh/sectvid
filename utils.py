"""
Utility functions for the project.
"""
import numpy as np

def create_sparse_matrix(rows, cols, sparsity, init_method='xavier', seed=None):
    """
    Creates a sparse matrix with proper initialization.
    
    Args:
        rows, cols: Matrix dimensions
        sparsity: Fraction of non-zero elements
        init_method: 'xavier', 'he', 'orthogonal', or 'uniform'
        seed: Random seed for reproducibility
    """
    if seed is not None:
        np.random.seed(seed)
        
    num_non_zero = int(rows * cols * sparsity)
    matrix = np.zeros((rows, cols))
    
    # Ensure unique connections
    indices = np.random.choice(rows * cols, size=num_non_zero, replace=False)
    row_indices = indices // cols
    col_indices = indices % cols
    
    # Initialize values based on method
    if init_method == 'xavier':
        fan_in, fan_out = cols, rows
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        values = np.random.uniform(-limit, limit, size=num_non_zero)
    elif init_method == 'he':
        fan_in = cols
        std = np.sqrt(2.0 / fan_in)
        values = np.random.normal(0, std, size=num_non_zero)
    elif init_method == 'orthogonal':
        # For sparse matrices, use scaled random orthogonal values
        scale = np.sqrt(2.0 / (rows + cols))
        values = np.random.randn(num_non_zero) * scale
    else:  # uniform
        values = np.random.uniform(-0.1, 0.1, size=num_non_zero)
    
    matrix[row_indices, col_indices] = values
    return matrix

def apply_weight_regularization(weights, l1_reg=0.0, l2_reg=0.0):
    """Apply L1 and L2 regularization to weights."""
    regularization = 0.0
    if l1_reg > 0:
        regularization += l1_reg * np.sum(np.abs(weights))
    if l2_reg > 0:
        regularization += l2_reg * np.sum(weights ** 2)
    return regularization

def clip_weights(weights, min_val=-1.0, max_val=1.0):
    """Clip weights to prevent extreme values."""
    return np.clip(weights, min_val, max_val)

def maintain_sparsity(weights, target_sparsity, method='magnitude'):
    """
    Maintain target sparsity by pruning smallest weights.
    
    Args:
        weights: Weight matrix
        target_sparsity: Target fraction of non-zero weights
        method: 'magnitude' or 'random'
    """
    flat_weights = weights.flatten()
    num_weights = len(flat_weights)
    target_nonzero = int(num_weights * target_sparsity)
    
    if method == 'magnitude':
        # Keep weights with largest absolute values
        indices = np.argsort(np.abs(flat_weights))[-target_nonzero:]
    else:  # random
        indices = np.random.choice(num_weights, size=target_nonzero, replace=False)
    
    # Create sparse mask
    mask = np.zeros(num_weights, dtype=bool)
    mask[indices] = True
    
    # Apply mask
    sparse_weights = weights.copy()
    sparse_weights.flat[~mask] = 0.0
    
    return sparse_weights

def normalize_weights(weights, method='l2', axis=None):
    """
    Normalize weights using different methods.
    
    Args:
        weights: Weight matrix
        method: 'l2', 'l1', 'max', or 'spectral'
        axis: Normalization axis (None for global)
    """
    if method == 'l2':
        norm = np.linalg.norm(weights, axis=axis, keepdims=True)
        norm = np.maximum(norm, 1e-8)  # Avoid division by zero
        return weights / norm
    elif method == 'l1':
        norm = np.sum(np.abs(weights), axis=axis, keepdims=True)
        norm = np.maximum(norm, 1e-8)
        return weights / norm
    elif method == 'max':
        max_val = np.max(np.abs(weights), axis=axis, keepdims=True)
        max_val = np.maximum(max_val, 1e-8)
        return weights / max_val
    elif method == 'spectral':
        # Spectral normalization (for matrices)
        if weights.ndim == 2:
            u, s, vt = np.linalg.svd(weights, full_matrices=False)
            return weights / s[0] if s[0] > 1e-8 else weights
        else:
            return normalize_weights(weights, method='l2', axis=axis)
    
    return weights
