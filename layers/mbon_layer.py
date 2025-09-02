"""
Mushroom Body Output Neuron (MBON) Layer.
"""
import numpy as np
from utils import (create_sparse_matrix, maintain_sparsity, normalize_weights, 
                   clip_weights, apply_weight_regularization)
import config

class MBONLayer:
    def __init__(self):
        self.weights = create_sparse_matrix(
            config.NUM_MBONS, 
            config.NUM_KCS, 
            config.MBON_SPARSITY,
            init_method=config.WEIGHT_INIT_METHOD,
            seed=config.WEIGHT_INIT_SEED + 1  # Different seed for diversity
        )
        self.original_sparsity = config.MBON_SPARSITY
        self.weight_stats = {'mean': 0.0, 'std': 0.0, 'sparsity': config.MBON_SPARSITY}
        self.eligibility_trace = np.zeros_like(self.weights)  # For better plasticity
        self.trace_decay = 0.9

    def get_output(self, kc_output):
        """
        Generates output from the MBON layer based on KC activation.
        """
        return self.weights @ kc_output

    def update_weights(self, delta, kc_output=None, regularize=True):
        """
        Applies a delta to the weights with improved plasticity mechanisms.
        
        Args:
            delta: Weight update
            kc_output: KC activation pattern for eligibility trace
            regularize: Whether to apply regularization
        """
        # Update eligibility trace if KC output provided
        if kc_output is not None:
            if delta.ndim == 1:
                # If delta is 1D, treat it as MBON output and compute proper outer product
                delta_for_trace = delta
            else:
                # If delta is 2D weight matrix, use its mean along KC dimension
                delta_for_trace = np.mean(delta, axis=1)
            
            self.eligibility_trace = (self.trace_decay * self.eligibility_trace + 
                                    np.outer(delta_for_trace, kc_output))
        
        # Apply weight update
        if delta.ndim == 1:
            # If delta is 1D, broadcast it properly
            self.weights += np.outer(delta, np.ones(self.weights.shape[1]))
        else:
            self.weights += delta
        
        # Apply regularization
        if regularize:
            l1_penalty = config.L1_REGULARIZATION * np.sign(self.weights)
            l2_penalty = config.L2_REGULARIZATION * self.weights
            self.weights -= (l1_penalty + l2_penalty)
        
        # Maintain weight properties
        self.maintain_weights()

    def maintain_weights(self):
        """
        Maintain weight properties: sparsity, bounds, and normalization.
        """
        # Clip extreme weights
        self.weights = clip_weights(
            self.weights, 
            config.WEIGHT_CLIP_MIN, 
            config.WEIGHT_CLIP_MAX
        )
        
        # Maintain target sparsity
        self.weights = maintain_sparsity(
            self.weights, 
            self.original_sparsity, 
            method='magnitude'
        )
        
        # Normalize weights per output neuron (row-wise)
        self.weights = normalize_weights(
            self.weights, 
            method=config.WEIGHT_NORMALIZATION_METHOD, 
            axis=1
        )
        
        # Update statistics
        self.update_weight_stats()

    def prune_and_grow(self):
        """
        Enhanced pruning and growing with better heuristics.
        """
        # Prune based on both magnitude and eligibility trace
        magnitude_mask = np.abs(self.weights) < config.PRUNE_THRESHOLD
        trace_mask = np.abs(self.eligibility_trace) < (config.PRUNE_THRESHOLD * 0.1)
        prune_mask = magnitude_mask & trace_mask
        
        pruned_positions = np.where(prune_mask)
        self.weights[prune_mask] = 0
        
        # Grow new connections with better initialization
        num_to_grow = len(pruned_positions[0])
        if num_to_grow > 0:
            # Use Xavier initialization for new weights
            fan_in = config.NUM_KCS
            fan_out = config.NUM_MBONS
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            
            rows = np.random.randint(0, config.NUM_MBONS, size=num_to_grow)
            cols = np.random.randint(0, config.NUM_KCS, size=num_to_grow)
            new_weights = np.random.uniform(-limit, limit, size=num_to_grow)
            
            # Ensure we don't overwrite existing connections
            mask = self.weights[rows, cols] == 0
            self.weights[rows[mask], cols[mask]] = new_weights[mask]
        
        # Reset eligibility trace for pruned connections
        self.eligibility_trace[prune_mask] = 0
        
        # Maintain overall weight properties
        self.maintain_weights()

    def update_weight_stats(self):
        """Update weight statistics for monitoring."""
        non_zero_weights = self.weights[self.weights != 0]
        if len(non_zero_weights) > 0:
            self.weight_stats['mean'] = np.mean(non_zero_weights)
            self.weight_stats['std'] = np.std(non_zero_weights)
        else:
            self.weight_stats['mean'] = 0.0
            self.weight_stats['std'] = 0.0
        
        total_weights = self.weights.size
        non_zero_count = np.count_nonzero(self.weights)
        self.weight_stats['sparsity'] = non_zero_count / total_weights

    def get_weight_stats(self):
        """Get current weight statistics."""
        return self.weight_stats.copy()
    
    def get_regularization_loss(self):
        """Calculate regularization loss for monitoring."""
        return apply_weight_regularization(
            self.weights, 
            config.L1_REGULARIZATION, 
            config.L2_REGULARIZATION
        )
