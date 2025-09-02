"""
Kenyon Cell (KC) Layer for sparse coincidence coding.
"""
import numpy as np
from utils import create_sparse_matrix, maintain_sparsity, normalize_weights, clip_weights
import config

class KenyonCellLayer:
    def __init__(self):
        self.weights = create_sparse_matrix(
            config.NUM_KCS, 
            config.INPUT_DIM, 
            config.KC_SPARSITY,
            init_method=config.WEIGHT_INIT_METHOD,
            seed=config.WEIGHT_INIT_SEED
        )
        self.original_sparsity = config.KC_SPARSITY
        self.weight_stats = {'mean': 0.0, 'std': 0.0, 'sparsity': config.KC_SPARSITY}

    def activate(self, inputs, adaptive_threshold=True):
        """
        Activates the KC layer based on input coincidence with adaptive thresholding.
        """
        concatenated_inputs = np.concatenate(inputs)
        activation = self.weights @ concatenated_inputs
        
        if adaptive_threshold:
            # Adaptive threshold based on activation statistics
            threshold = self._compute_adaptive_threshold(activation)
        else:
            threshold = config.KC_THRESHOLD
        
        sparse_output = (activation > threshold).astype(float)
        
        # Update statistics for monitoring
        self.last_activation_stats = {
            'mean': float(np.mean(activation)),
            'std': float(np.std(activation)),
            'threshold_used': float(threshold),
            'sparsity_achieved': float(np.mean(sparse_output))
        }
        
        return sparse_output
    
    def _compute_adaptive_threshold(self, activation):
        """Compute adaptive threshold to maintain target sparsity."""
        # Sort activations to find threshold that gives target sparsity
        sorted_activations = np.sort(activation)[::-1]  # Descending order
        target_active = int(len(activation) * config.KC_SPARSITY)
        
        if target_active > 0 and target_active < len(sorted_activations):
            # Threshold is the activation value at the target sparsity position
            adaptive_threshold = sorted_activations[target_active - 1]
            
            # Smooth the threshold to prevent oscillations
            if hasattr(self, 'prev_threshold'):
                alpha = 0.9  # Smoothing factor
                adaptive_threshold = alpha * self.prev_threshold + (1 - alpha) * adaptive_threshold
            
            self.prev_threshold = adaptive_threshold
            return adaptive_threshold
        else:
            return config.KC_THRESHOLD
    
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
        
        # Normalize weights per neuron (row-wise)
        self.weights = normalize_weights(
            self.weights, 
            method=config.WEIGHT_NORMALIZATION_METHOD, 
            axis=1
        )
        
        # Update statistics
        self.update_weight_stats()
    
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
