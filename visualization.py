"""
Visualization tools for the model's output.
"""
import matplotlib.pyplot as plt
import numpy as np

class RealtimeVisualizer:
    def __init__(self, title="Agent View", window_position=None):
        self.fig, self.axes = plt.subplots(3, 3, figsize=(15, 12))
        self.fig.suptitle(title)
        plt.ion()
        
        # Position the window if specified
        if window_position is not None:
            mngr = self.fig.canvas.manager
            if hasattr(mngr, 'window'):
                if hasattr(mngr.window, 'wm_geometry'):
                    mngr.window.wm_geometry(window_position)
                elif hasattr(mngr, 'window') and hasattr(mngr.window, 'setGeometry'):
                    # For Qt backend
                    x, y = window_position
                    mngr.window.setGeometry(x, y, 1200, 900)
        
        # Top row: Original task visualization
        self.axes[0, 0].set_title("Original Frame")
        self.axes[0, 1].set_title("Reconstructed Frame")
        self.axes[0, 2].set_title("Error Map")
        
        # Middle row: Neural activity
        self.axes[1, 0].set_title("KC Activation")
        self.axes[1, 1].set_title("MBON Weights")
        self.axes[1, 2].set_title("Decoder Weights")
        
        # Bottom row: Weight statistics
        self.axes[2, 0].set_title("Weight Distributions")
        self.axes[2, 1].set_title("Sparsity Levels")
        self.axes[2, 2].set_title("Weight Evolution")
        
        plt.tight_layout()
        plt.show()
        
        # Initialize weight tracking
        self.weight_evolution = {'kc': [], 'mbon': [], 'decoder': []}
        self.sparsity_evolution = {'kc': [], 'mbon': [], 'decoder': []}

class DualAgentVisualizer:
    """Combined visualizer showing both agents side by side."""
    
    def __init__(self):
        self.fig, self.axes = plt.subplots(3, 6, figsize=(24, 12))
        self.fig.suptitle("Dual Agent Comparison: Hero (Left) vs Target (Right)")
        plt.ion()
        
        # Hero Agent (Left columns 0-2)
        self.axes[0, 0].set_title("Hero: Original")
        self.axes[0, 1].set_title("Hero: Reconstructed")  
        self.axes[0, 2].set_title("Hero: Error")
        self.axes[1, 0].set_title("Hero: KC Activation")
        self.axes[1, 1].set_title("Hero: MBON Weights")
        self.axes[1, 2].set_title("Hero: Decoder Weights")
        self.axes[2, 0].set_title("Hero: Weight Dist")
        self.axes[2, 1].set_title("Hero: Sparsity")
        self.axes[2, 2].set_title("Hero: Evolution")
        
        # Target Agent (Right columns 3-5)
        self.axes[0, 3].set_title("Target: Original")
        self.axes[0, 4].set_title("Target: Reconstructed")
        self.axes[0, 5].set_title("Target: Error")
        self.axes[1, 3].set_title("Target: KC Activation")
        self.axes[1, 4].set_title("Target: MBON Weights")
        self.axes[1, 5].set_title("Target: Decoder Weights")
        self.axes[2, 3].set_title("Target: Weight Dist")
        self.axes[2, 4].set_title("Target: Sparsity")
        self.axes[2, 5].set_title("Target: Evolution")
        
        plt.tight_layout()
        plt.show()
        
        # Initialize weight tracking for both agents
        self.hero_weight_evolution = {'kc': [], 'mbon': [], 'decoder': []}
        self.target_weight_evolution = {'kc': [], 'mbon': [], 'decoder': []}
    
    def update_both(self, hero_data, target_data):
        """Update visualization for both agents simultaneously."""
        # Clear all axes
        for ax_row in self.axes:
            for ax in ax_row:
                ax.cla()
        
        # Reset titles
        self._reset_titles()
        
        # Update hero agent (left side)
        self._update_agent(hero_data, 0, "hero")
        
        # Update target agent (right side) 
        self._update_agent(target_data, 3, "target")
        
        plt.draw()
        plt.pause(0.1)
    
    def _reset_titles(self):
        """Reset all subplot titles."""
        titles = [
            ["Hero: Original", "Hero: Reconstructed", "Hero: Error", 
             "Target: Original", "Target: Reconstructed", "Target: Error"],
            ["Hero: KC Activation", "Hero: MBON Weights", "Hero: Decoder Weights",
             "Target: KC Activation", "Target: MBON Weights", "Target: Decoder Weights"],
            ["Hero: Weight Dist", "Hero: Sparsity", "Hero: Evolution",
             "Target: Weight Dist", "Target: Sparsity", "Target: Evolution"]
        ]
        
        for i, row in enumerate(titles):
            for j, title in enumerate(row):
                self.axes[i, j].set_title(title)
    
    def _update_agent(self, agent_data, col_offset, agent_name):
        """Update visualization for one agent."""
        original, reconstructed, kc_output, mbon_weights, decoder_weights, weight_stats = agent_data
        
        # Top row: Task visualization
        # For RGB, calculate error as mean across channels for heatmap visualization
        error_map = np.mean(np.abs(original - reconstructed), axis=2)
        
        self.axes[0, col_offset].imshow(original) # No cmap needed for RGB
        self.axes[0, col_offset + 1].imshow(reconstructed) # No cmap needed for RGB
        self.axes[0, col_offset + 2].imshow(error_map, cmap='hot')
        
        # Middle row: Neural activity
        self.axes[1, col_offset].imshow(kc_output.reshape(10, -1), cmap='binary', aspect='auto')
        self.axes[1, col_offset + 1].imshow(mbon_weights, cmap='viridis', aspect='auto')
        
        # Decoder weights visualization
        if decoder_weights.ndim == 4:
            # decoder_weights shape is (out_channels, in_channels, H, W)
            # We visualize the filters for the first output channel (e.g., 'Red')
            w = decoder_weights[0, :, :, :] # Shape: (in_channels, H, W) -> (32, 3, 3)
            n = int(np.ceil(np.sqrt(w.shape[0])))
            grid = np.zeros((n * w.shape[1], n * w.shape[2]))
            for i, d in enumerate(w):
                r, c = i // n, i % n
                row_slice = slice(r*w.shape[1], (r+1)*w.shape[1])
                col_slice = slice(c*w.shape[2], (c+1)*w.shape[2])
                if row_slice.stop <= grid.shape[0] and col_slice.stop <= grid.shape[1]:
                    grid[row_slice, col_slice] = d
            self.axes[1, col_offset + 2].imshow(grid, cmap='viridis', aspect='auto')
        else:
            self.axes[1, col_offset + 2].imshow(decoder_weights, cmap='viridis', aspect='auto')
        
        # Bottom row: Weight statistics
        if weight_stats is not None:
            self._update_dual_weight_statistics(weight_stats, col_offset, agent_name)
    
    def _update_dual_weight_statistics(self, weight_stats, col_offset, agent_name):
        """Update weight statistics for one agent."""
        # Select the correct weight evolution storage
        if agent_name == "hero":
            weight_evolution = self.hero_weight_evolution
        else:
            weight_evolution = self.target_weight_evolution
        
        # Update tracking
        for layer in ['kc', 'mbon', 'decoder']:
            if layer in weight_stats:
                stats = weight_stats[layer]
                if isinstance(stats, dict) and 'mean' in stats:
                    weight_evolution[layer].append(stats['mean'])
        
        # Keep only recent history
        max_history = 50
        for layer in weight_evolution:
            if len(weight_evolution[layer]) > max_history:
                weight_evolution[layer] = weight_evolution[layer][-max_history:]
        
        # Plot weight distributions
        try:
            kc_weights = weight_stats.get('kc', {}).get('mean', 0)
            mbon_weights = weight_stats.get('mbon', {}).get('mean', 0)
            decoder_weights = weight_stats.get('decoder', {}).get('mean', 0)
            
            layers = ['KC', 'MBON', 'Dec']
            means = [kc_weights, mbon_weights, decoder_weights]
            colors = ['blue', 'green', 'red']
            
            self.axes[2, col_offset].bar(layers, means, color=colors, alpha=0.7)
            self.axes[2, col_offset].set_ylabel('Mean Weight')
            
        except Exception:
            self.axes[2, col_offset].text(0.5, 0.5, 'Stats Error', 
                                        transform=self.axes[2, col_offset].transAxes)
        
        # Plot sparsity levels
        try:
            kc_sparsity = weight_stats.get('kc', {}).get('sparsity', 0)
            mbon_sparsity = weight_stats.get('mbon', {}).get('sparsity', 0)
            decoder_sparsity = weight_stats.get('decoder', {}).get('sparsity', 0)
            
            sparsities = [kc_sparsity, mbon_sparsity, decoder_sparsity]
            
            self.axes[2, col_offset + 1].bar(layers, sparsities, color=colors, alpha=0.7)
            self.axes[2, col_offset + 1].set_ylabel('Sparsity')
            self.axes[2, col_offset + 1].set_ylim([0, 1])
            
        except Exception:
            self.axes[2, col_offset + 1].text(0.5, 0.5, 'Sparsity Error', 
                                            transform=self.axes[2, col_offset + 1].transAxes)
        
        # Plot weight evolution
        try:
            for layer, color in zip(['kc', 'mbon', 'decoder'], colors):
                if weight_evolution[layer]:
                    self.axes[2, col_offset + 2].plot(weight_evolution[layer], 
                                                    color=color, label=layer.upper(), alpha=0.7)
            
            self.axes[2, col_offset + 2].set_ylabel('Mean Weight')
            self.axes[2, col_offset + 2].set_xlabel('Time Steps')
            self.axes[2, col_offset + 2].legend(fontsize=8)
            
        except Exception:
            self.axes[2, col_offset + 2].text(0.5, 0.5, 'Evolution Error', 
                                            transform=self.axes[2, col_offset + 2].transAxes)

    def update(self, original, reconstructed, kc_output, mbon_weights, decoder_weights, 
               weight_stats=None):
        """
        Updates the plots with new data including weight statistics.
        """
        # Clear previous images to prevent memory leaks
        for ax_row in self.axes:
            for ax in ax_row:
                ax.cla()

        # Reset titles
        self.axes[0, 0].set_title("Original Frame")
        self.axes[0, 1].set_title("Reconstructed Frame")
        self.axes[0, 2].set_title("Error Map")
        self.axes[1, 0].set_title("KC Activation")
        self.axes[1, 1].set_title("MBON Weights")
        self.axes[1, 2].set_title("Decoder Weights")
        self.axes[2, 0].set_title("Weight Distributions")
        self.axes[2, 1].set_title("Sparsity Levels")
        self.axes[2, 2].set_title("Weight Evolution")

        # Top row: Task visualization
        error_map = np.mean(np.abs(original - reconstructed), axis=2)
        
        self.axes[0, 0].imshow(original)
        self.axes[0, 1].imshow(reconstructed)
        self.axes[0, 2].imshow(error_map, cmap='hot')
        
        # Middle row: Neural activity
        self.axes[1, 0].imshow(kc_output.reshape(10, -1), cmap='binary', aspect='auto')
        self.axes[1, 1].imshow(mbon_weights, cmap='viridis', aspect='auto')
        
        # Reshape the 4D decoder weights into a 2D grid for visualization
        if decoder_weights.ndim == 4:
            # We visualize the filters for the first output channel
            w = decoder_weights[0, :, :, :]
            n = int(np.ceil(np.sqrt(w.shape[0])))
            grid = np.zeros((n * w.shape[1], n * w.shape[2]))
            for i, d in enumerate(w):
                r, c = i // n, i % n
                row_slice = slice(r*w.shape[1], (r+1)*w.shape[1])
                col_slice = slice(c*w.shape[2], (c+1)*w.shape[2])
                if row_slice.stop <= grid.shape[0] and col_slice.stop <= grid.shape[1]:
                    grid[row_slice, col_slice] = d
            self.axes[1, 2].imshow(grid, cmap='viridis', aspect='auto')
        else:
            self.axes[1, 2].imshow(decoder_weights, cmap='viridis', aspect='auto')
        
        # Bottom row: Weight statistics
        if weight_stats is not None:
            self._update_weight_statistics(weight_stats)
        
        plt.draw()
        plt.pause(0.1) # Increased pause for stability
    
    def _update_weight_statistics(self, weight_stats):
        """
        Update the weight statistics visualization.
        """
        # Update tracking
        for layer in ['kc', 'mbon', 'decoder']:
            if layer in weight_stats:
                stats = weight_stats[layer]
                if isinstance(stats, dict) and 'mean' in stats:
                    self.weight_evolution[layer].append(stats['mean'])
                    self.sparsity_evolution[layer].append(stats.get('sparsity', 0.0))
        
        # Keep only recent history
        max_history = 100
        for layer in self.weight_evolution:
            if len(self.weight_evolution[layer]) > max_history:
                self.weight_evolution[layer] = self.weight_evolution[layer][-max_history:]
                self.sparsity_evolution[layer] = self.sparsity_evolution[layer][-max_history:]
        
        # Plot weight distributions
        try:
            kc_weights = weight_stats.get('kc', {}).get('mean', 0)
            mbon_weights = weight_stats.get('mbon', {}).get('mean', 0)
            decoder_weights = weight_stats.get('decoder', {}).get('mean', 0)
            
            layers = ['KC', 'MBON', 'Decoder']
            means = [kc_weights, mbon_weights, decoder_weights]
            colors = ['blue', 'green', 'red']
            
            self.axes[2, 0].bar(layers, means, color=colors, alpha=0.7)
            self.axes[2, 0].set_ylabel('Mean Weight')
            
        except Exception as e:
            self.axes[2, 0].text(0.5, 0.5, f'Error: {str(e)}', transform=self.axes[2, 0].transAxes)
        
        # Plot sparsity levels
        try:
            kc_sparsity = weight_stats.get('kc', {}).get('sparsity', 0)
            mbon_sparsity = weight_stats.get('mbon', {}).get('sparsity', 0)
            decoder_sparsity = weight_stats.get('decoder', {}).get('sparsity', 0)
            
            sparsities = [kc_sparsity, mbon_sparsity, decoder_sparsity]
            
            self.axes[2, 1].bar(layers, sparsities, color=colors, alpha=0.7)
            self.axes[2, 1].set_ylabel('Sparsity Level')
            self.axes[2, 1].set_ylim([0, 1])
            
        except Exception as e:
            self.axes[2, 1].text(0.5, 0.5, f'Error: {str(e)}', transform=self.axes[2, 1].transAxes)
        
        # Plot weight evolution
        try:
            for layer, color in zip(['kc', 'mbon', 'decoder'], colors):
                if self.weight_evolution[layer]:
                    self.axes[2, 2].plot(self.weight_evolution[layer], 
                                       color=color, label=layer.upper(), alpha=0.7)
            
            self.axes[2, 2].set_ylabel('Mean Weight')
            self.axes[2, 2].set_xlabel('Time Steps')
            self.axes[2, 2].legend()
            
        except Exception as e:
            self.axes[2, 2].text(0.5, 0.5, f'Error: {str(e)}', transform=self.axes[2, 2].transAxes)
