"""
The Brain orchestrator, connecting all the layers of the model.
"""
from layers.kenyon_cell_layer import KenyonCellLayer
from layers.mbon_layer import MBONLayer
from layers.decoder import Decoder
import config
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.utils as nn_utils
import os

class Brain:
    def __init__(self, workspace=None):
        self.kc_layer = KenyonCellLayer()
        self.mbon_layer = MBONLayer()
        self.decoder = Decoder()
        self.workspace = workspace

        # Setup PyTorch components for the decoder with weight decay
        self.decoder_optimizer = optim.Adam(
            self.decoder.parameters(), 
            lr=config.LEARNING_RATE,
            weight_decay=config.DECODER_WEIGHT_DECAY
        )
        self.loss_function = nn.MSELoss()
        
        # Weight management tracking
        self.weight_history = {'kc': [], 'mbon': [], 'decoder': []}
        self.best_loss = float('inf')
        self.epoch_count = 0

    def forward(self, inputs):
        """
        Performs a forward pass through the bio-inspired layers.
        """
        kc_output = self.kc_layer.activate(inputs)
        mbon_output = self.mbon_layer.get_output(kc_output)
        return mbon_output, kc_output

    def train_decoder(self, mbon_output, target_frame):
        """
        Trains the decoder using backpropagation with gradient clipping.
        """
        self.decoder.train()
        self.decoder_optimizer.zero_grad()
        
        # Convert numpy arrays to torch tensors
        mbon_tensor = torch.from_numpy(mbon_output).float().unsqueeze(0) # Add batch dim
        target_tensor = torch.from_numpy(target_frame).float().permute(2, 0, 1).unsqueeze(0) # HWC to CHW and add batch dim

        # Get the reconstructed frame from the decoder
        reconstructed_frame = self.decoder(mbon_tensor)
        
        # Calculate loss and perform backpropagation
        loss = self.loss_function(reconstructed_frame, target_tensor)
        loss.backward()
        
        # Apply gradient clipping
        nn_utils.clip_grad_norm_(self.decoder.parameters(), config.GRADIENT_CLIP_NORM)
        
        self.decoder_optimizer.step()
        
        # Return the frame and loss for visualization/logging
        reconstructed_frame_np = reconstructed_frame.squeeze(0).permute(1, 2, 0).detach().numpy() # CHW to HWC
        return reconstructed_frame_np, loss.item()


    def ephemeral_plasticity_update(self, kc_output, error):
        """
        Enhanced ephemeral plasticity with improved weight updates.
        """
        # Calculate reward signal with better scaling
        reward_signal = np.exp(-error)  # Exponential decay for better gradient
        
        if self.workspace and reward_signal > 0.5: 
            self.workspace.deposit_fragment(kc_output)

        # Convert kc_output to numpy if it's a tensor
        if isinstance(kc_output, torch.Tensor):
            kc_output = kc_output.numpy()

        # Enhanced bio-inspired update for the MBON layer
        mbon_output_np = self.mbon_layer.get_output(kc_output)
        
        # Use Hebbian-like learning with normalization
        learning_rate = config.LEARNING_RATE * reward_signal
        delta = learning_rate * np.outer(mbon_output_np, kc_output)
        
        # Apply the update with regularization
        self.mbon_layer.update_weights(delta, kc_output, regularize=True)

    def dream(self):
        """
        Performs a dream phase by assembling a novel idea from the workspace.
        """
        if not self.workspace:
            return

        assembled_dream = self.workspace.sample_and_assemble()
        
        if assembled_dream is not None:
            error = 0.1 # Assume low error to reinforce the pattern
            self.ephemeral_plasticity_update(assembled_dream, error)

    def structural_plasticity_update(self):
        """
        Enhanced structural plasticity with weight maintenance.
        """
        # Perform structural updates
        self.mbon_layer.prune_and_grow()
        
        # Maintain KC layer weights periodically
        self.kc_layer.maintain_weights()
        
        # Update weight statistics
        self.update_weight_statistics()

    def maintain_all_weights(self):
        """
        Comprehensive weight maintenance across all layers.
        """
        self.kc_layer.maintain_weights()
        self.mbon_layer.maintain_weights()
        
        # Update tracking
        self.update_weight_statistics()

    def update_weight_statistics(self):
        """
        Update weight statistics for all layers.
        """
        kc_stats = self.kc_layer.get_weight_stats()
        mbon_stats = self.mbon_layer.get_weight_stats()
        
        # Get decoder weight statistics
        decoder_weights = []
        for param in self.decoder.parameters():
            decoder_weights.append(param.data.numpy().flatten())
        
        if decoder_weights:
            decoder_flat = np.concatenate(decoder_weights)
            decoder_stats = {
                'mean': np.mean(decoder_flat),
                'std': np.std(decoder_flat),
                'sparsity': np.count_nonzero(decoder_flat) / len(decoder_flat)
            }
        else:
            decoder_stats = {'mean': 0.0, 'std': 0.0, 'sparsity': 0.0}
        
        # Store in history
        self.weight_history['kc'].append(kc_stats)
        self.weight_history['mbon'].append(mbon_stats)
        self.weight_history['decoder'].append(decoder_stats)
        
        # Keep only recent history (last 100 epochs)
        for key in self.weight_history:
            if len(self.weight_history[key]) > 100:
                self.weight_history[key] = self.weight_history[key][-100:]

    def get_weight_summary(self):
        """
        Get comprehensive weight summary for monitoring.
        """
        summary = {
            'kc': self.kc_layer.get_weight_stats(),
            'mbon': self.mbon_layer.get_weight_stats(),
            'regularization_loss': self.mbon_layer.get_regularization_loss()
        }
        
        # Add decoder statistics
        decoder_weights = []
        for param in self.decoder.parameters():
            decoder_weights.append(param.data.numpy().flatten())
        
        if decoder_weights:
            decoder_flat = np.concatenate(decoder_weights)
            summary['decoder'] = {
                'mean': np.mean(decoder_flat),
                'std': np.std(decoder_flat),
                'max': np.max(np.abs(decoder_flat)),
                'sparsity': np.count_nonzero(decoder_flat) / len(decoder_flat)
            }
        
        return summary

    def save_checkpoint(self, filepath, epoch, loss):
        """
        Save model checkpoint with all weights and statistics.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'kc_weights': self.kc_layer.weights,
            'mbon_weights': self.mbon_layer.weights,
            'mbon_eligibility_trace': self.mbon_layer.eligibility_trace,
            'decoder_state_dict': self.decoder.state_dict(),
            'decoder_optimizer_state_dict': self.decoder_optimizer.state_dict(),
            'weight_history': self.weight_history,
            'best_loss': self.best_loss
        }
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath):
        """
        Load model checkpoint and restore all weights.
        """
        if not os.path.exists(filepath):
            print(f"Checkpoint file {filepath} not found")
            return False
        
        try:
            checkpoint = torch.load(filepath, weights_only=False)
            
            # Restore weights
            self.kc_layer.weights = checkpoint['kc_weights']
            self.mbon_layer.weights = checkpoint['mbon_weights']
            self.mbon_layer.eligibility_trace = checkpoint['mbon_eligibility_trace']
            
            # Restore PyTorch components
            self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
            self.decoder_optimizer.load_state_dict(checkpoint['decoder_optimizer_state_dict'])
            
            # Restore tracking data
            self.weight_history = checkpoint.get('weight_history', {'kc': [], 'mbon': [], 'decoder': []})
            self.best_loss = checkpoint.get('best_loss', float('inf'))
            self.epoch_count = checkpoint['epoch']
            
            print(f"Checkpoint loaded from {filepath}, epoch {self.epoch_count}")
            return True
        except (RuntimeError, KeyError) as e:
            print(f"Could not load checkpoint from {filepath} due to an error (likely an architecture mismatch).")
            print(f"Error details: {e}")
            print("Starting training from scratch.")
            return False

    def update_epoch(self, epoch, loss):
        """
        Update epoch tracking and handle checkpointing.
        """
        self.epoch_count = epoch
        
        # Check if this is the best model
        if loss < self.best_loss:
            self.best_loss = loss
            if config.SAVE_BEST_MODEL:
                best_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
                self.save_checkpoint(best_path, epoch, loss)
        
        # Regular checkpointing
        if epoch % config.CHECKPOINT_INTERVAL == 0:
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pt')
            self.save_checkpoint(checkpoint_path, epoch, loss)
        
        # Weight maintenance
        if epoch % config.SPARSITY_MAINTENANCE_INTERVAL == 0:
            self.maintain_all_weights()
