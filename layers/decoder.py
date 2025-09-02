"""
Enhanced Convolutional Decoder with attention mechanisms and temporal modeling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import config
import numpy as np

class SpatialAttention(nn.Module):
    """Spatial attention mechanism for decoder."""
    
    def __init__(self, channels):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels // 4, 1)
        self.conv2 = nn.Conv2d(channels // 4, 1, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Generate attention map
        attention = self.conv1(x)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        
        # Apply attention
        return x * attention

class TemporalMemory(nn.Module):
    """Simple temporal memory for sequence modeling."""
    
    def __init__(self, latent_dim, memory_size=5):
        super(TemporalMemory, self).__init__()
        self.memory_size = memory_size
        self.latent_dim = latent_dim
        
        # Memory buffer
        self.register_buffer('memory', torch.zeros(memory_size, latent_dim))
        self.register_buffer('memory_ptr', torch.zeros(1, dtype=torch.long))
        
        # Temporal fusion layers
        self.temporal_fusion = nn.Sequential(
            nn.Linear(latent_dim * (memory_size + 1), latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Tanh()
        )
    
    def forward(self, current_latent):
        batch_size = current_latent.size(0)
        
        # Update memory (only during training or single batch inference)
        if batch_size == 1:
            ptr = self.memory_ptr.item()
            self.memory[ptr] = current_latent.squeeze(0).detach()
            self.memory_ptr[0] = (ptr + 1) % self.memory_size
        
        # Fuse current input with memory
        memory_expanded = self.memory.unsqueeze(0).expand(batch_size, -1, -1)
        current_expanded = current_latent.unsqueeze(1)
        
        # Concatenate current input with memory
        combined = torch.cat([current_expanded, memory_expanded], dim=1)  # (batch, memory_size+1, latent_dim)
        combined_flat = combined.view(batch_size, -1)  # (batch, (memory_size+1)*latent_dim)
        
        # Apply temporal fusion
        fused_latent = self.temporal_fusion(combined_flat)
        
        return fused_latent

class EnhancedDecoder(nn.Module):
    def __init__(self, use_attention=True, use_temporal_memory=True):
        super(EnhancedDecoder, self).__init__()
        self.latent_dim = config.NUM_MBONS
        self.output_channels = config.FRAME_CHANNELS  # Use config for channels
        self.use_attention = use_attention
        self.use_temporal_memory = use_temporal_memory
        
        # Temporal memory
        if use_temporal_memory:
            self.temporal_memory = TemporalMemory(self.latent_dim)
        
        # Enhanced decoder with residual connections
        self.initial_projection = nn.Sequential(
            nn.Linear(self.latent_dim, 128 * 4 * 4),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Decoder blocks with attention
        self.decoder_block1 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Dropout2d(0.1)
        )
        
        if use_attention:
            self.attention1 = SpatialAttention(128)
        
        self.decoder_block2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Dropout2d(0.1)
        )
        
        if use_attention:
            self.attention2 = SpatialAttention(64)
        
        self.decoder_block3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True)
        )
        
        if use_attention:
            self.attention3 = SpatialAttention(32)
        
        # Final output layer - adjusted for 32x32 output
        self.final_conv = nn.ConvTranspose2d(32, self.output_channels, 3, 1, 1, bias=False)
        self.output_activation = nn.Sigmoid()
        
        # Skip connection for global structure preservation
        self.global_skip = nn.Sequential(
            nn.Linear(self.latent_dim, config.FRAME_HEIGHT * config.FRAME_WIDTH * self.output_channels),
            nn.Sigmoid()
        )

    def forward(self, mbon_output, return_intermediates=False):
        """
        Enhanced decoding with attention and temporal modeling.
        """
        batch_size = mbon_output.size(0)
        intermediates = {}
        
        # Apply temporal memory if enabled
        if self.use_temporal_memory:
            mbon_output = self.temporal_memory(mbon_output)
            intermediates['temporal_fused'] = mbon_output
        
        # Initial projection to spatial representation
        x = self.initial_projection(mbon_output)
        x = x.view(batch_size, 128, 4, 4)
        intermediates['initial_spatial'] = x
        
        # Decoder block 1 (4x4 -> 8x8)
        x = self.decoder_block1(x)
        if self.use_attention:
            x = self.attention1(x)
        intermediates['block1'] = x
        
        # Decoder block 2 (8x8 -> 16x16)
        x = self.decoder_block2(x)
        if self.use_attention:
            x = self.attention2(x)
        intermediates['block2'] = x
        
        # Decoder block 3 (16x16 -> 32x32)
        x = self.decoder_block3(x)
        if self.use_attention:
            x = self.attention3(x)
        intermediates['block3'] = x
        
        # Final output
        x = self.final_conv(x)
        
        # Global skip connection for structure preservation
        global_structure = self.global_skip(mbon_output)
        global_structure = global_structure.view(batch_size, self.output_channels, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        
        # Ensure tensors have matching dimensions for skip connection
        if x.shape != global_structure.shape:
            # Resize global structure to match x if needed
            global_structure = F.interpolate(global_structure, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        # Combine local details with global structure
        alpha = 0.8  # Weight for local vs global information
        x = alpha * x + (1 - alpha) * global_structure
        
        output = self.output_activation(x)
        intermediates['final_output'] = output
        
        if return_intermediates:
            return output, intermediates
        return output
    
    def get_attention_maps(self, mbon_output):
        """Get attention maps for visualization."""
        if not self.use_attention:
            return None
        
        attention_maps = {}
        batch_size = mbon_output.size(0)
        
        # Apply temporal memory if enabled
        if self.use_temporal_memory:
            mbon_output = self.temporal_memory(mbon_output)
        
        # Forward pass to collect attention maps
        x = self.initial_projection(mbon_output)
        x = x.view(batch_size, 128, 4, 4)
        
        # Block 1
        x = self.decoder_block1(x)
        if hasattr(self, 'attention1'):
            attention1 = self.attention1.conv2(F.relu(self.attention1.conv1(x)))
            attention_maps['attention1'] = torch.sigmoid(attention1)
            x = self.attention1(x)
        
        # Block 2
        x = self.decoder_block2(x)
        if hasattr(self, 'attention2'):
            attention2 = self.attention2.conv2(F.relu(self.attention2.conv1(x)))
            attention_maps['attention2'] = torch.sigmoid(attention2)
            x = self.attention2(x)
        
        # Block 3
        x = self.decoder_block3(x)
        if hasattr(self, 'attention3'):
            attention3 = self.attention3.conv2(F.relu(self.attention3.conv1(x)))
            attention_maps['attention3'] = torch.sigmoid(attention3)
        
        return attention_maps

# Backward compatibility
class Decoder(EnhancedDecoder):
    def __init__(self):
        super(Decoder, self).__init__(use_attention=True, use_temporal_memory=True)
    
    def forward(self, mbon_output):
        """Maintain backward compatibility."""
        return super().forward(mbon_output, return_intermediates=False)
