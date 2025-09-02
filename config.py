"""
Configuration settings for the AI Mushroom Body Video Generator.
"""

# Data generation
FRAME_WIDTH = 32
FRAME_HEIGHT = 32
FRAME_CHANNELS = 3  # Add this line for color images
SEQUENCE_LENGTH = 10
NUM_SEQUENCES = 100
SHAPE_SIZE = 5

# Model architecture
VIDEO_DIM = 16
AUDIO_DIM = 16
TEXT_DIM = 16
INPUT_DIM = VIDEO_DIM + AUDIO_DIM + TEXT_DIM

NUM_KCS = 350
KC_SPARSITY = 0.1
KC_THRESHOLD = 0.5

NUM_MBONS = 50
MBON_SPARSITY = 0.2

# Training
LEARNING_RATE = 0.01
EPOCHS = 1000
BATCH_SIZE = 10

# Neuromodulator
INITIAL_REWARD_SIGNAL = 1.0

# Plasticity
STRUCTURAL_PLASTICITY_INTERVAL = 10 # epochs
PRUNE_THRESHOLD = 0.01
GROWTH_PERCENTAGE = 0.05

# Dream/Replay
REPLAY_BUFFER_SIZE = 1000
REPLAY_BATCH_SIZE = 32
REPLAY_INTERVAL = 5 # epochs

# Visualization
VISUALIZATION_INTERVAL = 1 # epochs

# Weight Management
WEIGHT_INIT_METHOD = 'xavier'  # 'xavier', 'he', 'orthogonal', 'uniform'
WEIGHT_INIT_SEED = 42  # For reproducible initialization
L1_REGULARIZATION = 0.001
L2_REGULARIZATION = 0.01
WEIGHT_CLIP_MIN = -2.0
WEIGHT_CLIP_MAX = 2.0
SPARSITY_MAINTENANCE_INTERVAL = 5  # epochs
WEIGHT_NORMALIZATION_METHOD = 'spectral'  # 'l2', 'l1', 'max', 'spectral'

# Gradient Management
GRADIENT_CLIP_NORM = 1.0
DECODER_WEIGHT_DECAY = 0.0001

# Checkpointing
CHECKPOINT_INTERVAL = 20  # epochs
CHECKPOINT_DIR = 'checkpoints'
SAVE_BEST_MODEL = True