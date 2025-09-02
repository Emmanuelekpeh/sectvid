"""
Comprehensive test suite for AI Mushroom Body Video Generator components.
"""
import unittest
import numpy as np
import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from brain import Brain
from layers.kenyon_cell_layer import KenyonCellLayer
from layers.mbon_layer import MBONLayer
from layers.decoder import Decoder, EnhancedDecoder
from data_generator import EnhancedDataGenerator, get_generator
from workspace import DreamWorkspace
from parasite import Parasite
from evaluation import ModelEvaluator, VideoQualityMetrics
from utils import create_sparse_matrix, maintain_sparsity, normalize_weights

class TestKenyonCellLayer(unittest.TestCase):
    """Test Kenyon Cell layer functionality."""
    
    def setUp(self):
        self.kc_layer = KenyonCellLayer()
        self.test_inputs = [
            np.random.rand(config.VIDEO_DIM),
            np.random.rand(config.AUDIO_DIM),
            np.random.rand(config.TEXT_DIM)
        ]
    
    def test_initialization(self):
        """Test KC layer initialization."""
        self.assertEqual(self.kc_layer.weights.shape, (config.NUM_KCS, config.INPUT_DIM))
        self.assertAlmostEqual(self.kc_layer.original_sparsity, config.KC_SPARSITY)
        self.assertIn('sparsity', self.kc_layer.weight_stats)
    
    def test_activation(self):
        """Test KC activation function."""
        output = self.kc_layer.activate(self.test_inputs)
        
        # Check output shape
        self.assertEqual(output.shape, (config.NUM_KCS,))
        
        # Check output is binary
        self.assertTrue(np.all((output == 0) | (output == 1)))
        
        # Check sparsity is reasonable
        sparsity = np.mean(output)
        self.assertGreater(sparsity, 0.01)  # Not too sparse
        self.assertLess(sparsity, 0.5)      # Not too dense
    
    def test_adaptive_threshold(self):
        """Test adaptive thresholding."""
        output1 = self.kc_layer.activate(self.test_inputs, adaptive_threshold=True)
        output2 = self.kc_layer.activate(self.test_inputs, adaptive_threshold=False)
        
        # Outputs should be different with different thresholding
        self.assertFalse(np.array_equal(output1, output2))
        
        # Check that statistics are updated
        self.assertIn('threshold_used', self.kc_layer.last_activation_stats)
        self.assertIn('sparsity_achieved', self.kc_layer.last_activation_stats)
    
    def test_weight_maintenance(self):
        """Test weight maintenance functionality."""
        original_sparsity = np.count_nonzero(self.kc_layer.weights) / self.kc_layer.weights.size
        
        # Add some noise to weights
        self.kc_layer.weights += np.random.normal(0, 0.1, self.kc_layer.weights.shape)
        
        # Maintain weights
        self.kc_layer.maintain_weights()
        
        # Check sparsity is maintained
        new_sparsity = np.count_nonzero(self.kc_layer.weights) / self.kc_layer.weights.size
        self.assertAlmostEqual(new_sparsity, original_sparsity, delta=0.05)
        
        # Check weights are within bounds
        self.assertTrue(np.all(self.kc_layer.weights >= config.WEIGHT_CLIP_MIN))
        self.assertTrue(np.all(self.kc_layer.weights <= config.WEIGHT_CLIP_MAX))

class TestMBONLayer(unittest.TestCase):
    """Test MBON layer functionality."""
    
    def setUp(self):
        self.mbon_layer = MBONLayer()
        self.test_kc_output = np.random.rand(config.NUM_KCS)
    
    def test_initialization(self):
        """Test MBON layer initialization."""
        self.assertEqual(self.mbon_layer.weights.shape, (config.NUM_MBONS, config.NUM_KCS))
        self.assertEqual(self.mbon_layer.eligibility_trace.shape, (config.NUM_MBONS, config.NUM_KCS))
        self.assertAlmostEqual(self.mbon_layer.original_sparsity, config.MBON_SPARSITY)
    
    def test_output_generation(self):
        """Test MBON output generation."""
        output = self.mbon_layer.get_output(self.test_kc_output)
        
        # Check output shape
        self.assertEqual(output.shape, (config.NUM_MBONS,))
        
        # Check output is reasonable
        self.assertFalse(np.all(output == 0))  # Not all zeros
        self.assertTrue(np.all(np.isfinite(output)))  # No NaN or inf
    
    def test_weight_updates(self):
        """Test weight update functionality."""
        original_weights = self.mbon_layer.weights.copy()
        delta = np.random.normal(0, 0.01, (config.NUM_MBONS, config.NUM_KCS))
        
        self.mbon_layer.update_weights(delta, self.test_kc_output)
        
        # Weights should have changed
        self.assertFalse(np.array_equal(original_weights, self.mbon_layer.weights))
        
        # Eligibility trace should be updated
        self.assertFalse(np.all(self.mbon_layer.eligibility_trace == 0))
    
    def test_pruning_and_growing(self):
        """Test structural plasticity."""
        original_nonzero = np.count_nonzero(self.mbon_layer.weights)
        
        # Set some weights to very small values
        small_indices = np.random.choice(self.mbon_layer.weights.size, 10, replace=False)
        flat_weights = self.mbon_layer.weights.flatten()
        flat_weights[small_indices] = 1e-6
        self.mbon_layer.weights = flat_weights.reshape(self.mbon_layer.weights.shape)
        
        self.mbon_layer.prune_and_grow()
        
        # Check that sparsity is maintained approximately
        new_nonzero = np.count_nonzero(self.mbon_layer.weights)
        self.assertAlmostEqual(new_nonzero / self.mbon_layer.weights.size, 
                              config.MBON_SPARSITY, delta=0.1)

class TestDecoder(unittest.TestCase):
    """Test decoder functionality."""
    
    def setUp(self):
        self.decoder = Decoder()
        self.enhanced_decoder = EnhancedDecoder()
        self.test_mbon_output = torch.randn(1, config.NUM_MBONS)
    
    def test_initialization(self):
        """Test decoder initialization."""
        self.assertEqual(self.decoder.latent_dim, config.NUM_MBONS)
        self.assertEqual(self.enhanced_decoder.latent_dim, config.NUM_MBONS)
    
    def test_forward_pass(self):
        """Test decoder forward pass."""
        output = self.decoder(self.test_mbon_output)
        
        # Check output shape
        expected_shape = (1, 1, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        self.assertEqual(output.shape, expected_shape)
        
        # Check output values are in valid range
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 1))
    
    def test_enhanced_decoder(self):
        """Test enhanced decoder features."""
        output, intermediates = self.enhanced_decoder(self.test_mbon_output, return_intermediates=True)
        
        # Check basic output
        expected_shape = (1, 1, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        self.assertEqual(output.shape, expected_shape)
        
        # Check intermediates
        self.assertIn('temporal_fused', intermediates)
        self.assertIn('final_output', intermediates)
        
        # Test attention maps
        attention_maps = self.enhanced_decoder.get_attention_maps(self.test_mbon_output)
        if attention_maps:
            self.assertIsInstance(attention_maps, dict)

class TestDataGenerator(unittest.TestCase):
    """Test enhanced data generator."""
    
    def setUp(self):
        self.generator = EnhancedDataGenerator()
    
    def test_initialization(self):
        """Test data generator initialization."""
        self.assertEqual(len(self.generator.shape_types), 5)
        self.assertEqual(len(self.generator.movement_patterns), 5)
        self.assertIsNotNone(self.generator.pca_video)
    
    def test_sequence_generation(self):
        """Test sequence generation."""
        sequence = self.generator.generate_sequence('linear')
        
        # Check shape
        expected_shape = (config.SEQUENCE_LENGTH, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        self.assertEqual(sequence.shape, expected_shape)
        
        # Check values are in valid range
        self.assertTrue(np.all(sequence >= 0))
        self.assertTrue(np.all(sequence <= 1))
        
        # Check there's some content
        self.assertGreater(np.sum(sequence), 0)
    
    def test_all_patterns(self):
        """Test all movement patterns."""
        for pattern in self.generator.movement_patterns:
            sequence = self.generator.generate_sequence(pattern)
            
            # Basic checks for all patterns
            self.assertEqual(sequence.shape[0], config.SEQUENCE_LENGTH)
            self.assertGreater(np.sum(sequence), 0)
    
    def test_enhanced_modalities(self):
        """Test enhanced modality generation."""
        frame = np.random.rand(config.FRAME_HEIGHT, config.FRAME_WIDTH)
        modalities = self.generator.get_enhanced_modalities(frame)
        
        # Check structure
        self.assertEqual(len(modalities), 3)  # video, audio, text
        self.assertEqual(len(modalities[0]), config.VIDEO_DIM)
        self.assertEqual(len(modalities[1]), config.AUDIO_DIM)
        self.assertEqual(len(modalities[2]), config.TEXT_DIM)
        
        # Check values are reasonable
        for modality in modalities:
            self.assertTrue(np.all(np.isfinite(modality)))

class TestBrain(unittest.TestCase):
    """Test Brain orchestrator."""
    
    def setUp(self):
        self.workspace = DreamWorkspace()
        self.brain = Brain(workspace=self.workspace)
        self.test_inputs = [
            np.random.rand(config.VIDEO_DIM),
            np.random.rand(config.AUDIO_DIM),
            np.random.rand(config.TEXT_DIM)
        ]
        self.test_frame = np.random.rand(config.FRAME_HEIGHT, config.FRAME_WIDTH)
    
    def test_initialization(self):
        """Test brain initialization."""
        self.assertIsNotNone(self.brain.kc_layer)
        self.assertIsNotNone(self.brain.mbon_layer)
        self.assertIsNotNone(self.brain.decoder)
        self.assertEqual(self.brain.workspace, self.workspace)
    
    def test_forward_pass(self):
        """Test brain forward pass."""
        mbon_output, kc_output = self.brain.forward(self.test_inputs)
        
        # Check outputs
        self.assertEqual(kc_output.shape, (config.NUM_KCS,))
        self.assertEqual(mbon_output.shape, (config.NUM_MBONS,))
        
        # Check outputs are reasonable
        self.assertTrue(np.all((kc_output == 0) | (kc_output == 1)))
        self.assertTrue(np.all(np.isfinite(mbon_output)))
    
    def test_decoder_training(self):
        """Test decoder training."""
        mbon_output, _ = self.brain.forward(self.test_inputs)
        reconstructed_frame, loss = self.brain.train_decoder(mbon_output, self.test_frame)
        
        # Check reconstruction
        expected_shape = (config.FRAME_HEIGHT, config.FRAME_WIDTH)
        self.assertEqual(reconstructed_frame.shape, expected_shape)
        
        # Check loss is reasonable
        self.assertGreater(loss, 0)
        self.assertTrue(np.isfinite(loss))
    
    def test_plasticity_updates(self):
        """Test plasticity updates."""
        mbon_output, kc_output = self.brain.forward(self.test_inputs)
        original_weights = self.brain.mbon_layer.weights.copy()
        
        self.brain.ephemeral_plasticity_update(kc_output, 0.5)
        
        # Weights should have changed
        self.assertFalse(np.array_equal(original_weights, self.brain.mbon_layer.weights))
    
    def test_weight_statistics(self):
        """Test weight statistics collection."""
        stats = self.brain.get_weight_summary()
        
        # Check structure
        self.assertIn('kc', stats)
        self.assertIn('mbon', stats)
        self.assertIn('regularization_loss', stats)
        
        # Check KC stats
        self.assertIn('sparsity', stats['kc'])
        self.assertIn('mean', stats['kc'])
        
        # Check MBON stats
        self.assertIn('sparsity', stats['mbon'])
        self.assertIn('mean', stats['mbon'])

class TestEvaluation(unittest.TestCase):
    """Test evaluation system."""
    
    def setUp(self):
        self.brain = Brain()
        self.data_generator = get_generator()
        self.evaluator = ModelEvaluator(self.brain, self.data_generator)
        self.metrics = VideoQualityMetrics()
    
    def test_video_quality_metrics(self):
        """Test video quality metrics."""
        # Create test images
        img1 = np.random.rand(32, 32)
        img2 = img1 + np.random.normal(0, 0.1, (32, 32))
        img2 = np.clip(img2, 0, 1)
        
        # Test SSIM
        ssim_score = self.metrics.ssim(img1, img2)
        self.assertGreater(ssim_score, 0)
        self.assertLessEqual(ssim_score, 1)
        
        # Test PSNR
        psnr_score = self.metrics.psnr(img1, img2)
        self.assertGreater(psnr_score, 0)
        
        # Test LPIPS approximation
        lpips_score = self.metrics.lpips_approximation(img1, img2)
        self.assertGreaterEqual(lpips_score, 0)
    
    def test_sequence_evaluation(self):
        """Test sequence evaluation."""
        sequence = self.data_generator.generate_sequence('linear')
        results = self.evaluator.evaluate_single_sequence(sequence[:3])  # Short sequence for speed
        
        # Check structure
        self.assertIn('reconstruction_metrics', results)
        self.assertIn('bio_inspired_metrics', results)
        self.assertIn('timing_metrics', results)
        
        # Check reconstruction metrics
        recon_metrics = results['reconstruction_metrics']
        self.assertIn('mse', recon_metrics)
        self.assertIn('ssim_mean', recon_metrics)
        
        # Check bio-inspired metrics
        bio_metrics = results['bio_inspired_metrics']
        self.assertIn('kc_sparsity_mean', bio_metrics)

class TestUtilities(unittest.TestCase):
    """Test utility functions."""
    
    def test_sparse_matrix_creation(self):
        """Test sparse matrix creation."""
        matrix = create_sparse_matrix(100, 50, 0.1, 'xavier', 42)
        
        # Check shape
        self.assertEqual(matrix.shape, (100, 50))
        
        # Check sparsity
        sparsity = np.count_nonzero(matrix) / matrix.size
        self.assertAlmostEqual(sparsity, 0.1, delta=0.05)
    
    def test_sparsity_maintenance(self):
        """Test sparsity maintenance."""
        matrix = np.random.randn(10, 10)
        sparse_matrix = maintain_sparsity(matrix, 0.2)
        
        # Check sparsity
        sparsity = np.count_nonzero(sparse_matrix) / sparse_matrix.size
        self.assertAlmostEqual(sparsity, 0.2, delta=0.1)
    
    def test_weight_normalization(self):
        """Test weight normalization."""
        matrix = np.random.randn(10, 10) * 10  # Large values
        normalized = normalize_weights(matrix, 'l2')
        
        # Check normalization
        norm = np.linalg.norm(normalized)
        self.assertAlmostEqual(norm, 1.0, delta=0.01)

if __name__ == '__main__':
    # Create tests directory if it doesn't exist
    os.makedirs('tests', exist_ok=True)
    
    # Run tests with verbose output
    unittest.main(verbosity=2)
