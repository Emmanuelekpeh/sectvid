"""
Comprehensive evaluation and benchmarking system for the AI Mushroom Body Video Generator.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import cv2
import time
from typing import Dict, List, Tuple, Optional
import config

class VideoQualityMetrics:
    """Comprehensive video quality evaluation metrics."""
    
    @staticmethod
    def ssim(img1: np.ndarray, img2: np.ndarray, window_size: int = 11) -> float:
        """Compute Structural Similarity Index (SSIM) between two images."""
        # Constants for SSIM calculation
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        
        # Convert to float
        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)
        
        # Compute means
        mu1 = cv2.GaussianBlur(img1, (window_size, window_size), 1.5)
        mu2 = cv2.GaussianBlur(img2, (window_size, window_size), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Compute variances and covariance
        sigma1_sq = cv2.GaussianBlur(img1 ** 2, (window_size, window_size), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 ** 2, (window_size, window_size), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, (window_size, window_size), 1.5) - mu1_mu2
        
        # Compute SSIM
        numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        
        ssim_map = numerator / denominator
        return float(np.mean(ssim_map))
    
    @staticmethod
    def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute Peak Signal-to-Noise Ratio (PSNR)."""
        mse = np.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(255.0 / np.sqrt(mse))
    
    @staticmethod
    def lpips_approximation(img1: np.ndarray, img2: np.ndarray) -> float:
        """Approximate LPIPS using simple perceptual features."""
        # Simple edge-based perceptual distance
        edge1 = cv2.Canny((img1 * 255).astype(np.uint8), 50, 150)
        edge2 = cv2.Canny((img2 * 255).astype(np.uint8), 50, 150)
        
        edge_diff = np.mean(np.abs(edge1.astype(float) - edge2.astype(float))) / 255.0
        
        # Combine with pixel difference
        pixel_diff = np.mean(np.abs(img1 - img2))
        
        return 0.7 * pixel_diff + 0.3 * edge_diff
    
    @staticmethod
    def temporal_consistency(sequence: np.ndarray) -> float:
        """Measure temporal consistency in video sequence."""
        if len(sequence) < 2:
            return 1.0
        
        consistency_scores = []
        for i in range(1, len(sequence)):
            # Optical flow approximation using frame difference
            diff = np.abs(sequence[i] - sequence[i-1])
            consistency = 1.0 - np.mean(diff)
            consistency_scores.append(consistency)
        
        return np.mean(consistency_scores)
    
    @staticmethod
    def motion_smoothness(sequence: np.ndarray) -> float:
        """Measure smoothness of motion in sequence."""
        if len(sequence) < 3:
            return 1.0
        
        # Calculate second-order differences (acceleration)
        smoothness_scores = []
        for i in range(2, len(sequence)):
            # Second derivative approximation
            accel = sequence[i] - 2*sequence[i-1] + sequence[i-2]
            smoothness = 1.0 - np.mean(np.abs(accel))
            smoothness_scores.append(max(0, smoothness))
        
        return np.mean(smoothness_scores)

class ModelEvaluator:
    """Comprehensive model evaluation system."""
    
    def __init__(self, brain, data_generator):
        self.brain = brain
        self.data_generator = data_generator
        self.metrics = VideoQualityMetrics()
        self.evaluation_history = []
    
    def evaluate_single_sequence(self, sequence: np.ndarray, verbose: bool = False) -> Dict:
        """Evaluate model performance on a single sequence."""
        results = {
            'reconstruction_metrics': {},
            'generation_metrics': {},
            'bio_inspired_metrics': {},
            'timing_metrics': {}
        }
        
        # Timing evaluation
        start_time = time.time()
        
        reconstructed_sequence = []
        kc_activations = []
        mbon_outputs = []
        
        # Process each frame
        for i, frame in enumerate(sequence):
            frame_start = time.time()
            
            # Get modalities
            inputs = self.data_generator.get_enhanced_modalities(
                frame, sequence[:i+1] if i > 0 else None
            )
            
            # Forward pass
            mbon_output, kc_output = self.brain.forward(inputs)
            
            # Reconstruction
            reconstructed_frame, loss = self.brain.train_decoder(mbon_output, frame)
            
            reconstructed_sequence.append(reconstructed_frame)
            kc_activations.append(kc_output)
            mbon_outputs.append(mbon_output)
            
            frame_time = time.time() - frame_start
            if verbose:
                print(f"Frame {i+1}/{len(sequence)}: {frame_time:.4f}s, Loss: {loss:.4f}")
        
        total_time = time.time() - start_time
        reconstructed_sequence = np.array(reconstructed_sequence)
        
        # Reconstruction quality metrics
        results['reconstruction_metrics'] = self._evaluate_reconstruction(
            sequence, reconstructed_sequence
        )
        
        # Bio-inspired metrics
        results['bio_inspired_metrics'] = self._evaluate_bio_inspired(
            kc_activations, mbon_outputs
        )
        
        # Timing metrics
        results['timing_metrics'] = {
            'total_time': total_time,
            'fps': len(sequence) / total_time,
            'avg_frame_time': total_time / len(sequence)
        }
        
        return results
    
    def _evaluate_reconstruction(self, original: np.ndarray, reconstructed: np.ndarray) -> Dict:
        """Evaluate reconstruction quality."""
        metrics = {}
        
        # Basic metrics
        metrics['mse'] = float(np.mean((original - reconstructed) ** 2))
        metrics['mae'] = float(np.mean(np.abs(original - reconstructed)))
        metrics['rmse'] = float(np.sqrt(metrics['mse']))
        
        # Frame-by-frame quality metrics
        ssim_scores = []
        psnr_scores = []
        lpips_scores = []
        
        for i in range(len(original)):
            ssim_scores.append(self.metrics.ssim(original[i], reconstructed[i]))
            psnr_scores.append(self.metrics.psnr(original[i], reconstructed[i]))
            lpips_scores.append(self.metrics.lpips_approximation(original[i], reconstructed[i]))
        
        metrics['ssim_mean'] = float(np.mean(ssim_scores))
        metrics['ssim_std'] = float(np.std(ssim_scores))
        metrics['psnr_mean'] = float(np.mean(psnr_scores))
        metrics['psnr_std'] = float(np.std(psnr_scores))
        metrics['lpips_mean'] = float(np.mean(lpips_scores))
        metrics['lpips_std'] = float(np.std(lpips_scores))
        
        # Temporal metrics
        metrics['temporal_consistency'] = self.metrics.temporal_consistency(reconstructed)
        metrics['motion_smoothness'] = self.metrics.motion_smoothness(reconstructed)
        
        # Perceptual quality score (composite)
        metrics['perceptual_quality'] = (
            0.3 * metrics['ssim_mean'] +
            0.2 * (1.0 - metrics['lpips_mean']) +
            0.3 * metrics['temporal_consistency'] +
            0.2 * metrics['motion_smoothness']
        )
        
        return metrics
    
    def _evaluate_bio_inspired(self, kc_activations: List[np.ndarray], 
                              mbon_outputs: List[np.ndarray]) -> Dict:
        """Evaluate bio-inspired properties."""
        metrics = {}
        
        kc_activations = np.array(kc_activations)
        mbon_outputs = np.array(mbon_outputs)
        
        # Sparsity metrics
        kc_sparsity = []
        for kc in kc_activations:
            sparsity = np.count_nonzero(kc) / len(kc)
            kc_sparsity.append(sparsity)
        
        metrics['kc_sparsity_mean'] = float(np.mean(kc_sparsity))
        metrics['kc_sparsity_std'] = float(np.std(kc_sparsity))
        metrics['kc_sparsity_target_deviation'] = abs(metrics['kc_sparsity_mean'] - config.KC_SPARSITY)
        
        # Activation diversity
        kc_diversity = []
        for i in range(len(kc_activations) - 1):
            # Hamming distance between consecutive KC patterns
            hamming = np.sum(kc_activations[i] != kc_activations[i+1]) / len(kc_activations[i])
            kc_diversity.append(hamming)
        
        metrics['kc_diversity_mean'] = float(np.mean(kc_diversity)) if kc_diversity else 0.0
        
        # MBON response characteristics
        mbon_magnitudes = np.linalg.norm(mbon_outputs, axis=1)
        metrics['mbon_magnitude_mean'] = float(np.mean(mbon_magnitudes))
        metrics['mbon_magnitude_std'] = float(np.std(mbon_magnitudes))
        
        # Coincidence detection effectiveness
        # Measure how well KC patterns correlate with input changes
        coincidence_scores = []
        for i in range(1, len(kc_activations)):
            # This is a simplified metric - in practice would compare with input changes
            pattern_change = np.sum(np.abs(kc_activations[i] - kc_activations[i-1]))
            coincidence_scores.append(pattern_change)
        
        metrics['coincidence_detection'] = float(np.mean(coincidence_scores)) if coincidence_scores else 0.0
        
        return metrics
    
    def benchmark_against_baseline(self, test_sequences: List[np.ndarray], 
                                 baseline_type: str = 'linear') -> Dict:
        """Benchmark against simple baseline models."""
        baseline_results = []
        model_results = []
        
        for sequence in test_sequences:
            # Evaluate our model
            model_result = self.evaluate_single_sequence(sequence)
            model_results.append(model_result)
            
            # Evaluate baseline
            if baseline_type == 'linear':
                baseline_result = self._evaluate_linear_baseline(sequence)
            elif baseline_type == 'persistence':
                baseline_result = self._evaluate_persistence_baseline(sequence)
            else:
                baseline_result = self._evaluate_random_baseline(sequence)
            
            baseline_results.append(baseline_result)
        
        # Aggregate results
        comparison = {
            'model_performance': self._aggregate_results(model_results),
            'baseline_performance': self._aggregate_results(baseline_results),
            'improvement_metrics': {}
        }
        
        # Calculate improvements
        for metric in comparison['model_performance']['reconstruction_metrics']:
            model_val = comparison['model_performance']['reconstruction_metrics'][metric]
            baseline_val = comparison['baseline_performance']['reconstruction_metrics'][metric]
            
            if 'mse' in metric or 'mae' in metric or 'rmse' in metric or 'lpips' in metric:
                # Lower is better
                improvement = (baseline_val - model_val) / baseline_val * 100
            else:
                # Higher is better
                improvement = (model_val - baseline_val) / baseline_val * 100
            
            comparison['improvement_metrics'][metric] = improvement
        
        return comparison
    
    def _evaluate_linear_baseline(self, sequence: np.ndarray) -> Dict:
        """Evaluate simple linear prediction baseline."""
        if len(sequence) < 2:
            return {'reconstruction_metrics': {'mse': float('inf')}}
        
        predicted_sequence = np.zeros_like(sequence)
        predicted_sequence[0] = sequence[0]  # First frame is given
        
        for i in range(1, len(sequence)):
            if i == 1:
                # Simple copy for second frame
                predicted_sequence[i] = sequence[i-1]
            else:
                # Linear extrapolation
                predicted_sequence[i] = 2 * sequence[i-1] - sequence[i-2]
                predicted_sequence[i] = np.clip(predicted_sequence[i], 0, 1)
        
        return {'reconstruction_metrics': self._evaluate_reconstruction(sequence, predicted_sequence)}
    
    def _evaluate_persistence_baseline(self, sequence: np.ndarray) -> Dict:
        """Evaluate persistence (repeat last frame) baseline."""
        predicted_sequence = np.zeros_like(sequence)
        predicted_sequence[0] = sequence[0]
        
        for i in range(1, len(sequence)):
            predicted_sequence[i] = sequence[i-1]  # Repeat previous frame
        
        return {'reconstruction_metrics': self._evaluate_reconstruction(sequence, predicted_sequence)}
    
    def _evaluate_random_baseline(self, sequence: np.ndarray) -> Dict:
        """Evaluate random prediction baseline."""
        predicted_sequence = np.random.rand(*sequence.shape)
        return {'reconstruction_metrics': self._evaluate_reconstruction(sequence, predicted_sequence)}
    
    def _aggregate_results(self, results_list: List[Dict]) -> Dict:
        """Aggregate results from multiple evaluations."""
        aggregated = {
            'reconstruction_metrics': {},
            'bio_inspired_metrics': {},
            'timing_metrics': {}
        }
        
        # Collect all metrics
        all_metrics = {}
        for result in results_list:
            for category, metrics in result.items():
                if category not in all_metrics:
                    all_metrics[category] = {}
                for metric, value in metrics.items():
                    if metric not in all_metrics[category]:
                        all_metrics[category][metric] = []
                    all_metrics[category][metric].append(value)
        
        # Calculate statistics
        for category, metrics in all_metrics.items():
            aggregated[category] = {}
            for metric, values in metrics.items():
                aggregated[category][f'{metric}_mean'] = float(np.mean(values))
                aggregated[category][f'{metric}_std'] = float(np.std(values))
                aggregated[category][f'{metric}_min'] = float(np.min(values))
                aggregated[category][f'{metric}_max'] = float(np.max(values))
        
        return aggregated
    
    def run_comprehensive_evaluation(self, num_sequences: int = 20) -> Dict:
        """Run comprehensive evaluation with multiple test sequences."""
        print(f"Running comprehensive evaluation with {num_sequences} sequences...")
        
        # Generate test sequences with different patterns
        test_sequences = []
        pattern_types = ['linear', 'circular', 'spiral', 'zigzag', 'random_walk']
        
        for i in range(num_sequences):
            pattern = pattern_types[i % len(pattern_types)]
            sequence = self.data_generator.generate_sequence(pattern)
            test_sequences.append(sequence)
        
        # Evaluate each sequence
        individual_results = []
        for i, sequence in enumerate(test_sequences):
            print(f"Evaluating sequence {i+1}/{num_sequences}...")
            result = self.evaluate_single_sequence(sequence)
            individual_results.append(result)
        
        # Benchmark against baselines
        print("Benchmarking against baselines...")
        baseline_comparison = self.benchmark_against_baseline(test_sequences[:5])  # Subset for speed
        
        # Aggregate results
        overall_performance = self._aggregate_results(individual_results)
        
        # Create comprehensive report
        report = {
            'overall_performance': overall_performance,
            'baseline_comparison': baseline_comparison,
            'individual_results': individual_results,
            'evaluation_summary': self._create_evaluation_summary(overall_performance, baseline_comparison)
        }
        
        self.evaluation_history.append(report)
        return report
    
    def _create_evaluation_summary(self, overall_performance: Dict, baseline_comparison: Dict) -> Dict:
        """Create a summary of evaluation results."""
        summary = {}
        
        # Key performance indicators
        recon_metrics = overall_performance['reconstruction_metrics']
        bio_metrics = overall_performance.get('bio_inspired_metrics', {})
        
        summary['reconstruction_quality'] = {
            'excellent': recon_metrics.get('ssim_mean_mean', 0) > 0.8,
            'good': recon_metrics.get('ssim_mean_mean', 0) > 0.6,
            'poor': recon_metrics.get('ssim_mean_mean', 0) < 0.4
        }
        
        summary['bio_inspired_properties'] = {
            'sparsity_maintained': abs(bio_metrics.get('kc_sparsity_target_deviation_mean', 1)) < 0.05,
            'diverse_representations': bio_metrics.get('kc_diversity_mean_mean', 0) > 0.1
        }
        
        summary['baseline_improvements'] = {
            metric: improvement > 10  # 10% improvement threshold
            for metric, improvement in baseline_comparison.get('improvement_metrics', {}).items()
        }
        
        # Overall score (0-100)
        score_components = [
            min(100, recon_metrics.get('ssim_mean_mean', 0) * 100),
            min(100, recon_metrics.get('temporal_consistency_mean', 0) * 100),
            min(100, (1 - abs(bio_metrics.get('kc_sparsity_target_deviation_mean', 1))) * 100),
            min(100, bio_metrics.get('kc_diversity_mean_mean', 0) * 500)  # Scale diversity
        ]
        
        summary['overall_score'] = np.mean([s for s in score_components if not np.isnan(s)])
        
        return summary

def create_evaluator(brain, data_generator):
    """Factory function to create model evaluator."""
    return ModelEvaluator(brain, data_generator)
