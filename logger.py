"""
Enhanced logging and monitoring system for the AI Mushroom Body Video Generator.
"""
import logging
import json
import time
import os
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
import torch
from pathlib import Path

class StructuredLogger:
    """Enhanced logger with structured output and monitoring capabilities."""
    
    def __init__(self, name: str = "mushroom_body", log_dir: str = "logs", level: int = logging.INFO):
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Setup main logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler with color formatting
        console_handler = logging.StreamHandler()
        console_formatter = ColoredFormatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler for detailed logs
        log_file = self.log_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # JSON structured log file
        self.json_log_file = self.log_dir / f"{name}_structured_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        
        # Performance tracking
        self.timers = {}
        self.metrics_history = []
        self.session_start = time.time()
        
        self.info(f"Logger initialized. Logs saved to: {log_file}")
    
    def debug(self, message: str, **kwargs):
        """Log debug message with optional structured data."""
        self._log(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message with optional structured data."""
        self._log(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with optional structured data."""
        self._log(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with optional structured data."""
        self._log(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with optional structured data."""
        self._log(logging.CRITICAL, message, **kwargs)
    
    def _log(self, level: int, message: str, **kwargs):
        """Internal logging method with structured data support."""
        # Standard logging
        self.logger.log(level, message)
        
        # Structured logging to JSON file
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'level': logging.getLevelName(level),
            'message': message,
            'session_time': time.time() - self.session_start,
            **kwargs
        }
        
        # Serialize numpy arrays and tensors
        log_entry = self._serialize_data(log_entry)
        
        with open(self.json_log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def _serialize_data(self, data: Any) -> Any:
        """Serialize complex data types for JSON logging."""
        if isinstance(data, dict):
            return {k: self._serialize_data(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [self._serialize_data(item) for item in data]
        elif isinstance(data, np.ndarray):
            return {
                'type': 'numpy_array',
                'shape': data.shape,
                'dtype': str(data.dtype),
                'mean': float(np.mean(data)) if data.size > 0 else 0,
                'std': float(np.std(data)) if data.size > 0 else 0,
                'min': float(np.min(data)) if data.size > 0 else 0,
                'max': float(np.max(data)) if data.size > 0 else 0
            }
        elif isinstance(data, torch.Tensor):
            return {
                'type': 'torch_tensor',
                'shape': list(data.shape),
                'dtype': str(data.dtype),
                'device': str(data.device),
                'mean': float(torch.mean(data)) if data.numel() > 0 else 0,
                'std': float(torch.std(data)) if data.numel() > 0 else 0
            }
        elif isinstance(data, (np.integer, np.floating)):
            return float(data)
        else:
            return data
    
    def start_timer(self, name: str):
        """Start a performance timer."""
        self.timers[name] = time.time()
        self.debug(f"Timer started: {name}")
    
    def end_timer(self, name: str) -> float:
        """End a performance timer and return elapsed time."""
        if name not in self.timers:
            self.warning(f"Timer '{name}' was not started")
            return 0.0
        
        elapsed = time.time() - self.timers[name]
        del self.timers[name]
        
        self.info(f"Timer completed: {name}", elapsed_time=elapsed)
        return elapsed
    
    def log_metrics(self, epoch: int, metrics: Dict[str, Any], category: str = "training"):
        """Log training/evaluation metrics."""
        log_entry = {
            'epoch': epoch,
            'category': category,
            'metrics': metrics
        }
        
        self.info(f"Metrics - Epoch {epoch} ({category})", **log_entry)
        self.metrics_history.append(log_entry)
    
    def log_model_state(self, model_name: str, state_dict: Dict[str, Any]):
        """Log model state information."""
        state_info = {}
        
        for name, param in state_dict.items():
            if isinstance(param, torch.Tensor):
                state_info[name] = {
                    'shape': list(param.shape),
                    'mean': float(torch.mean(param)),
                    'std': float(torch.std(param)),
                    'grad_norm': float(torch.norm(param.grad)) if param.grad is not None else None
                }
        
        self.info(f"Model state: {model_name}", model_state=state_info)
    
    def log_system_info(self):
        """Log system information."""
        import psutil
        import platform
        
        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'cpu_count': psutil.cpu_count(),
            'memory_total_gb': round(psutil.virtual_memory().total / (1024**3), 2),
            'memory_available_gb': round(psutil.virtual_memory().available / (1024**3), 2),
            'disk_usage_percent': psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:').percent
        }
        
        if torch.cuda.is_available():
            system_info.update({
                'cuda_available': True,
                'cuda_version': torch.version.cuda,
                'gpu_count': torch.cuda.device_count(),
                'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            })
        else:
            system_info['cuda_available'] = False
        
        self.info("System information", system_info=system_info)
    
    def export_metrics(self, filepath: Optional[str] = None) -> str:
        """Export metrics history to JSON file."""
        if filepath is None:
            filepath = self.log_dir / f"metrics_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        self.info(f"Metrics exported to: {filepath}")
        return str(filepath)

class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output."""
    
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, '')
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)

class PerformanceMonitor:
    """Monitor system and model performance."""
    
    def __init__(self, logger: StructuredLogger):
        self.logger = logger
        self.start_time = time.time()
        self.last_check = time.time()
        
    def log_gpu_usage(self):
        """Log GPU memory usage."""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
                memory_cached = torch.cuda.memory_reserved(i) / (1024**3)      # GB
                
                self.logger.info(f"GPU {i} memory usage", 
                               gpu_id=i,
                               memory_allocated_gb=round(memory_allocated, 2),
                               memory_cached_gb=round(memory_cached, 2))
    
    def log_training_progress(self, epoch: int, total_epochs: int, loss: float, 
                            batch_time: float = None, eta: float = None):
        """Log training progress with ETA."""
        progress = epoch / total_epochs * 100
        
        log_data = {
            'epoch': epoch,
            'total_epochs': total_epochs,
            'progress_percent': round(progress, 1),
            'loss': loss
        }
        
        if batch_time:
            log_data['batch_time'] = batch_time
        
        if eta:
            log_data['eta_minutes'] = round(eta / 60, 1)
        
        self.logger.info(f"Training progress: {progress:.1f}% (Epoch {epoch}/{total_epochs})", 
                        **log_data)
    
    def check_anomalies(self, metrics: Dict[str, float]) -> Dict[str, str]:
        """Check for training anomalies."""
        anomalies = {}
        
        # Check for NaN values
        for name, value in metrics.items():
            if np.isnan(value) or np.isinf(value):
                anomalies[name] = f"Invalid value detected: {value}"
        
        # Check for exploding gradients (if loss is very high)
        if 'loss' in metrics and metrics['loss'] > 100:
            anomalies['loss'] = "Potentially exploding gradients detected"
        
        # Check for vanishing gradients (if loss plateaus)
        if 'loss' in metrics and len(self.logger.metrics_history) > 10:
            recent_losses = [m['metrics'].get('loss', 0) for m in self.logger.metrics_history[-10:]]
            if np.std(recent_losses) < 1e-6:
                anomalies['loss'] = "Loss has plateaued - potential vanishing gradients"
        
        if anomalies:
            self.logger.warning("Training anomalies detected", anomalies=anomalies)
        
        return anomalies

class ExperimentTracker:
    """Track and manage experiments."""
    
    def __init__(self, logger: StructuredLogger, experiment_name: str = None):
        self.logger = logger
        self.experiment_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = Path("experiments") / self.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize experiment metadata
        self.metadata = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.now().isoformat(),
            'config': {},
            'results': {},
            'notes': []
        }
        
        self.logger.info(f"Experiment started: {self.experiment_name}")
    
    def log_config(self, config_dict: Dict[str, Any]):
        """Log experiment configuration."""
        self.metadata['config'] = config_dict
        self.logger.info("Experiment configuration logged", config=config_dict)
    
    def log_result(self, name: str, value: Any, description: str = ""):
        """Log experiment result."""
        self.metadata['results'][name] = {
            'value': value,
            'description': description,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info(f"Result logged: {name} = {value}", 
                        result_name=name, result_value=value, description=description)
    
    def add_note(self, note: str):
        """Add a note to the experiment."""
        self.metadata['notes'].append({
            'note': note,
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.info(f"Note added: {note}")
    
    def save_experiment(self):
        """Save experiment metadata."""
        self.metadata['end_time'] = datetime.now().isoformat()
        
        metadata_file = self.experiment_dir / "experiment_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
        
        self.logger.info(f"Experiment saved: {metadata_file}")
        return str(metadata_file)

# Global logger instance
_global_logger = None

def get_logger(name: str = "mushroom_body") -> StructuredLogger:
    """Get global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = StructuredLogger(name)
    return _global_logger

def setup_logging(log_level: str = "INFO", log_dir: str = "logs") -> StructuredLogger:
    """Setup global logging configuration."""
    level = getattr(logging, log_level.upper())
    logger = StructuredLogger("mushroom_body", log_dir, level)
    
    # Log system information at startup
    logger.log_system_info()
    
    return logger
