# utils/benchmark_utils.py
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os
import json

class BenchmarkTracker:
    def __init__(self, model_name, model_size=None, save_dir='./results'):
        self.model_name = model_name
        self.model_size = model_size
        self.save_dir = save_dir
        self.start_time = None
        self.end_time = None
        self.batch_times = []
        self.metrics = {}
        self.gpu_stats = []
        
        os.makedirs(save_dir, exist_ok=True)
        
    def start(self):
        """Start timing the training process"""
        self.start_time = time.time()
        self._log_gpu_stats()  # Initial GPU stats
        return self.start_time
    
    def end(self):
        """End timing the training process"""
        self.end_time = time.time()
        self._log_gpu_stats()  # Final GPU stats
        self.total_time = self.end_time - self.start_time
        print(f"Total training time: {self.total_time:.2f} seconds")
        return self.total_time
    
    def log_batch(self, batch_time, metrics=None):
        """Log information for a single batch"""
        self.batch_times.append(batch_time)
        if metrics:
            for k, v in metrics.items():
                if k not in self.metrics:
                    self.metrics[k] = []
                self.metrics[k].append(v)
        
        if len(self.batch_times) % 10 == 0:
            self._log_gpu_stats()
    
    def _log_gpu_stats(self):
        """Log GPU statistics"""
        try:
            if torch.cuda.is_available():
                stats = {
                    'timestamp': time.time(),
                    'memory_allocated': [],
                    'memory_reserved': [],
                    'utilization': []
                }
                
                for i in range(torch.cuda.device_count()):
                    stats['memory_allocated'].append(torch.cuda.memory_allocated(i) / (1024**3))  # GB
                    stats['memory_reserved'].append(torch.cuda.memory_reserved(i) / (1024**3))    # GB
                    # Utilization requires nvidia-smi via subprocess, simplified here
                
                self.gpu_stats.append(stats)
        except Exception as e:
            print(f"Failed to log GPU stats: {e}")
    
    def save_results(self, config=None):
        """Save benchmark results to disk"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_id = f"{self.model_name}_{self.model_size}" if self.model_size else self.model_name
        
        results = {
            'model': self.model_name,
            'model_size': self.model_size,
            'total_time_seconds': self.total_time,
            'avg_batch_time': np.mean(self.batch_times),
            'std_batch_time': np.std(self.batch_times),
            'batch_times': self.batch_times,
            'metrics': self.metrics,
            'gpu_stats': self.gpu_stats,
            'config': config,
            'timestamp': timestamp
        }
        
        # Save as JSON
        output_file = os.path.join(self.save_dir, f"{model_id}_{timestamp}.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Create a summary plot
        self.plot_summary(os.path.join(self.save_dir, f"{model_id}_{timestamp}.png"))
        
        print(f"Results saved to {output_file}")
        return output_file
    
    def plot_summary(self, output_file=None):
        """Create a summary plot of the benchmark"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot batch times
        ax1.plot(self.batch_times)
        ax1.set_title(f"{self.model_name} Batch Processing Times")
        ax1.set_xlabel("Batch")
        ax1.set_ylabel("Time (s)")
        ax1.grid(True)
        
        # Plot metrics if available
        if self.metrics:
            for metric_name, values in self.metrics.items():
                ax2.plot(values, label=metric_name)
            ax2.set_title("Training Metrics")
            ax2.set_xlabel("Batch")
            ax2.set_ylabel("Value")
            ax2.legend()
            ax2.grid(True)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file)
            plt.close()
        else:
            plt.show()

def compare_models(result_files, output_dir='./results/comparison'):
    """Compare multiple model benchmark results"""
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    for file in result_files:
        with open(file, 'r') as f:
            data = json.load(f)
            results.append(data)
    
    # Create comparison dataframe
    comparison = pd.DataFrame([{
        'model': r['model'],
        'model_size': r.get('model_size', 'standard'),
        'total_time_seconds': r['total_time_seconds'],
        'avg_batch_time': r['avg_batch_time'],
        'timestamp': r['timestamp']
    } for r in results])
    
    # Sort by total time
    comparison = comparison.sort_values('total_time_seconds')
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    plt.barh(comparison['model'] + ' (' + comparison['model_size'].astype(str) + ')', 
             comparison['total_time_seconds'])
    plt.xlabel('Training Time (seconds)')
    plt.title('Model Training Time Comparison')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(output_file)
    
    # Save comparison data
    comparison_file = os.path.join(output_dir, f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    comparison.to_csv(comparison_file, index=False)
    
    return comparison, output_file