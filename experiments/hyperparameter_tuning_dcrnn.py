import os
import sys
import time
import psutil
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import itertools
import tracemalloc
import gc
import warnings
warnings.filterwarnings('ignore')

# Get the project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

import gymnasium as gym
import sumo_rl
from sumo_rl.models.util import *
from sumo_rl.agents.pg_multi_agent_dcrnn import PGMultiAgent
from sumo_rl.models.dcrnn_model import *
from sumo_rl.models.transformer_model import PolicyNetwork

import torch
import torch.optim as optim

class HyperparameterTuner:
    def __init__(self):
        self.PROJECT_ROOT = PROJECT_ROOT
        self.NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4.net.xml')
        self.ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4_1.rou.xml')
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Create results directory
        self.results_dir = os.path.join(PROJECT_ROOT, 'hyperparameter_tuning_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Initialize results storage
        self.results = []
        self.performance_history = []
        
        print(f"Using device: {self.DEVICE}")
        print(f"Results will be saved to: {self.results_dir}")
    
    def define_hyperparameter_grid(self):
        """Define the hyperparameter search space"""
        self.hyperparameter_grid = {
            'hid_dim': [64, 128, 256],
            'max_diffusion_step': [3, 5, 8],
            'num_rnn_layers': [1, 2, 3],
            'k': [3, 5, 8],
            'hops': [1, 2, 3],
            'num_episodes': [25, 50]
        }
        
        # Calculate total combinations
        total_combinations = 1
        for key, values in self.hyperparameter_grid.items():
            total_combinations *= len(values)
        
        print(f"Total hyperparameter combinations to test: {total_combinations}")
        return self.hyperparameter_grid
    
    def get_system_metrics(self):
        """Capture current system metrics"""
        return {
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_used_gb': psutil.virtual_memory().used / (1024**3),
            'memory_available_gb': psutil.virtual_memory().available / (1024**3)
        }
    
    def setup_environment(self, output_suffix):
        """Setup SUMO environment for training/testing"""
        output_csv = os.path.join(self.results_dir, f'result_{output_suffix}')
        
        env = sumo_rl.parallel_env(
            net_file=self.NET_FILE,
            route_file=self.ROUTE_FILE,
            out_csv_name=output_csv,
            use_gui=False,
            num_seconds=3000,
            begin_time=100,
            fixed_ts=True,
            reward_fn="weighted_wait_queue"
        )
        return env, output_csv
    
    def extract_traffic_metrics(self, csv_file):
        """Extract traffic performance metrics from CSV output"""
        try:
            if os.path.exists(csv_file + '.csv'):
                df = pd.read_csv(csv_file + '.csv')
                
                metrics = {
                    'mean_waiting_time': df['system_mean_waiting_time'].mean(),
                    'total_stopped': df['system_total_stopped'].mean(),
                    'mean_speed': df['system_mean_speed'].mean(),
                    'total_waiting_time': df['system_total_waiting_time'].mean(),
                    'final_waiting_time': df['system_mean_waiting_time'].iloc[-1],
                    'convergence_episode': self.find_convergence_point(df['system_mean_waiting_time']),
                    'stability_score': self.calculate_stability_score(df['system_mean_waiting_time'])
                }
                return metrics
            else:
                return None
        except Exception as e:
            print(f"Error extracting metrics from {csv_file}: {e}")
            return None
    
    def find_convergence_point(self, series, window=10, threshold=0.05):
        """Find the episode where the metric converges"""
        if len(series) < window * 2:
            return len(series)
        
        for i in range(window, len(series) - window):
            recent_mean = series[i-window:i].mean()
            future_mean = series[i:i+window].mean()
            
            if abs(future_mean - recent_mean) / recent_mean < threshold:
                return i
        
        return len(series)
    
    def calculate_stability_score(self, series, window=10):
        """Calculate stability score based on variance in final episodes"""
        if len(series) < window:
            return float('inf')
        
        final_episodes = series[-window:]
        return final_episodes.std() / final_episodes.mean() if final_episodes.mean() != 0 else float('inf')
    
    def run_single_experiment(self, hyperparams, experiment_id):
        """Run a single hyperparameter configuration"""
        print(f"\nExperiment {experiment_id}: Testing hyperparameters: {hyperparams}")
        
        # Start system monitoring
        start_time = time.time()
        tracemalloc.start()
        initial_system_metrics = self.get_system_metrics()
        
        # Variables for cleanup
        train_env = None
        eval_env = None
        agent = None
        
        try:
            # Setup environment
            train_env, train_output = self.setup_environment(f"train_{experiment_id}")
            
            # Build graph representation
            traffic_signals = [ts for _, ts in train_env.aec_env.env.env.env.traffic_signals.items()]
            max_lanes = max(len(ts.lanes) for ts in traffic_signals)
            max_green_phases = max(ts.num_green_phases for ts in traffic_signals)
            ts_phases = [ts.num_green_phases for ts in traffic_signals]
            feature_size = 2 * max_lanes
            
            ts_indx, num_nodes, lanes_index, adj_list, incoming_lane_ts, outgoing_lane_ts = construct_graph_representation(traffic_signals)
            action_mask = create_action_mask(num_nodes, max_green_phases, ts_phases)
            
            # Model arguments with current hyperparameters
            model_args = {
                "ts_indx": ts_indx,
                "adj_list": adj_list,
                "num_nodes": num_nodes,
                "max_diffusion_step": hyperparams['max_diffusion_step'],
                "max_green_phases": max_green_phases,
                "feat_dim": feature_size,
                "output_features": max_green_phases,
                "hid_dim": hyperparams['hid_dim'],
                "mask": action_mask,
                "num_rnn_layers": hyperparams['num_rnn_layers'],
                "filter_type": "dual_random_walk"
            }
            
            # Initialize agent
            agent = PGMultiAgent(hyperparams['k'], hyperparams['hops'], model_args, self.DEVICE)
            
            # Training phase
            print("Training...")
            model_dir = os.path.join(self.results_dir, f"models_{experiment_id}")
            os.makedirs(model_dir, exist_ok=True)
            
            train_start = time.time()
            agent.train(train_env, num_episodes=hyperparams['num_episodes'], model_dir=model_dir)
            train_time = time.time() - train_start
            
            # Clean up training environment immediately to free memory
            train_env.close()
            train_env = None
            gc.collect()
            
            # Evaluation phase
            print("Evaluating...")
            eval_env, eval_output = self.setup_environment(f"eval_{experiment_id}")
            agent.load_model(model_dir)
            
            eval_start = time.time()
            inference_results, episode_lengths = agent.evaluate(eval_env, num_episodes=10)
            eval_time = time.time() - eval_start
            
            # Extract metrics
            train_metrics = self.extract_traffic_metrics(train_output)
            eval_metrics = self.extract_traffic_metrics(eval_output)
            
            # System metrics
            end_time = time.time()
            total_time = end_time - start_time
            final_system_metrics = self.get_system_metrics()
            
            # Memory usage
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            
            # Compile results
            result = {
                'experiment_id': experiment_id,
                'hyperparameters': hyperparams,
                'train_metrics': train_metrics,
                'eval_metrics': eval_metrics,
                'system_metrics': {
                    'total_time_seconds': total_time,
                    'train_time_seconds': train_time,
                    'eval_time_seconds': eval_time,
                    'peak_memory_mb': peak / (1024*1024),
                    'current_memory_mb': current / (1024*1024),
                    'initial_cpu_percent': initial_system_metrics['cpu_percent'],
                    'final_cpu_percent': final_system_metrics['cpu_percent'],
                    'initial_memory_percent': initial_system_metrics['memory_percent'],
                    'final_memory_percent': final_system_metrics['memory_percent']
                },
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            print(f"Error in experiment {experiment_id}: {e}")
            return {
                'experiment_id': experiment_id,
                'hyperparameters': hyperparams,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            
        finally:
            # Comprehensive cleanup regardless of success or failure
            try:
                # Stop memory tracing
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                
                # Clean up environments
                if train_env is not None:
                    train_env.close()
                if eval_env is not None:
                    eval_env.close()
                
                # Clean up agent and models
                if agent is not None:
                    del agent
                
                # Force garbage collection
                gc.collect()
                
                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
                print(f"Cleanup completed for experiment {experiment_id}")
                
            except Exception as cleanup_error:
                print(f"Warning: Cleanup error in experiment {experiment_id}: {cleanup_error}")
    
    def run_hyperparameter_search(self, max_experiments=50):
        """Run hyperparameter search with specified maximum experiments"""
        grid = self.define_hyperparameter_grid()
        
        # Generate all combinations
        keys = grid.keys()
        values = grid.values()
        combinations = list(itertools.product(*values))
        
        # Limit number of experiments
        if len(combinations) > max_experiments:
            print(f"Limiting to {max_experiments} random combinations out of {len(combinations)} total")
            indices = np.random.choice(len(combinations), max_experiments, replace=False)
            combinations = [combinations[i] for i in indices]
        
        print(f"Running {len(combinations)} experiments...")
        
        # Initial memory check
        initial_memory = psutil.virtual_memory()
        print(f"Initial memory usage: {initial_memory.percent:.1f}% ({initial_memory.used/1024**3:.2f}GB used)")
        
        # Set memory warning threshold (85% of available memory)
        memory_warning_threshold = 85
        
        for i, combination in enumerate(combinations):
            hyperparams = dict(zip(keys, combination))
            result = self.run_single_experiment(hyperparams, i)
            self.results.append(result)
            
            # Save results after each experiment to prevent data loss
            try:
                self.save_results()
                print(f"Completed {i+1}/{len(combinations)} experiments - Results saved")
            except Exception as save_error:
                print(f"Warning: Could not save results after experiment {i}: {save_error}")
            
            # Additional memory cleanup between experiments
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Memory monitoring and warning
            current_memory = psutil.virtual_memory()
            if current_memory.percent > memory_warning_threshold:
                print(f"WARNING: High memory usage detected: {current_memory.percent:.1f}% ({current_memory.used/1024**3:.2f}GB used)")
                print("Consider reducing max_experiments or model complexity if memory issues persist")
            
            # Check if we should continue based on available memory
            if current_memory.percent > 95:
                print(f"CRITICAL: Memory usage too high ({current_memory.percent:.1f}%), stopping early to prevent crash")
                break
        
        # Final save
        try:
            self.save_results()
            print("Final results saved successfully")
        except Exception as e:
            print(f"Error saving final results: {e}")
        
        # Generate visualizations and report only if we have successful results
        try:
            successful_results = [r for r in self.results if 'error' not in r and r.get('eval_metrics')]
            if successful_results:
                self.generate_visualizations()
                self.generate_report()
                # Clean up model directories to save disk space
                self.cleanup_model_directories()
                print("Analysis completed successfully")
            else:
                print("No successful experiments found - skipping visualization and report generation")
        except Exception as e:
            print(f"Error generating visualizations/report: {e}")
            print("Results are still saved in JSON format")
    
    def save_results(self):
        """Save results to JSON file"""
        results_file = os.path.join(self.results_dir, 'hyperparameter_results.json')
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {results_file}")
    
    def cleanup_model_directories(self, keep_best_n=3):
        """Clean up model directories, keeping only the best performing ones"""
        try:
            successful_results = [r for r in self.results if 'error' not in r and r.get('eval_metrics')]
            if not successful_results:
                return
            
            # Sort by performance (lower waiting time is better)
            sorted_results = sorted(successful_results, 
                                   key=lambda x: x['eval_metrics'].get('mean_waiting_time', float('inf')))
            
            # Keep only the best N model directories
            best_experiment_ids = [r['experiment_id'] for r in sorted_results[:keep_best_n]]
            
            # Remove model directories for non-best experiments
            for result in successful_results:
                experiment_id = result['experiment_id']
                if experiment_id not in best_experiment_ids:
                    model_dir = os.path.join(self.results_dir, f"models_{experiment_id}")
                    if os.path.exists(model_dir):
                        import shutil
                        shutil.rmtree(model_dir)
                        print(f"Removed model directory for experiment {experiment_id}")
            
            print(f"Kept model directories for {len(best_experiment_ids)} best experiments")
            
        except Exception as e:
            print(f"Warning: Error during model cleanup: {e}")
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations"""
        # Filter successful experiments
        successful_results = [r for r in self.results if 'error' not in r and r.get('eval_metrics')]
        
        if not successful_results:
            print("No successful experiments to visualize")
            return
        
        # Create DataFrame for analysis
        data = []
        for result in successful_results:
            row = {}
            row.update(result['hyperparameters'])
            if result['eval_metrics']:
                row.update({f"eval_{k}": v for k, v in result['eval_metrics'].items()})
            if result['train_metrics']:
                row.update({f"train_{k}": v for k, v in result['train_metrics'].items()})
            row.update({f"system_{k}": v for k, v in result['system_metrics'].items()})
            row['experiment_id'] = result['experiment_id']
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Performance vs Hyperparameters
        self.plot_performance_vs_hyperparameters(df)
        
        # 2. System Resource Usage
        self.plot_system_metrics(df)
        
        # 3. Correlation Matrix
        self.plot_correlation_matrix(df)
        
        # 4. Best Performance Analysis
        self.plot_best_performance(df)
        
        # 5. Training Time vs Performance
        self.plot_time_vs_performance(df)
        
        print("All visualizations generated successfully!")
    
    def plot_performance_vs_hyperparameters(self, df):
        """Plot performance metrics against each hyperparameter"""
        hyperparams = ['hid_dim', 'max_diffusion_step', 'num_rnn_layers', 'k', 'hops', 'num_episodes']
        metrics = ['eval_mean_waiting_time', 'eval_mean_speed', 'eval_total_stopped']
        
        fig, axes = plt.subplots(len(metrics), len(hyperparams), figsize=(20, 12))
        fig.suptitle('Performance Metrics vs Hyperparameters', fontsize=16)
        
        for i, metric in enumerate(metrics):
            for j, hyperparam in enumerate(hyperparams):
                if metric in df.columns and hyperparam in df.columns:
                    sns.boxplot(data=df, x=hyperparam, y=metric, ax=axes[i, j])
                    axes[i, j].set_title(f'{metric} vs {hyperparam}')
                    axes[i, j].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'performance_vs_hyperparameters.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_system_metrics(self, df):
        """Plot system resource usage metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('System Resource Usage Analysis', fontsize=16)
        
        # Training time vs hyperparameters
        sns.scatterplot(data=df, x='hid_dim', y='system_train_time_seconds', 
                       size='max_diffusion_step', ax=axes[0, 0])
        axes[0, 0].set_title('Training Time vs Hidden Dimension')
        
        # Memory usage vs performance
        if 'eval_mean_waiting_time' in df.columns:
            sns.scatterplot(data=df, x='system_peak_memory_mb', y='eval_mean_waiting_time', 
                           hue='hid_dim', ax=axes[0, 1])
            axes[0, 1].set_title('Memory Usage vs Performance')
        
        # Total time distribution
        sns.histplot(data=df, x='system_total_time_seconds', ax=axes[1, 0])
        axes[1, 0].set_title('Total Experiment Time Distribution')
        
        # CPU usage
        sns.boxplot(data=df, x='hid_dim', y='system_final_cpu_percent', ax=axes[1, 1])
        axes[1, 1].set_title('CPU Usage by Hidden Dimension')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'system_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_correlation_matrix(self, df):
        """Plot correlation matrix of numeric variables"""
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Correlation Matrix: Hyperparameters, Performance, and System Metrics')
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_best_performance(self, df):
        """Plot analysis of best performing configurations"""
        if 'eval_mean_waiting_time' not in df.columns:
            return
        
        # Get top 5 performers (lowest waiting time)
        top_5 = df.nsmallest(5, 'eval_mean_waiting_time')
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Top 5 Best Performing Configurations', fontsize=16)
        
        # Bar plot of top 5 waiting times
        axes[0, 0].bar(range(len(top_5)), top_5['eval_mean_waiting_time'])
        axes[0, 0].set_title('Top 5 Mean Waiting Times')
        axes[0, 0].set_xlabel('Rank')
        axes[0, 0].set_ylabel('Mean Waiting Time')
        
        # Hyperparameter comparison for top 5
        hyperparams = ['hid_dim', 'max_diffusion_step', 'num_rnn_layers', 'k', 'hops']
        for i, hp in enumerate(hyperparams[:4]):
            if hp in top_5.columns:
                axes[0, 1].plot(range(len(top_5)), top_5[hp], marker='o', label=hp)
        axes[0, 1].set_title('Hyperparameters of Top 5')
        axes[0, 1].legend()
        axes[0, 1].set_xlabel('Rank')
        
        # Training time vs performance for top performers
        sns.scatterplot(data=top_5, x='system_train_time_seconds', y='eval_mean_waiting_time', 
                       s=100, ax=axes[1, 0])
        axes[1, 0].set_title('Training Time vs Performance (Top 5)')
        
        # Memory usage for top performers
        sns.barplot(data=top_5, x=top_5.index, y='system_peak_memory_mb', ax=axes[1, 1])
        axes[1, 1].set_title('Memory Usage (Top 5)')
        axes[1, 1].set_xlabel('Configuration')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'best_performance_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_time_vs_performance(self, df):
        """Plot training time vs performance trade-offs"""
        if 'eval_mean_waiting_time' not in df.columns:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training time vs performance
        sns.scatterplot(data=df, x='system_train_time_seconds', y='eval_mean_waiting_time', 
                       hue='hid_dim', size='max_diffusion_step', ax=axes[0])
        axes[0].set_title('Training Time vs Performance')
        axes[0].set_xlabel('Training Time (seconds)')
        axes[0].set_ylabel('Mean Waiting Time')
        
        # Efficiency score (performance / time)
        df['efficiency_score'] = 1 / (df['eval_mean_waiting_time'] * df['system_train_time_seconds'])
        top_efficient = df.nlargest(10, 'efficiency_score')
        
        sns.barplot(data=top_efficient, x=top_efficient.index, y='efficiency_score', ax=axes[1])
        axes[1].set_title('Top 10 Most Efficient Configurations')
        axes[1].set_xlabel('Configuration ID')
        axes[1].set_ylabel('Efficiency Score')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'time_vs_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self):
        """Generate a comprehensive text report"""
        successful_results = [r for r in self.results if 'error' not in r and r.get('eval_metrics')]
        
        report = []
        report.append("=" * 80)
        report.append("HYPERPARAMETER TUNING REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total experiments: {len(self.results)}")
        report.append(f"Successful experiments: {len(successful_results)}")
        report.append(f"Failed experiments: {len(self.results) - len(successful_results)}")
        report.append("")
        
        if successful_results:
            # Best performing configuration
            best_config = min(successful_results, key=lambda x: x['eval_metrics']['mean_waiting_time'])
            report.append("BEST PERFORMING CONFIGURATION:")
            report.append("-" * 40)
            report.append(f"Experiment ID: {best_config['experiment_id']}")
            report.append("Hyperparameters:")
            for param, value in best_config['hyperparameters'].items():
                report.append(f"  {param}: {value}")
            report.append("Performance Metrics:")
            for metric, value in best_config['eval_metrics'].items():
                report.append(f"  {metric}: {value:.4f}")
            report.append("")
            
            # Summary statistics
            data = []
            for result in successful_results:
                row = {}
                row.update(result['hyperparameters'])
                row.update(result['eval_metrics'])
                row.update(result['system_metrics'])
                data.append(row)
            
            df = pd.DataFrame(data)
            
            report.append("SUMMARY STATISTICS:")
            report.append("-" * 40)
            report.append(f"Mean waiting time - Mean: {df['mean_waiting_time'].mean():.4f}, Std: {df['mean_waiting_time'].std():.4f}")
            report.append(f"Mean speed - Mean: {df['mean_speed'].mean():.4f}, Std: {df['mean_speed'].std():.4f}")
            report.append(f"Training time - Mean: {df['train_time_seconds'].mean():.2f}s, Std: {df['train_time_seconds'].std():.2f}s")
            report.append(f"Memory usage - Mean: {df['peak_memory_mb'].mean():.2f}MB, Std: {df['peak_memory_mb'].std():.2f}MB")
            report.append("")
            
            # Hyperparameter insights
            report.append("HYPERPARAMETER INSIGHTS:")
            report.append("-" * 40)
            for param in ['hid_dim', 'max_diffusion_step', 'num_rnn_layers']:
                if param in df.columns:
                    best_values = df.loc[df['mean_waiting_time'].nsmallest(3).index, param].values
                    report.append(f"Best {param} values: {list(best_values)}")
        
        report_text = "\n".join(report)
        
        # Save report
        report_file = os.path.join(self.results_dir, 'hyperparameter_tuning_report.txt')
        with open(report_file, 'w') as f:
            f.write(report_text)
        
        print(f"Report saved to {report_file}")
        print("\nReport Summary:")
        print(report_text)

def main():
    """Main function to run hyperparameter tuning"""
    print("Starting DCRNN Hyperparameter Tuning...")
    
    tuner = None
    try:
        tuner = HyperparameterTuner()
        
        # Check initial system resources
        initial_memory = psutil.virtual_memory()
        if initial_memory.percent > 80:
            print(f"WARNING: High initial memory usage ({initial_memory.percent:.1f}%)")
            print("Consider closing other applications or reducing max_experiments")
        
        # Run hyperparameter search (limit to reasonable number for testing)
        tuner.run_hyperparameter_search(max_experiments=20)
        
        print("Hyperparameter tuning completed successfully!")
        print(f"Results saved in: {tuner.results_dir}")
        
    except KeyboardInterrupt:
        print("\nHyperparameter tuning interrupted by user (Ctrl+C)")
        if tuner and tuner.results:
            print("Saving partial results...")
            try:
                tuner.save_results()
                print(f"Partial results saved in: {tuner.results_dir}")
            except Exception as save_error:
                print(f"Error saving partial results: {save_error}")
    
    except Exception as e:
        print(f"\nError during hyperparameter tuning: {e}")
        if tuner and tuner.results:
            print("Attempting to save partial results...")
            try:
                tuner.save_results()
                print(f"Partial results saved in: {tuner.results_dir}")
            except Exception as save_error:
                print(f"Error saving partial results: {save_error}")
        raise  # Re-raise the original exception for debugging
    
    finally:
        # Final cleanup
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass

if __name__ == "__main__":
    main() 