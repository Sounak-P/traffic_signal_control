import os
import sys
import random
import numpy as np
import glob
import pandas as pd
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

import gymnasium as gym
from stable_baselines3 import DQN
from sumo_rl import SumoEnvironment

# Set seeds for reproducibility
RANDOM_SEED = 42
def set_seeds(seed=RANDOM_SEED):
    """Set seeds for reproducible results"""
    random.seed(seed)
    np.random.seed(seed)

# Configuration - Modify these paths for different networks/routes
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'static_101-Barcelona.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'a-101-Barcelona.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'dqn_inference_result')
BASELINE_OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'dqn_baseline_result_static')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'dqn_barcelona101.zip')

# Inference configuration
NUM_INFERENCE_EPISODES = 5  # Number of episodes to run for inference
USE_GUI = False  # Set to True to visualize inference with SUMO GUI
INFERENCE_SECONDS = 2000  # Simulation time for each episode
USE_DETERMINISTIC_ACTIONS = True  # Set to True for deterministic actions (recommended for inference)
RUN_BASELINE_COMPARISON = True  # Set to True to run baseline static control comparison

print("=== DQN Traffic Signal Control - Inference with Baseline Comparison ===")
print(f"Random seed: {RANDOM_SEED}")
print(f"Network file: {NET_FILE}")
print(f"Route file: {ROUTE_FILE}")
print(f"Model path: {MODEL_PATH}")
print(f"GUI enabled: {USE_GUI}")
print(f"Deterministic actions: {USE_DETERMINISTIC_ACTIONS}")
print(f"Baseline comparison: {RUN_BASELINE_COMPARISON}")

# Set seeds for reproducibility
set_seeds(RANDOM_SEED)

# Validate that network, route, and model files exist
if not os.path.exists(NET_FILE):
    raise FileNotFoundError(f"Network file not found: {NET_FILE}")
if not os.path.exists(ROUTE_FILE):
    raise FileNotFoundError(f"Route file not found: {ROUTE_FILE}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

# Create results directory
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

class SingleAgentWrapper(gym.Wrapper):
    """Wrapper to convert multi-agent SumoEnvironment to single-agent for stable-baselines3."""
    
    def __init__(self, env):
        super().__init__(env)
        # Get the first (and only) traffic signal ID
        self.ts_id = env.ts_ids[0]
        # Set observation and action spaces for single agent
        self.observation_space = env.observation_space
        self.action_space = env.action_space
    
    def reset(self, **kwargs):
        obs_dict, info = self.env.reset(**kwargs)
        # Return only the observation for the single traffic signal
        return obs_dict[self.ts_id], info
    
    def step(self, action):
        # Convert single action to multi-agent format
        action_dict = {self.ts_id: action}
        obs_dict, rewards_dict, dones_dict, info = self.env.step(action_dict)
        
        # Convert back to single-agent format
        obs = obs_dict[self.ts_id]
        reward = rewards_dict[self.ts_id]
        terminated = dones_dict["__all__"]
        truncated = False  # SUMO environment doesn't use truncation
        
        return obs, reward, terminated, truncated, info

def create_environment(csv_name, use_gui=False, fixed_ts=False):
    """Create a SUMO environment with specified configuration"""
    env = SumoEnvironment(
        net_file=NET_FILE,
        route_file=ROUTE_FILE,
        out_csv_name=csv_name,
        use_gui=use_gui,
        num_seconds=INFERENCE_SECONDS,
        begin_time=100,
        yellow_time=4,
        min_green=5,
        max_green=60,
        fixed_ts=fixed_ts,
        reward_fn="diff-waiting-time",
        add_system_info=True,
        add_per_agent_info=True
    )
    return SingleAgentWrapper(env)

def find_csv_file(base_name):
    """Find the actual CSV file created by SUMO environment"""
    # SUMO creates files with pattern: base_name_conn{label}_ep{episode}.csv
    pattern = f"{base_name}_conn*_ep*.csv"
    matching_files = glob.glob(pattern)
    if matching_files:
        # Return the most recent file
        return max(matching_files, key=os.path.getctime)
    return None

def collect_additional_metrics(env):
    """Collect additional metrics during simulation"""
    try:
        # Get the base SUMO environment
        sumo_env = env.env
        sumo = sumo_env.sumo
        
        # Get vehicle information
        vehicles = sumo.vehicle.getIDList()
        num_vehicles = len(vehicles)
        
        if num_vehicles > 0:
            speeds = [sumo.vehicle.getSpeed(vehicle) for vehicle in vehicles]
            waiting_times = [sumo.vehicle.getWaitingTime(vehicle) for vehicle in vehicles]
            
            # Calculate congestion (vehicles with speed < 2 m/s)
            congested_vehicles = sum(1 for speed in speeds if speed < 2.0)
            congestion_ratio = congested_vehicles / num_vehicles if num_vehicles > 0 else 0
            
            # Calculate queue length (vehicles with speed < 0.5 m/s)
            queued_vehicles = sum(1 for speed in speeds if speed < 0.5)
            
            return {
                'num_vehicles': num_vehicles,
                'avg_speed': np.mean(speeds),
                'avg_waiting_time': np.mean(waiting_times),
                'queue_length': queued_vehicles,
                'congestion_ratio': congestion_ratio,
                'stopped_vehicles': sum(1 for speed in speeds if speed < 0.1)
            }
        else:
            return {
                'num_vehicles': 0,
                'avg_speed': 0,
                'avg_waiting_time': 0,
                'queue_length': 0,
                'congestion_ratio': 0,
                'stopped_vehicles': 0
            }
    except Exception as e:
        print(f"Warning: Could not collect additional metrics: {e}")
        return {}

def run_baseline_inference(num_episodes=5):
    """
    Run baseline inference with static traffic signal control
    """
    print(f"\n=== Running Baseline (Static Control) Inference ===")
    print(f"Episodes: {num_episodes}")
    
    # Set seed before creating environment
    set_seeds(RANDOM_SEED)
    
    # Create environment with static traffic signals (fixed_ts=True)
    baseline_env = create_environment(BASELINE_OUTPUT_CSV, use_gui=False, fixed_ts=True)
    
    baseline_rewards = []
    baseline_episode_lengths = []
    baseline_metrics_history = []
    
    for episode in range(num_episodes):
        print(f"Baseline Episode {episode + 1}/{num_episodes}")
        
        # Reset environment with fixed seed for reproducibility
        obs, info = baseline_env.reset(seed=RANDOM_SEED + episode)
        
        episode_reward = 0.0
        done = False
        timestep = 0
        episode_metrics = []
        
        while not done:
            # For baseline, we use no-op action (action 0)
            action = 0
            
            obs, reward, terminated, truncated, info = baseline_env.step(action)
            
            # Collect additional metrics
            additional_metrics = collect_additional_metrics(baseline_env)
            episode_metrics.append(additional_metrics)
            
            # Accumulate rewards
            episode_reward += reward
            timestep += 1
            
            # Check if done
            done = terminated or truncated
        
        baseline_rewards.append(episode_reward)
        baseline_episode_lengths.append(timestep)
        baseline_metrics_history.append(episode_metrics)
        print(f"Baseline Episode {episode + 1} finished: {timestep} timesteps, Total reward: {episode_reward:.2f}")
    
    # Force save CSV by calling reset one more time
    baseline_env.reset()
    baseline_env.close()
    
    avg_reward = np.mean(baseline_rewards)
    avg_length = np.mean(baseline_episode_lengths)
    
    print(f"\n=== Baseline Results Summary ===")
    print(f"Average reward: {avg_reward:.2f} ± {np.std(baseline_rewards):.2f}")
    print(f"Average episode length: {avg_length:.2f} ± {np.std(baseline_episode_lengths):.2f}")
    
    # Find and report the actual CSV file
    csv_file = find_csv_file(BASELINE_OUTPUT_CSV)
    if csv_file:
        print(f"Results saved to: {csv_file}")
    else:
        print(f"Warning: Could not find CSV file for baseline results")
    
    return {
        'rewards': baseline_rewards,
        'episode_lengths': baseline_episode_lengths,
        'avg_reward': avg_reward,
        'avg_length': avg_length,
        'metrics_history': baseline_metrics_history,
        'csv_file': csv_file
    }

def run_dqn_inference(model, num_episodes=5):
    """
    Run DQN inference with the trained model
    """
    print(f"\n=== Running DQN Inference ===")
    print(f"Episodes: {num_episodes}")
    print(f"Action selection: {'Deterministic (argmax)' if USE_DETERMINISTIC_ACTIONS else 'Stochastic (sampling)'}")
    
    # Set seed before creating environment
    set_seeds(RANDOM_SEED)
    
    # Create environment for DQN inference
    dqn_env = create_environment(OUTPUT_CSV, use_gui=USE_GUI, fixed_ts=False)
    
    dqn_rewards = []
    dqn_episode_lengths = []
    dqn_metrics_history = []
    
    for episode in range(num_episodes):
        print(f"DQN Episode {episode + 1}/{num_episodes}")
        
        # Reset environment with fixed seed for reproducibility
        obs, info = dqn_env.reset(seed=RANDOM_SEED + episode)
        
        episode_reward = 0.0
        done = False
        timestep = 0
        episode_metrics = []
        
        while not done:
            # Get action from trained DQN model
            action, _states = model.predict(obs, deterministic=USE_DETERMINISTIC_ACTIONS)
            
            obs, reward, terminated, truncated, info = dqn_env.step(action)
            
            # Collect additional metrics
            additional_metrics = collect_additional_metrics(dqn_env)
            episode_metrics.append(additional_metrics)
            
            # Accumulate rewards
            episode_reward += reward
            timestep += 1
            
            # Check if done
            done = terminated or truncated
        
        dqn_rewards.append(episode_reward)
        dqn_episode_lengths.append(timestep)
        dqn_metrics_history.append(episode_metrics)
        print(f"DQN Episode {episode + 1} finished: {timestep} timesteps, Total reward: {episode_reward:.2f}")
    
    # Force save CSV by calling reset one more time
    dqn_env.reset()
    dqn_env.close()
    
    avg_reward = np.mean(dqn_rewards)
    avg_length = np.mean(dqn_episode_lengths)
    
    print(f"\n=== DQN Results Summary ===")
    print(f"Average reward: {avg_reward:.2f} ± {np.std(dqn_rewards):.2f}")
    print(f"Average episode length: {avg_length:.2f} ± {np.std(dqn_episode_lengths):.2f}")
    
    # Find and report the actual CSV file
    csv_file = find_csv_file(OUTPUT_CSV)
    if csv_file:
        print(f"Results saved to: {csv_file}")
    else:
        print(f"Warning: Could not find CSV file for DQN results")
    
    return {
        'rewards': dqn_rewards,
        'episode_lengths': dqn_episode_lengths,
        'avg_reward': avg_reward,
        'avg_length': avg_length,
        'metrics_history': dqn_metrics_history,
        'csv_file': csv_file
    }

def analyze_csv_metrics(csv_file, label):
    """
    Analyze metrics from CSV output file
    """
    if not csv_file or not os.path.exists(csv_file):
        print(f"Warning: CSV file {csv_file} not found")
        return None
    
    try:
        df = pd.read_csv(csv_file)
        print(f"\n=== CSV Analysis for {label} ===")
        print(f"CSV file: {csv_file}")
        print(f"Number of timesteps: {len(df)}")
        print(f"Available columns: {list(df.columns)}")
        
        # Calculate comprehensive metrics
        metrics = {}
        
        # System-level metrics
        if 'system_mean_speed' in df.columns:
            metrics['avg_speed'] = df['system_mean_speed'].mean()
            metrics['min_speed'] = df['system_mean_speed'].min()
            metrics['max_speed'] = df['system_mean_speed'].max()
        
        if 'system_mean_waiting_time' in df.columns:
            metrics['avg_waiting_time'] = df['system_mean_waiting_time'].mean()
            metrics['max_waiting_time'] = df['system_mean_waiting_time'].max()
        
        if 'system_total_stopped' in df.columns:
            metrics['avg_stopped_cars'] = df['system_total_stopped'].mean()
            metrics['max_stopped_cars'] = df['system_total_stopped'].max()
        
        if 'system_total_waiting_time' in df.columns:
            metrics['total_waiting_time'] = df['system_total_waiting_time'].mean()
        
        # Agent-level metrics
        if 'agents_total_stopped' in df.columns:
            metrics['avg_queue_length'] = df['agents_total_stopped'].mean()
            metrics['max_queue_length'] = df['agents_total_stopped'].max()
        
        if 'agents_total_accumulated_waiting_time' in df.columns:
            metrics['total_accumulated_waiting'] = df['agents_total_accumulated_waiting_time'].mean()
        
        # Calculate congestion metric (high waiting time indicates congestion)
        if 'system_mean_waiting_time' in df.columns:
            # Congestion ratio: percentage of time with high waiting time (>30 seconds)
            high_waiting_steps = (df['system_mean_waiting_time'] > 30).sum()
            metrics['congestion_ratio'] = high_waiting_steps / len(df) if len(df) > 0 else 0
        
        # Calculate throughput (inverse of waiting time)
        if 'system_mean_waiting_time' in df.columns and metrics.get('avg_waiting_time', 0) > 0:
            metrics['throughput_efficiency'] = 1 / metrics['avg_waiting_time']
        
        print(f"\n=== {label} Traffic Metrics ===")
        for metric, value in metrics.items():
            if value is not None:
                print(f"{metric}: {value:.2f}")
            else:
                print(f"{metric}: Not available")
                
        return metrics
        
    except Exception as e:
        print(f"Error analyzing CSV file {csv_file}: {e}")
        return None

def analyze_runtime_metrics(metrics_history, label):
    """
    Analyze runtime metrics collected during simulation
    """
    if not metrics_history:
        return None
    
    # Aggregate metrics across all episodes
    all_metrics = []
    for episode_metrics in metrics_history:
        all_metrics.extend(episode_metrics)
    
    if not all_metrics:
        return None
    
    # Calculate averages
    runtime_metrics = {}
    metric_keys = all_metrics[0].keys() if all_metrics else []
    
    for key in metric_keys:
        values = [m.get(key, 0) for m in all_metrics if m.get(key) is not None]
        if values:
            runtime_metrics[f'runtime_{key}'] = np.mean(values)
    
    print(f"\n=== {label} Runtime Metrics ===")
    for metric, value in runtime_metrics.items():
        print(f"{metric}: {value:.2f}")
    
    return runtime_metrics

def compare_results(baseline_metrics, dqn_metrics, baseline_runtime=None, dqn_runtime=None):
    """
    Compare baseline and DQN results with comprehensive metrics
    """
    if baseline_metrics is None or dqn_metrics is None:
        print("Cannot compare results - missing metrics")
        return
    
    print(f"\n{'='*80}")
    print(f"{'COMPREHENSIVE PERFORMANCE COMPARISON':^80}")
    print(f"{'='*80}")
    
    # Map of metrics and whether higher is better
    metric_config = {
        'avg_speed': {'higher_better': True, 'unit': 'm/s', 'description': 'Average Speed'},
        'avg_waiting_time': {'higher_better': False, 'unit': 's', 'description': 'Average Waiting Time'},
        'avg_queue_length': {'higher_better': False, 'unit': 'vehicles', 'description': 'Average Queue Length'},
        'avg_stopped_cars': {'higher_better': False, 'unit': 'vehicles', 'description': 'Average Stopped Cars'},
        'total_waiting_time': {'higher_better': False, 'unit': 's', 'description': 'Total Waiting Time'},
        'congestion_ratio': {'higher_better': False, 'unit': '%', 'description': 'Congestion Ratio'},
        'throughput_efficiency': {'higher_better': True, 'unit': '1/s', 'description': 'Throughput Efficiency'},
        'max_waiting_time': {'higher_better': False, 'unit': 's', 'description': 'Maximum Waiting Time'},
        'max_stopped_cars': {'higher_better': False, 'unit': 'vehicles', 'description': 'Peak Stopped Cars'},
    }
    
    print(f"{'Metric':<25} {'Baseline':<15} {'DQN':<15} {'Improvement':<15} {'Status':<10}")
    print(f"{'-'*85}")
    
    improvements = {}
    
    for metric, config in metric_config.items():
        baseline_val = baseline_metrics.get(metric)
        dqn_val = dqn_metrics.get(metric)
        
        if baseline_val is not None and dqn_val is not None and baseline_val != 0:
            if config['higher_better']:
                improvement = ((dqn_val - baseline_val) / abs(baseline_val)) * 100
            else:
                improvement = ((baseline_val - dqn_val) / abs(baseline_val)) * 100
            
            improvements[metric] = improvement
            improvement_str = f"{improvement:+.1f}%"
            status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
            
            print(f"{config['description']:<25} {baseline_val:<15.2f} {dqn_val:<15.2f} {improvement_str:<15} {status:<10}")
        else:
            print(f"{config['description']:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
    
    # Runtime metrics comparison
    if baseline_runtime and dqn_runtime:
        print(f"\n{'RUNTIME METRICS COMPARISON':^80}")
        print(f"{'-'*80}")
        
        runtime_config = {
            'runtime_num_vehicles': {'higher_better': False, 'description': 'Average Vehicles in Network'},
            'runtime_avg_speed': {'higher_better': True, 'description': 'Runtime Average Speed'},
            'runtime_avg_waiting_time': {'higher_better': False, 'description': 'Runtime Average Waiting Time'},
            'runtime_queue_length': {'higher_better': False, 'description': 'Runtime Queue Length'},
            'runtime_congestion_ratio': {'higher_better': False, 'description': 'Runtime Congestion Ratio'},
            'runtime_stopped_vehicles': {'higher_better': False, 'description': 'Runtime Stopped Vehicles'},
        }
        
        for metric, config in runtime_config.items():
            baseline_val = baseline_runtime.get(metric)
            dqn_val = dqn_runtime.get(metric)
            
            if baseline_val is not None and dqn_val is not None and baseline_val != 0:
                if config['higher_better']:
                    improvement = ((dqn_val - baseline_val) / abs(baseline_val)) * 100
                else:
                    improvement = ((baseline_val - dqn_val) / abs(baseline_val)) * 100
                
                improvement_str = f"{improvement:+.1f}%"
                status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
                
                print(f"{config['description']:<25} {baseline_val:<15.2f} {dqn_val:<15.2f} {improvement_str:<15} {status:<10}")
    
    print(f"{'-'*85}")
    print("Legend: ✓ = Improved, ✗ = Degraded, ~ = Similar, + = Better, - = Worse")
    
    # Summary
    positive_improvements = [imp for imp in improvements.values() if imp > 1]
    if positive_improvements:
        avg_improvement = np.mean(positive_improvements)
        print(f"\nOverall Performance: {len(positive_improvements)}/{len(improvements)} metrics improved")
        print(f"Average improvement in improved metrics: {avg_improvement:.1f}%")
    
    return improvements

# === MAIN EXECUTION ===
if __name__ == "__main__":
    
    # Load the trained DQN model
    print(f"\n=== Loading Trained DQN Model ===")
    print(f"Model path: {MODEL_PATH}")
    
    try:
        dqn_model = DQN.load(MODEL_PATH)
        print("✓ DQN model loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading DQN model: {e}")
        print("Please ensure the model file exists and is compatible.")
        sys.exit(1)
    
    # 1. Run baseline inference (static traffic signals)
    baseline_results = None
    if RUN_BASELINE_COMPARISON:
        baseline_results = run_baseline_inference(NUM_INFERENCE_EPISODES)
    
    # 2. Run DQN inference
    print(f"\n=== Starting DQN Inference with {NUM_INFERENCE_EPISODES} Episodes ===")
    if USE_GUI:
        print("SUMO GUI will open - you can watch the traffic simulation in real-time!")
        print("The trained DQN model is controlling the traffic light.")
    
    # Reset seeds before DQN inference
    set_seeds(RANDOM_SEED)
    
    try:
        dqn_results = run_dqn_inference(dqn_model, NUM_INFERENCE_EPISODES)
        
        print("\n=== DQN Inference Completed Successfully ===")
        
        # 3. Analyze and compare results
        if RUN_BASELINE_COMPARISON and baseline_results is not None:
            print(f"\n{'='*80}")
            print(f"{'EXPERIMENT SUMMARY':^80}")
            print(f"{'='*80}")
            
            print(f"\nBaseline (Static Control):")
            print(f"  Average Reward: {baseline_results['avg_reward']:.2f}")
            print(f"  Average Episode Length: {baseline_results['avg_length']:.2f}")
            
            print(f"\nDQN (Trained Model):")
            print(f"  Average Reward: {dqn_results['avg_reward']:.2f}")
            print(f"  Average Episode Length: {dqn_results['avg_length']:.2f}")
            
            # Calculate reward improvement
            if baseline_results['avg_reward'] != 0:
                reward_improvement = ((dqn_results['avg_reward'] - baseline_results['avg_reward']) / 
                                    abs(baseline_results['avg_reward'])) * 100
                print(f"\nReward Improvement: {reward_improvement:+.1f}%")
            
            # Analyze CSV metrics
            print(f"\n=== Detailed Traffic Metrics Analysis ===")
            baseline_csv_metrics = analyze_csv_metrics(baseline_results.get('csv_file'), "Baseline")
            dqn_csv_metrics = analyze_csv_metrics(dqn_results.get('csv_file'), "DQN")
            
            # Analyze runtime metrics
            baseline_runtime_metrics = analyze_runtime_metrics(baseline_results.get('metrics_history'), "Baseline")
            dqn_runtime_metrics = analyze_runtime_metrics(dqn_results.get('metrics_history'), "DQN")
            
            # Compare the metrics
            improvements = compare_results(baseline_csv_metrics, dqn_csv_metrics, 
                                         baseline_runtime_metrics, dqn_runtime_metrics)
            
        else:
            # Just show DQN results
            print("\n=== DQN Performance Summary ===")
            print(f"Average Reward: {dqn_results['avg_reward']:.2f}")
            print(f"Average Episode Length: {dqn_results['avg_length']:.1f} steps")
            
            # Analyze DQN CSV metrics only
            dqn_csv_metrics = analyze_csv_metrics(dqn_results.get('csv_file'), "DQN")
            dqn_runtime_metrics = analyze_runtime_metrics(dqn_results.get('metrics_history'), "DQN")
    
    except Exception as e:
        print(f"\nERROR during inference: {e}")
        print("Check that your model is compatible with the current network/route configuration.")
        import traceback
        traceback.print_exc()
        
    finally:
        print(f"\n{'='*80}")
        print(f"{'INFERENCE SCRIPT COMPLETED':^80}")
        print(f"{'='*80}")
        print(f"Random seed used: {RANDOM_SEED}")
        print("Results are reproducible using the same seed.")
        if RUN_BASELINE_COMPARISON:
            baseline_csv = baseline_results.get('csv_file') if baseline_results else "Not found"
            print(f"Baseline results: {baseline_csv}")
        dqn_csv = dqn_results.get('csv_file') if 'dqn_results' in locals() else "Not found"
        print(f"DQN results: {dqn_csv}") 