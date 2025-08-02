import os
import sys
import random
import numpy as np
import glob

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
import pandas as pd

# Set seeds for reproducibility
RANDOM_SEED = 42
def set_seeds(seed=RANDOM_SEED):
    """Set seeds for reproducible results"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# Configuration - Modify these paths for different networks/routes
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'static_101-Barcelona.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'a-101-Barcelona.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'inference_result_dcrnn')
BASELINE_OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'baseline_result_static')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models','Barcelona101')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Inference configuration
NUM_INFERENCE_EPISODES = 5  # Number of episodes to run for inference
USE_GUI = False  # Set to True to visualize inference with SUMO GUI (disabled for faster comparison)
INFERENCE_SECONDS = 2000  # Simulation time for each episode
USE_DETERMINISTIC_ACTIONS = False  # CRITICAL: Set to False to use same action selection as training
RUN_BASELINE_COMPARISON = True  # Set to True to run baseline static control comparison

print("=== DCRNN Traffic Signal Control - Inference with Baseline Comparison ===")
print(f"Random seed: {RANDOM_SEED}")
print(f"Network file: {NET_FILE}")
print(f"Route file: {ROUTE_FILE}")
print(f"Model directory: {MODEL_DIR}")
print(f"Device: {DEVICE}")
print(f"GUI enabled: {USE_GUI}")
print(f"Deterministic actions: {USE_DETERMINISTIC_ACTIONS}")
print(f"Baseline comparison: {RUN_BASELINE_COMPARISON}")

# Set seeds for reproducibility
set_seeds(RANDOM_SEED)

# Validate that network and route files exist
if not os.path.exists(NET_FILE):
    raise FileNotFoundError(f"Network file not found: {NET_FILE}")
if not os.path.exists(ROUTE_FILE):
    raise FileNotFoundError(f"Route file not found: {ROUTE_FILE}")
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

def create_environment(csv_name, use_gui=False, fixed_ts=True):
    """Create a SUMO environment with specified configuration"""
    return sumo_rl.parallel_env(
        net_file=NET_FILE,
        route_file=ROUTE_FILE,
        out_csv_name=csv_name,
        use_gui=use_gui,
        num_seconds=INFERENCE_SECONDS,
        begin_time=100,
        fixed_ts=fixed_ts,
        reward_fn="weighted_wait_queue",
        add_system_info=True,
        add_per_agent_info=True
    )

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
        sumo_env = env.aec_env.env.env.env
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
        obs, _ = baseline_env.reset(seed=RANDOM_SEED + episode)
        
        episode_reward = 0.0
        done = False
        timestep = 0
        episode_metrics = []
        
        while not done:
            # For baseline, we don't need to take any actions - traffic signals are static
            # Use no-op actions (action 0 for all agents)
            actions = {agent: 0 for agent in baseline_env.agents}
            
            observations, rewards, terminations, truncations, infos = baseline_env.step(actions)
            
            # Collect additional metrics
            additional_metrics = collect_additional_metrics(baseline_env)
            episode_metrics.append(additional_metrics)
            
            # Accumulate rewards
            episode_reward += sum(rewards.values())
            timestep += 1
            
            # Check if done
            done = all(terminations.values()) or all(truncations.values())
        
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

# Create environment for inference with GUI
print("\n=== Setting up DCRNN Inference Environment ===")
set_seeds(RANDOM_SEED)  # Reset seed before environment creation
inference_env = create_environment(OUTPUT_CSV, use_gui=USE_GUI, fixed_ts=True)

# Build graph representation from the environment
print("Building graph representation...")
traffic_signals = [ts for _, ts in inference_env.aec_env.env.env.env.traffic_signals.items()]
max_lanes = max(len(ts.lanes) for ts in traffic_signals)  # max incoming lanes
max_green_phases = max(ts.num_green_phases for ts in traffic_signals)
ts_phases = [ts.num_green_phases for ts in traffic_signals]
feature_size = 2*max_lanes
hid_dim = 128
num_virtual_nodes = 2  # incoming/outgoing
max_diffusion_step = 5
num_rnn_layers = 1
filter_type="dual_random_walk"

ts_indx, num_nodes, lanes_index, adj_list, incoming_lane_ts, outgoing_lane_ts = construct_graph_representation(traffic_signals)
action_mask = create_action_mask(num_nodes, max_green_phases, ts_phases)

k = 5
hops = 2

# DCRNN model arguments
model_args = {
    # global graph structure
    "ts_indx": ts_indx,
    "adj_list": adj_list,  # np.array [|E|, 2]
    "num_nodes": num_nodes,
    # architecture
    "max_diffusion_step": max_diffusion_step,
    "max_green_phases": max_green_phases,
    "feat_dim": feature_size,
    "output_features": max_green_phases,
    "hid_dim": hid_dim,
    "mask": action_mask,
    "num_rnn_layers": num_rnn_layers,
    "filter_type": filter_type
}

# Initialize PGMultiAgent (this creates the model architecture)
print("Initializing DCRNN models...")
PGMultiAgent_inference = PGMultiAgent(k, hops, model_args, DEVICE)

# Validate that trained models exist for all traffic signals
print("\n=== Validating Trained Models ===")
missing_models = []
for ts_id in ts_indx.keys():
    model_path = os.path.join(MODEL_DIR, f"{ts_id}_model_dcrnn.pth")
    if os.path.exists(model_path):
        print(f"✓ Found model for {ts_id}: {model_path}")
    else:
        missing_models.append(ts_id)
        print(f"✗ Missing model for {ts_id}: {model_path}")

if missing_models:
    print(f"\nERROR: Missing trained models for: {missing_models}")
    print("Please ensure all required models are trained and saved in the models directory.")
    print("Model naming convention: {traffic_signal_id}_model_dcrnn.pth")
    exit(1)

print(f"\n✓ All {len(ts_indx)} required models found!")

# Load the trained models
print("\n=== Loading Trained Models ===")
PGMultiAgent_inference.load_model(MODEL_DIR)

# Override the evaluate method to use correct action selection
def corrected_evaluate(agent, env, num_episodes=10, deterministic=False):
    """
    Evaluate the trained models with corrected action selection
    """
    print(f"\n=== Starting DCRNN Inference/Evaluation for {num_episodes} episodes ===")
    print(f"Action selection: {'Deterministic (argmax)' if deterministic else 'Stochastic (sampling) - same as training'}")
    
    # Fix: Initialize with agent names from ts_indx (consistent naming)
    total_rewards = {agent_name: [] for agent_name in agent.ts_indx.keys()}
    episode_lengths = []
    episode_total_rewards = []
    dcrnn_metrics_history = []
    
    # Set all models to evaluation mode
    for model in agent.models.values():
        model.eval()
        
    # Use torch.no_grad() for efficiency, but allow sampling during inference
    with torch.no_grad():
        for episode in range(num_episodes):
            print(f"DCRNN Episode {episode + 1}/{num_episodes}")
            
            # Reset with fixed seed for reproducibility
            obs, _ = env.reset(seed=RANDOM_SEED + episode)
            
            # Reset observation history
            agent.last_k_observations = {ts: [] for ts in agent.ts_indx.keys()}
            agent.update(obs)
            
            # Fix: Initialize episode rewards with ts_indx keys
            episode_rewards = {agent_name: 0.0 for agent_name in agent.ts_indx.keys()}
            episode_total_reward = 0.0
            sumo_env = env.aec_env.env.env.env
            sumo_env.fixed_ts = True  # Start with warmup phase
            max_lanes = max(len(ts.lanes) for ts in sumo_env.traffic_signals.values())
            
            done = False
            it = 0
            episode_metrics = []
            
            while not done:
                # Warmup phase with default traffic light control
                if it < agent.k:
                    obs, _, _, _, _ = env.step(agent.no_op)
                    agent.update(obs)
                    it += 1
                    continue
                
                # Switch to RL control after warmup
                if it == agent.k:
                    sumo_env.fixed_ts = False
                    for _, ts in sumo_env.traffic_signals.items():
                        ts.run_rl_agents()
                
                it += 1
                actions = {}
                
                # Get actions from trained models
                for agent_name in env.agents:
                    if agent_name in agent.ts_indx:  # Ensure agent exists in our model
                        agent_idx = agent.ts_indx[agent_name]
                        
                        # Create local graph
                        agents_features, subgraph_nodes, subgraph_edge_index = agent.create_local_graph(
                            agent_name, max_lanes
                        )
                        agents_features = agents_features.unsqueeze(1).to(agent.device)
                        subgraph_nodes = subgraph_nodes.to(agent.device)
                        initial_hidden_state = torch.zeros((agent.num_rnn_layers, 1, subgraph_nodes.size(0) * agent.hid_dim), device=agent.device)
                        
                        # Get action from trained model
                        model = agent.models[agent_name]
                        logits = model(agents_features, initial_hidden_state, agent_idx, subgraph_nodes).squeeze(0)
                        
                        # FIXED: Use same action selection as training
                        if deterministic:
                            # Deterministic action (can be useful for reproducible results)
                            action = torch.argmax(logits).item()
                        else:
                            # Stochastic action (same as training) - THIS IS THE FIX
                            dist = torch.distributions.Categorical(logits=logits)
                            action = dist.sample().item()
                        
                        actions[agent_name] = action
                    else:
                        # Default action for unknown agents
                        actions[agent_name] = 0
                
                # Step environment
                observations, rewards, terminations, truncations, infos = env.step(actions)
                agent.update(observations)
                
                # Collect additional metrics
                additional_metrics = collect_additional_metrics(env)
                episode_metrics.append(additional_metrics)
                
                # Fix: Accumulate rewards only for known agents
                for agent_name in env.agents:
                    if agent_name in episode_rewards:
                        episode_rewards[agent_name] += float(rewards[agent_name])
                
                # Accumulate total episode reward
                episode_total_reward += sum(rewards.values())
                
                # Check if done
                done = all(terminations.values()) or all(truncations.values())
            
            # Store episode results
            episode_lengths.append(it)
            episode_total_rewards.append(episode_total_reward)
            dcrnn_metrics_history.append(episode_metrics)
            for agent_name in agent.ts_indx.keys():
                if agent_name in episode_rewards:
                    total_rewards[agent_name].append(episode_rewards[agent_name])
                else:
                    total_rewards[agent_name].append(0.0)  # Default if agent not found
            
            print(f"DCRNN Episode {episode + 1} finished after {it} timesteps, Total reward: {episode_total_reward:.2f}")
    
    # Force save CSV by calling reset one more time
    env.reset()
    
    # Fix: Calculate and print statistics with proper error handling
    print(f"\n=== DCRNN Results Summary ===")
    print(f"Episodes evaluated: {num_episodes}")
    print(f"Average episode length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    
    overall_reward = 0.0
    for agent_name in agent.ts_indx.keys():
        if agent_name in total_rewards and len(total_rewards[agent_name]) > 0:
            rewards_array = np.array(total_rewards[agent_name])
            if len(rewards_array) > 0 and not np.isnan(rewards_array).all():
                mean_reward = np.mean(rewards_array)
                std_reward = np.std(rewards_array) if len(rewards_array) > 1 else 0.0
                overall_reward += mean_reward
                print(f"Agent {agent_name}: Mean reward = {mean_reward:.2f} ± {std_reward:.2f}")
            else:
                print(f"Agent {agent_name}: No valid rewards collected")
        else:
            print(f"Agent {agent_name}: No reward data")
    
    print(f"Total system reward: {overall_reward:.2f}")
    print(f"Average total episode reward: {np.mean(episode_total_rewards):.2f} ± {np.std(episode_total_rewards):.2f}")
    
    # Find the actual CSV file
    csv_file = find_csv_file(OUTPUT_CSV)
    if csv_file:
        print(f"DCRNN results saved to: {csv_file}")
    else:
        print(f"Warning: Could not find CSV file for DCRNN results")
    
    return {
        'agent_rewards': total_rewards, 
        'episode_lengths': episode_lengths,
        'total_rewards': episode_total_rewards,
        'avg_reward': np.mean(episode_total_rewards),
        'avg_length': np.mean(episode_lengths),
        'metrics_history': dcrnn_metrics_history,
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

def compare_results(baseline_metrics, dcrnn_metrics, baseline_runtime=None, dcrnn_runtime=None):
    """
    Compare baseline and DCRNN results with comprehensive metrics
    """
    if baseline_metrics is None or dcrnn_metrics is None:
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
    
    print(f"{'Metric':<25} {'Baseline':<15} {'DCRNN':<15} {'Improvement':<15} {'Status':<10}")
    print(f"{'-'*85}")
    
    improvements = {}
    
    for metric, config in metric_config.items():
        baseline_val = baseline_metrics.get(metric)
        dcrnn_val = dcrnn_metrics.get(metric)
        
        if baseline_val is not None and dcrnn_val is not None and baseline_val != 0:
            if config['higher_better']:
                improvement = ((dcrnn_val - baseline_val) / abs(baseline_val)) * 100
            else:
                improvement = ((baseline_val - dcrnn_val) / abs(baseline_val)) * 100
            
            improvements[metric] = improvement
            improvement_str = f"{improvement:+.1f}%"
            status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
            
            print(f"{config['description']:<25} {baseline_val:<15.2f} {dcrnn_val:<15.2f} {improvement_str:<15} {status:<10}")
        else:
            print(f"{config['description']:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
    
    # Runtime metrics comparison
    if baseline_runtime and dcrnn_runtime:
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
            dcrnn_val = dcrnn_runtime.get(metric)
            
            if baseline_val is not None and dcrnn_val is not None and baseline_val != 0:
                if config['higher_better']:
                    improvement = ((dcrnn_val - baseline_val) / abs(baseline_val)) * 100
                else:
                    improvement = ((baseline_val - dcrnn_val) / abs(baseline_val)) * 100
                
                improvement_str = f"{improvement:+.1f}%"
                status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
                
                print(f"{config['description']:<25} {baseline_val:<15.2f} {dcrnn_val:<15.2f} {improvement_str:<15} {status:<10}")
    
    print(f"{'-'*85}")
    print("Legend: ✓ = Improved, ✗ = Degraded, ~ = Similar, + = Better, - = Worse")
    
    # Summary
    positive_improvements = [imp for imp in improvements.values() if imp > 1]
    if positive_improvements:
        avg_improvement = np.mean(positive_improvements)
        print(f"\nOverall Performance: {len(positive_improvements)}/{len(improvements)} metrics improved")
        print(f"Average improvement in improved metrics: {avg_improvement:.1f}%")
    
    return improvements

# === RUN EXPERIMENTS ===

# 1. Run baseline inference (static traffic signals)
baseline_results = None
if RUN_BASELINE_COMPARISON:
    baseline_results = run_baseline_inference(NUM_INFERENCE_EPISODES)

# 2. Run DCRNN inference
print(f"\n=== Starting DCRNN Inference with {NUM_INFERENCE_EPISODES} Episodes ===")
if USE_GUI:
    print("SUMO GUI will open - you can watch the traffic simulation in real-time!")
    print("The trained DCRNN models are controlling the traffic lights.")

# Reset seeds before DCRNN inference
set_seeds(RANDOM_SEED)

try:
    dcrnn_results = corrected_evaluate(
        PGMultiAgent_inference, 
        inference_env, 
        num_episodes=NUM_INFERENCE_EPISODES,
        deterministic=USE_DETERMINISTIC_ACTIONS
    )
    
    print("\n=== DCRNN Inference Completed Successfully ===")
    
    # Close the environment
    inference_env.close()
    
    # 3. Analyze and compare results
    if RUN_BASELINE_COMPARISON and baseline_results is not None:
        print(f"\n{'='*80}")
        print(f"{'EXPERIMENT SUMMARY':^80}")
        print(f"{'='*80}")
        
        print(f"\nBaseline (Static Control):")
        print(f"  Average Reward: {baseline_results['avg_reward']:.2f}")
        print(f"  Average Episode Length: {baseline_results['avg_length']:.2f}")
        
        print(f"\nDCRNN (Trained Models):")
        print(f"  Average Reward: {dcrnn_results['avg_reward']:.2f}")
        print(f"  Average Episode Length: {dcrnn_results['avg_length']:.2f}")
        
        # Calculate reward improvement
        reward_improvement = ((dcrnn_results['avg_reward'] - baseline_results['avg_reward']) / 
                            abs(baseline_results['avg_reward'])) * 100
        print(f"\nReward Improvement: {reward_improvement:+.1f}%")
        
        # Analyze CSV metrics
        print(f"\n=== Detailed Traffic Metrics Analysis ===")
        baseline_csv_metrics = analyze_csv_metrics(baseline_results.get('csv_file'), "Baseline")
        dcrnn_csv_metrics = analyze_csv_metrics(dcrnn_results.get('csv_file'), "DCRNN")
        
        # Analyze runtime metrics
        baseline_runtime_metrics = analyze_runtime_metrics(baseline_results.get('metrics_history'), "Baseline")
        dcrnn_runtime_metrics = analyze_runtime_metrics(dcrnn_results.get('metrics_history'), "DCRNN")
        
        # Compare the metrics
        improvements = compare_results(baseline_csv_metrics, dcrnn_csv_metrics, 
                                     baseline_runtime_metrics, dcrnn_runtime_metrics)
        
    else:
        # Just show DCRNN results
        if dcrnn_results:
            print("\n=== DCRNN Performance Summary ===")
            total_system_reward = dcrnn_results['avg_reward']
            print(f"Average Total System Reward: {total_system_reward:.2f}")
            print(f"Average Episode Length: {dcrnn_results['avg_length']:.1f} steps")
        
        # Analyze DCRNN CSV metrics only
        dcrnn_csv_metrics = analyze_csv_metrics(dcrnn_results.get('csv_file'), "DCRNN")
        dcrnn_runtime_metrics = analyze_runtime_metrics(dcrnn_results.get('metrics_history'), "DCRNN")

except Exception as e:
    print(f"\nERROR during inference: {e}")
    print("Check that your models are compatible with the current network/route configuration.")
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
    dcrnn_csv = dcrnn_results.get('csv_file') if 'dcrnn_results' in locals() else "Not found"
    print(f"DCRNN results: {dcrnn_csv}")

