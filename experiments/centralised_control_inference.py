import os
import sys
import random
import numpy as np
import glob

# Get the project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

from sumo_rl.environment.env import SumoEnvironment
from sumo_rl.models.util import *
from sumo_rl.models.dcrnn_model import DCRNNEncoder, TLPhasePredictor, TSModel
from sumo_rl.agents.pg_single_agent import PGSingleAgent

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

# Configuration - Matching training code setup
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4_1.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'inference_result_centralised')
BASELINE_OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'baseline_result_centralised')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'dcrnn.pth')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model hyperparameters (matching training setup)
NUM_VIRTUAL_NODES = 2  # incoming/outgoing nodes
LEARNING_RATE = 0.001
HID_DIM = 128

# Inference configuration
NUM_INFERENCE_EPISODES = 5  # Number of episodes to run for inference
USE_GUI = False  # Set to True to visualize inference with SUMO GUI
INFERENCE_SECONDS = 3000  # Simulation time for each episode (matching training)
USE_DETERMINISTIC_ACTIONS = False  # Set to False to use same action selection as training
RUN_BASELINE_COMPARISON = True  # Set to True to run baseline static control comparison

print("=== Centralised DCRNN Traffic Signal Control - Inference with Baseline Comparison ===")
print(f"Random seed: {RANDOM_SEED}")
print(f"Network file: {NET_FILE}")
print(f"Route file: {ROUTE_FILE}")
print(f"Model path: {MODEL_PATH}")
print(f"Device: {DEVICE}")
print(f"GUI enabled: {USE_GUI}")
print(f"Deterministic actions: {USE_DETERMINISTIC_ACTIONS}")
print(f"Baseline comparison: {RUN_BASELINE_COMPARISON}")

# Set seeds for reproducibility
set_seeds(RANDOM_SEED)

# Validate that network, route files and model exist
if not os.path.exists(NET_FILE):
    raise FileNotFoundError(f"Network file not found: {NET_FILE}")
if not os.path.exists(ROUTE_FILE):
    raise FileNotFoundError(f"Route file not found: {ROUTE_FILE}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

def create_environment(csv_name, use_gui=False, fixed_ts=True):
    """Create a SUMO environment with specified configuration (matching training setup)"""
    return SumoEnvironment(
        net_file=NET_FILE,
        route_file=ROUTE_FILE,
        out_csv_name=csv_name,
        use_gui=use_gui,
        num_seconds=INFERENCE_SECONDS,
        begin_time=100,  # Matching training setup
        fixed_ts=fixed_ts,
        reward_fn="weighted_wait_queue",  # Matching training reward function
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
        # Get the SUMO environment
        sumo = env.sumo
        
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
            obs, rewards, dones, infos = baseline_env.step(action=None)
            
            # Collect additional metrics
            additional_metrics = collect_additional_metrics(baseline_env)
            episode_metrics.append(additional_metrics)
            
            # Accumulate rewards
            episode_reward += sum(rewards.values())
            timestep += 1
            
            # Check if done
            done = dones["__all__"]
        
        baseline_rewards.append(episode_reward)
        baseline_episode_lengths.append(timestep)
        baseline_metrics_history.append(episode_metrics)
        print(f"Baseline Episode {episode + 1} finished: {timestep} timesteps, Total reward: {episode_reward:.2f}")
    
    # Save CSV and close environment
    baseline_env.save_csv(baseline_env.out_csv_name, num_episodes)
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

def setup_inference_models():
    """Setup the inference models and environment (matching training setup)"""
    print("\n=== Setting up Centralised DCRNN Inference Environment ===")
    set_seeds(RANDOM_SEED)  # Reset seed before environment creation
    
    # Create environment for inference
    inference_env = create_environment(OUTPUT_CSV, use_gui=USE_GUI, fixed_ts=True)
    
    # Build graph representation from the environment (exactly matching training setup)
    print("Building graph representation...")
    traffic_signals = [ts for _, ts in inference_env.traffic_signals.items()]
    max_lanes = max(len(ts.lanes) for ts in traffic_signals)  # max incoming lanes
    max_green_phases = max(ts.num_green_phases for ts in traffic_signals)
    ts_phases = [ts.num_green_phases for ts in traffic_signals]
    
    ts_idx, num_nodes, lanes_index, adj_list, incoming_lane_ts, outgoing_lane_ts = construct_graph_representation(traffic_signals)
    
    adj_mx = construct_binary_adjacency_matrix(traffic_signals, num_virtual_nodes=NUM_VIRTUAL_NODES, inlane_ts=incoming_lane_ts, outlane_ts=outgoing_lane_ts)
    
    # Initialize models (exactly matching training setup)
    print("Initializing DCRNN models...")
    encoder = DCRNNEncoder(
        input_dim=2 * max_lanes,  # Density and queue
        adj_mat=adj_mx,
        max_diffusion_step=5,
        hid_dim=HID_DIM,
        num_nodes=num_nodes,
        num_rnn_layers=1,
        filter_type="dual_random_walk"
    ).to(DEVICE)
    
    action_mask = create_action_mask(num_nodes, max_green_phases, ts_phases)
    head = TLPhasePredictor(
        hid_dim=HID_DIM,
        input_dim=2 * max_lanes,
        num_nodes=num_nodes,
        num_virtual_nodes=NUM_VIRTUAL_NODES,
        max_green_phases=max_green_phases,
        mask=action_mask
    ).to(DEVICE)
    
    model = TSModel(encoder, head).to(DEVICE)
    
    k = 5  # warmup-steps (matching training)
    
    # Initialize agent
    agent = PGSingleAgent(
        actor=model,
        ts_idx=ts_idx,
        device=DEVICE,
        num_nodes=num_nodes,
        max_lanes=max_lanes,
        lr=LEARNING_RATE,
        k=k
    )
    
    return inference_env, agent, ts_idx, max_lanes

def load_trained_model(agent):
    """Load the trained model weights"""
    print(f"\n=== Loading Trained Model ===")
    print(f"Model path: {MODEL_PATH}")
    
    try:
        # Load the saved state dict
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        agent.actor.load_state_dict(state_dict)
        agent.actor.eval()  # Set to evaluation mode
        print(f"✓ Successfully loaded trained model from {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return False

def run_centralised_inference(agent, env, num_episodes=5, deterministic=False):
    """
    Run inference with the trained centralised DCRNN model
    """
    print(f"\n=== Starting Centralised DCRNN Inference for {num_episodes} episodes ===")
    print(f"Action selection: {'Deterministic (argmax)' if deterministic else 'Stochastic (sampling) - same as training'}")
    
    total_rewards = []
    episode_lengths = []
    centralised_metrics_history = []
    
    # Set model to evaluation mode
    agent.actor.eval()
    
    # Use torch.no_grad() for efficiency during inference
    with torch.no_grad():
        for episode in range(num_episodes):
            print(f"Centralised Episode {episode + 1}/{num_episodes}")
            
            # Reset with fixed seed for reproducibility
            obs, _ = env.reset(seed=RANDOM_SEED + episode)
            env.fixed_ts = True
            agent.log_probs = []
            agent.rewards = []
            agent.last_k_observations = [obs]
            
            episode_reward = 0.0
            done = False
            step_count = 0
            episode_metrics = []
            
            while not done:
                # Warmup phase with default traffic light control
                if step_count < agent.k:
                    obs, _, _, _ = env.step(action=None)  # Run default traffic light control
                    agent.last_k_observations.append(obs)
                    step_count += 1
                    continue
                
                # Switch to RL control after warmup
                if step_count == agent.k:
                    env.fixed_ts = False  # Switch to RL control
                    for _, ts in env.traffic_signals.items():
                        ts.run_rl_agents()  # Activate RL agents
                
                # Get observations and process them
                processed_obs = agent.process_observations()
                processed_obs = processed_obs.unsqueeze(1)  # Shape: (seq_len, 1, num_nodes, input_dim)
                initial_hidden_state = torch.zeros((1, agent.num_nodes * agent.hid_dim), device=agent.device)
                
                # Get logits from the trained model
                logits = agent.actor(processed_obs, initial_hidden_state).squeeze(0)
                
                # Select actions (with deterministic option)
                if deterministic:
                    # Deterministic action selection
                    action_distributions = torch.softmax(logits, dim=-1)
                    actions = {}
                    for ts_id, node_idx in agent.ts_idx.items():
                        action = torch.argmax(action_distributions[node_idx]).item()
                        actions[ts_id] = action
                else:
                    # Stochastic action selection (same as training)
                    actions = agent.select_actions(logits)
                
                # Step environment
                obs, rewards, dones, infos = env.step(actions)
                agent.last_k_observations.append(obs)
                if len(agent.last_k_observations) > agent.k:
                    agent.last_k_observations.pop(0)
                
                # Collect additional metrics
                additional_metrics = collect_additional_metrics(env)
                episode_metrics.append(additional_metrics)
                
                # Accumulate rewards
                episode_reward += sum(rewards.values())
                step_count += 1
                
                # Check if done
                done = dones["__all__"]
            
            # Store episode results
            total_rewards.append(episode_reward)
            episode_lengths.append(step_count)
            centralised_metrics_history.append(episode_metrics)
            
            print(f"Centralised Episode {episode + 1} finished after {step_count} timesteps, Total reward: {episode_reward:.2f}")
    
    # Save CSV
    env.save_csv(env.out_csv_name, num_episodes)
    
    # Calculate and print statistics
    avg_reward = np.mean(total_rewards)
    avg_length = np.mean(episode_lengths)
    
    print(f"\n=== Centralised DCRNN Results Summary ===")
    print(f"Episodes evaluated: {num_episodes}")
    print(f"Average reward: {avg_reward:.2f} ± {np.std(total_rewards):.2f}")
    print(f"Average episode length: {avg_length:.2f} ± {np.std(episode_lengths):.2f}")
    
    # Find the actual CSV file
    csv_file = find_csv_file(OUTPUT_CSV)
    if csv_file:
        print(f"Centralised results saved to: {csv_file}")
    else:
        print(f"Warning: Could not find CSV file for Centralised results")
    
    return {
        'rewards': total_rewards,
        'episode_lengths': episode_lengths,
        'avg_reward': avg_reward,
        'avg_length': avg_length,
        'metrics_history': centralised_metrics_history,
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

def compare_results(baseline_metrics, centralised_metrics, baseline_runtime=None, centralised_runtime=None):
    """
    Compare baseline and Centralised DCRNN results with comprehensive metrics
    """
    if baseline_metrics is None or centralised_metrics is None:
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
    
    print(f"{'Metric':<25} {'Baseline':<15} {'Centralised':<15} {'Improvement':<15} {'Status':<10}")
    print(f"{'-'*85}")
    
    improvements = {}
    
    for metric, config in metric_config.items():
        baseline_val = baseline_metrics.get(metric)
        centralised_val = centralised_metrics.get(metric)
        
        if baseline_val is not None and centralised_val is not None and baseline_val != 0:
            if config['higher_better']:
                improvement = ((centralised_val - baseline_val) / abs(baseline_val)) * 100
            else:
                improvement = ((baseline_val - centralised_val) / abs(baseline_val)) * 100
            
            improvements[metric] = improvement
            improvement_str = f"{improvement:+.1f}%"
            status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
            
            print(f"{config['description']:<25} {baseline_val:<15.2f} {centralised_val:<15.2f} {improvement_str:<15} {status:<10}")
        else:
            print(f"{config['description']:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
    
    # Runtime metrics comparison
    if baseline_runtime and centralised_runtime:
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
            centralised_val = centralised_runtime.get(metric)
            
            if baseline_val is not None and centralised_val is not None and baseline_val != 0:
                if config['higher_better']:
                    improvement = ((centralised_val - baseline_val) / abs(baseline_val)) * 100
                else:
                    improvement = ((baseline_val - centralised_val) / abs(baseline_val)) * 100
                
                improvement_str = f"{improvement:+.1f}%"
                status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
                
                print(f"{config['description']:<25} {baseline_val:<15.2f} {centralised_val:<15.2f} {improvement_str:<15} {status:<10}")
    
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

# 2. Setup inference environment and models
inference_env, agent, ts_idx, max_lanes = setup_inference_models()

# 3. Load trained model
if not load_trained_model(agent):
    print("Failed to load trained model. Exiting.")
    exit(1)

# 4. Run Centralised DCRNN inference
print(f"\n=== Starting Centralised DCRNN Inference with {NUM_INFERENCE_EPISODES} Episodes ===")
if USE_GUI:
    print("SUMO GUI will open - you can watch the traffic simulation in real-time!")
    print("The trained Centralised DCRNN model is controlling the traffic lights.")

# Reset seeds before Centralised inference
set_seeds(RANDOM_SEED)

try:
    centralised_results = run_centralised_inference(
        agent, 
        inference_env, 
        num_episodes=NUM_INFERENCE_EPISODES,
        deterministic=USE_DETERMINISTIC_ACTIONS
    )
    
    print("\n=== Centralised DCRNN Inference Completed Successfully ===")
    
    # Close the environment
    inference_env.close()
    
    # 5. Analyze and compare results
    if RUN_BASELINE_COMPARISON and baseline_results is not None:
        print(f"\n{'='*80}")
        print(f"{'EXPERIMENT SUMMARY':^80}")
        print(f"{'='*80}")
        
        print(f"\nBaseline (Static Control):")
        print(f"  Average Reward: {baseline_results['avg_reward']:.2f}")
        print(f"  Average Episode Length: {baseline_results['avg_length']:.2f}")
        
        print(f"\nCentralised DCRNN (Trained Model):")
        print(f"  Average Reward: {centralised_results['avg_reward']:.2f}")
        print(f"  Average Episode Length: {centralised_results['avg_length']:.2f}")
        
        # Calculate reward improvement
        reward_improvement = ((centralised_results['avg_reward'] - baseline_results['avg_reward']) / 
                            abs(baseline_results['avg_reward'])) * 100
        print(f"\nReward Improvement: {reward_improvement:+.1f}%")
        
        # Analyze CSV metrics
        print(f"\n=== Detailed Traffic Metrics Analysis ===")
        baseline_csv_metrics = analyze_csv_metrics(baseline_results.get('csv_file'), "Baseline")
        centralised_csv_metrics = analyze_csv_metrics(centralised_results.get('csv_file'), "Centralised DCRNN")
        
        # Analyze runtime metrics
        baseline_runtime_metrics = analyze_runtime_metrics(baseline_results.get('metrics_history'), "Baseline")
        centralised_runtime_metrics = analyze_runtime_metrics(centralised_results.get('metrics_history'), "Centralised DCRNN")
        
        # Compare the metrics
        improvements = compare_results(baseline_csv_metrics, centralised_csv_metrics, 
                                     baseline_runtime_metrics, centralised_runtime_metrics)
        
    else:
        # Just show Centralised results
        if centralised_results:
            print("\n=== Centralised DCRNN Performance Summary ===")
            total_system_reward = centralised_results['avg_reward']
            print(f"Average Total System Reward: {total_system_reward:.2f}")
            print(f"Average Episode Length: {centralised_results['avg_length']:.1f} steps")
        
        # Analyze Centralised CSV metrics only
        centralised_csv_metrics = analyze_csv_metrics(centralised_results.get('csv_file'), "Centralised DCRNN")
        centralised_runtime_metrics = analyze_runtime_metrics(centralised_results.get('metrics_history'), "Centralised DCRNN")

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
    centralised_csv = centralised_results.get('csv_file') if 'centralised_results' in locals() else "Not found"
    print(f"Centralised DCRNN results: {centralised_csv}") 