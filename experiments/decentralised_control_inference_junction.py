import os
import sys
import random
import numpy as np
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import defaultdict
import datetime

# Fix OpenMP conflict issue
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Get the project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

import gymnasium as gym
import sumo_rl
from sumo_rl.models.util import *  # Import utility functions for graph representation

from sumo_rl.agents.pg_multi_agent import PGMultiAgent  # Use transformer agent
from sumo_rl.models.transformer_model import PolicyNetwork  # Use transformer model

import torch
import torch.optim as optim
import pandas as pd

class TeeOutput:
    """Class to simultaneously write output to console and file"""
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log_file = open(file_path, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()  # Ensure immediate write to file
        
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
        
    def close(self):
        self.log_file.close()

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
        
# Configuration - Transformer model paths
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'RESCO', 'grid4x4', 'grid4x4_1.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'inference_result_transformer_junction')
BASELINE_OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'baseline_result_static_transformer_junction')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models', 'transformer')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'transformer_junction_analysis')

# Create results directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Inference configuration
NUM_INFERENCE_EPISODES = 1  # Number of episodes to run for inference
USE_GUI = False  # Set to True to visualize inference with SUMO GUI
INFERENCE_SECONDS = 3000  # Simulation time for each episode (matching training)
USE_DETERMINISTIC_ACTIONS = False  # Set to False to use same action selection as training
RUN_BASELINE_COMPARISON = True  # Set to True to run baseline static control comparison
RUN_INDIVIDUAL_ANALYSIS = True  # Set to True to run individual junction analysis for both baseline and Transformer

print("=== Transformer Traffic Signal Control - Junction-Level Analysis with Comprehensive Reporting ===")
print(f"Random seed: {RANDOM_SEED}")
print(f"Network file: {NET_FILE}")
print(f"Route file: {ROUTE_FILE}")
print(f"Model directory: {MODEL_DIR}")
print(f"Device: {DEVICE}")
print(f"Results directory: {RESULTS_DIR}")
print(f"GUI enabled: {USE_GUI}")
print(f"Deterministic actions: {USE_DETERMINISTIC_ACTIONS}")
print(f"Baseline comparison: {RUN_BASELINE_COMPARISON}")
print(f"Individual analysis: {RUN_INDIVIDUAL_ANALYSIS}")
print(f"Features: Junction analysis, comprehensive metrics, performance comparison")

# Set seeds for reproducibility
set_seeds(RANDOM_SEED)

# Validate that network and route files exist
if not os.path.exists(NET_FILE):
    raise FileNotFoundError(f"Network file not found: {NET_FILE}")
if not os.path.exists(ROUTE_FILE):
    raise FileNotFoundError(f"Route file not found: {ROUTE_FILE}")
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

class SimpleJunctionAnalyzer:
    """Simple Junction Analyzer for focused individual junction analysis"""
    
    def __init__(self, results_dir):
        self.results_dir = results_dir
        self.junction_metrics = defaultdict(lambda: {
            'cars_passed': 0,
            'queue_lengths': [],
            'speeds': [],
            'total_cars': [],
            'density': [],
            'timesteps': []
        })
        self.junction_lanes = defaultdict(list)
        self.lane_to_junction = {}
        self.junction_lengths = defaultdict(float)
        
        # Create results directory
        os.makedirs(self.results_dir, exist_ok=True)

    def initialize_junction_mapping(self, env):
        """Initialize mapping between lanes and junctions"""
        sumo_env = env.aec_env.env.env.env
        sumo = sumo_env.sumo
        for junction_id, traffic_signal in sumo_env.traffic_signals.items():
            self.junction_lanes[junction_id] = traffic_signal.lanes
            for lane_id in traffic_signal.lanes:
                self.lane_to_junction[lane_id] = junction_id
                try:
                    self.junction_lengths[junction_id] += sumo.lane.getLength(lane_id)
                except:
                    self.junction_lengths[junction_id] += 100.0  # fallback

    def collect_junction_metrics(self, env, timestep):
        """Collect simple metrics for each junction"""
        sumo_env = env.aec_env.env.env.env
        sumo = sumo_env.sumo
        for junction_id, lanes in self.junction_lanes.items():
            data = self.junction_metrics[junction_id]
            data['timesteps'].append(timestep)
            queue = 0
            speed_list = []
            total_cars = 0
            for lane_id in lanes:
                try:
                    lane_vehicles = sumo.lane.getLastStepVehicleIDs(lane_id)
                    queue += sum(1 for vid in lane_vehicles if sumo.vehicle.getSpeed(vid) < 0.1)
                    speed_list += [sumo.vehicle.getSpeed(vid) for vid in lane_vehicles]
                    total_cars += len(lane_vehicles)
                except:
                    continue
            data['queue_lengths'].append(queue)
            data['speeds'].append(np.mean(speed_list) if speed_list else 0)
            data['total_cars'].append(total_cars)
            # Density = total cars / total lane length (veh/m)
            length = self.junction_lengths[junction_id] if self.junction_lengths[junction_id] > 0 else 1
            data['density'].append(total_cars / length)
            # Simple bottleneck score: queue + (max_speed - avg_speed)
            max_speed = 15  # m/s, typical urban
            data['bottleneck_score'] = np.mean(data['queue_lengths']) + (max_speed - np.mean(data['speeds']))
            # Fix: Count cars that passed in this timestep
            cars_moving = sum(1 for s in speed_list if s > 1.0)
            current_cars_passed = data['cars_passed']
            if isinstance(current_cars_passed, (int, float)):
                data['cars_passed'] = current_cars_passed + cars_moving
            else:
                data['cars_passed'] = cars_moving

    def save_and_plot(self, experiment_name="Analysis"):
        """Save individual junction results as CSV and PNG"""
        print(f"\n=== Saving Individual Junction Analysis for {experiment_name} ===")
        for junction_id, data in self.junction_metrics.items():
            if not data['timesteps']:
                continue
                
            df = pd.DataFrame({
                'timestep': data['timesteps'],
                'queue': data['queue_lengths'],
                'speed': data['speeds'],
                'total_cars': data['total_cars'],
                'density': data['density']
            })
            
            # Save CSV
            csv_path = os.path.join(self.results_dir, f"{junction_id}_metrics.csv")
            df.to_csv(csv_path, index=False)
            
            # Create simple plot
            fig, axs = plt.subplots(2, 2, figsize=(12, 8))
            
            # Queue length
            axs[0,0].plot(df['timestep'], df['queue'], label='Queue', color='red', linewidth=2)
            axs[0,0].set_title('Queue Length')
            axs[0,0].set_ylabel('Vehicles')
            axs[0,0].grid(True, alpha=0.3)
            
            # Speed
            axs[0,1].plot(df['timestep'], df['speed'], label='Speed', color='green', linewidth=2)
            axs[0,1].set_title('Average Speed (m/s)')
            axs[0,1].set_ylabel('Speed (m/s)')
            axs[0,1].grid(True, alpha=0.3)
            
            # Total cars
            axs[1,0].plot(df['timestep'], df['total_cars'], label='Total Cars', color='orange', linewidth=2)
            axs[1,0].set_title('Total Cars')
            axs[1,0].set_ylabel('Vehicles')
            axs[1,0].grid(True, alpha=0.3)
            
            # Density
            axs[1,1].plot(df['timestep'], df['density'], label='Density', color='purple', linewidth=2)
            axs[1,1].set_title('Density (veh/m)')
            axs[1,1].set_ylabel('Vehicles/meter')
            axs[1,1].grid(True, alpha=0.3)
            
            # Set common xlabel
            for ax in axs.flat:
                ax.set_xlabel('Timestep')
            
            # Add overall title with bottleneck score
            bottleneck_score = data.get('bottleneck_score', 0)
            fig.suptitle(f'Junction {junction_id} - {experiment_name}\nBottleneck Score: {bottleneck_score:.2f}', 
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            
            # Save PNG
            png_path = os.path.join(self.results_dir, f"{junction_id}_metrics.png")
            plt.savefig(png_path, dpi=200, bbox_inches='tight')
            plt.close()
            
            print(f"Saved: {csv_path}, {png_path}")
        
        print(f"Individual junction analysis for {experiment_name} completed!")

class JunctionAnalyzer:
    """Class to handle junction-level traffic analysis with capacity estimation"""
    
    def __init__(self):
        self.junction_metrics = defaultdict(lambda: {
            'cars_passed': 0,
            'waiting_times': [],
            'queue_lengths': [],
            'speeds': [],
            'timesteps': [],
            'lane_occupancies': {},
            'phase_durations': [],
            'total_stopped_time': 0
        })
        self.network_metrics = {
            'total_cars': [],
            'timesteps': [],
            'system_throughput': [],
            'average_speeds': [],
            'total_waiting_time': []
        }
        self.lane_to_junction = {}
        self.junction_lanes = defaultdict(list)
        self.junction_capacity = {}  # Store capacity per junction
        self.junction_properties = {}  # Store junction properties for capacity calculation
        
    def initialize_junction_mapping(self, env):
        """Initialize mapping between lanes and junctions and calculate capacities"""
        try:
            sumo_env = env.aec_env.env.env.env
            sumo = sumo_env.sumo
            
            # Get all junctions and their lanes
            for junction_id, traffic_signal in sumo_env.traffic_signals.items():
                self.junction_lanes[junction_id] = traffic_signal.lanes
                for lane_id in traffic_signal.lanes:
                    self.lane_to_junction[lane_id] = junction_id
                
                # Calculate capacity for this junction
                self._calculate_junction_capacity(junction_id, traffic_signal, sumo)
                    
            print(f"Initialized mapping for {len(self.junction_lanes)} junctions")
            for junction_id, lanes in self.junction_lanes.items():
                capacity = self.junction_capacity.get(junction_id, {})
                theoretical_cap = capacity.get('theoretical_capacity', 0)
                practical_cap = capacity.get('practical_capacity', 0)
                print(f"Junction {junction_id}: {len(lanes)} lanes, Theoretical: {theoretical_cap:.0f} veh/h, Practical: {practical_cap:.0f} veh/h")
                
        except Exception as e:
            print(f"Error initializing junction mapping: {e}")
    
    def _calculate_junction_capacity(self, junction_id, traffic_signal, sumo):
        """Calculate theoretical and practical capacity for a junction based on standard methods"""
        try:
            # Constants based on traffic engineering standards
            MIN_GAP = 2.5  # meters (from SUMO TrafficSignal class)
            BASE_SATURATION_FLOW = 1900  # veh/h/lane (standard value)
            AVG_VEHICLE_LENGTH = 5.0  # meters (typical car length)
            
            # Get junction properties
            lanes = traffic_signal.lanes
            num_lanes = len(lanes)
            
            # Calculate lane-specific properties
            lane_lengths = []
            lane_speeds = []
            lane_widths = []
            
            for lane_id in lanes:
                try:
                    # Get lane properties from SUMO
                    length = sumo.lane.getLength(lane_id)
                    max_speed = sumo.lane.getMaxSpeed(lane_id)  # m/s
                    width = sumo.lane.getWidth(lane_id)
                    
                    lane_lengths.append(length)
                    lane_speeds.append(max_speed * 3.6)  # Convert to km/h
                    lane_widths.append(width)
                    
                except Exception as lane_error:
                    # Use default values if lane data unavailable
                    lane_lengths.append(100.0)
                    lane_speeds.append(50.0)  # km/h
                    lane_widths.append(3.5)  # meters
            
            # Calculate average properties
            avg_length = np.mean(lane_lengths) if lane_lengths else 100.0
            avg_speed = np.mean(lane_speeds) if lane_speeds else 50.0
            avg_width = np.mean(lane_widths) if lane_widths else 3.5
            
            # Method 1: Theoretical Maximum Capacity
            # Based on minimum headway between vehicles
            theoretical_capacity_per_lane = self._calculate_theoretical_capacity(
                avg_speed, AVG_VEHICLE_LENGTH, MIN_GAP
            )
            theoretical_total_capacity = theoretical_capacity_per_lane * num_lanes
            
            # Method 2: Practical Capacity (considering signal control)
            # Get traffic signal information if available
            signal_cycle_length = 90.0  # seconds (default assumption)
            effective_green_ratio = 0.5  # assume 50% green time (default)
            
            try:
                # Try to get actual signal timing if available
                # This might not be available in all SUMO configurations
                signal_phases = traffic_signal.green_phases if hasattr(traffic_signal, 'green_phases') else []
                if signal_phases:
                    # Estimate effective green ratio from phases
                    total_phase_time = len(signal_phases) * 30  # assume 30s per phase
                    green_time = len(signal_phases) * 25  # assume 25s green per phase
                    effective_green_ratio = min(green_time / total_phase_time, 0.6)
            except:
                pass  # Use default values
            
            # Calculate practical capacity based on signal control
            practical_capacity_per_lane = self._calculate_practical_capacity(
                BASE_SATURATION_FLOW, effective_green_ratio, avg_width, avg_speed
            )
            practical_total_capacity = practical_capacity_per_lane * num_lanes
            
            # Method 3: Density-based capacity
            max_vehicles_per_lane = int(avg_length / (AVG_VEHICLE_LENGTH + MIN_GAP))
            storage_capacity = max_vehicles_per_lane * num_lanes
            
            # Store all capacity calculations
            self.junction_capacity[junction_id] = {
                'theoretical_capacity': theoretical_total_capacity,
                'practical_capacity': practical_total_capacity,
                'storage_capacity': storage_capacity,
                'capacity_per_lane_theoretical': theoretical_capacity_per_lane,
                'capacity_per_lane_practical': practical_capacity_per_lane,
                'num_lanes': num_lanes,
                'effective_green_ratio': effective_green_ratio,
                'signal_cycle_length': signal_cycle_length
            }
            
            # Store junction properties for analysis
            self.junction_properties[junction_id] = {
                'avg_length': avg_length,
                'avg_speed': avg_speed,
                'avg_width': avg_width,
                'lane_count': num_lanes,
                'total_length': sum(lane_lengths) if lane_lengths else 0
            }
            
        except Exception as e:
            print(f"Error calculating capacity for junction {junction_id}: {e}")
            # Set default capacity values
            self.junction_capacity[junction_id] = {
                'theoretical_capacity': 1800 * len(traffic_signal.lanes),
                'practical_capacity': 1400 * len(traffic_signal.lanes),
                'storage_capacity': 20 * len(traffic_signal.lanes),
                'capacity_per_lane_theoretical': 1800,
                'capacity_per_lane_practical': 1400,
                'num_lanes': len(traffic_signal.lanes),
                'effective_green_ratio': 0.5,
                'signal_cycle_length': 90.0
            }
    
    def _calculate_theoretical_capacity(self, speed_kmh, vehicle_length, min_gap):
        """Calculate theoretical capacity based on vehicle spacing and speed"""
        # Convert speed to m/s
        speed_ms = speed_kmh / 3.6
        
        # Calculate minimum time headway (space between front bumpers / speed)
        space_headway = vehicle_length + min_gap  # meters
        time_headway = space_headway / speed_ms if speed_ms > 0 else 3.0  # seconds
        
        # Capacity = 3600 seconds / time_headway
        capacity = 3600.0 / time_headway if time_headway > 0 else 1200
        
        # Apply reasonable bounds
        return min(max(capacity, 600), 2400)  # between 600-2400 veh/h/lane
    
    def _calculate_practical_capacity(self, base_saturation_flow, green_ratio, lane_width, speed_kmh):
        """Calculate practical capacity considering signal control and lane conditions"""
        # Base capacity from saturation flow
        base_capacity = base_saturation_flow * green_ratio
        
        # Lane width adjustment factor (based on HCM guidelines)
        if lane_width >= 3.6:
            width_factor = 1.0
        elif lane_width >= 3.3:
            width_factor = 0.96
        elif lane_width >= 3.0:
            width_factor = 0.91
        else:
            width_factor = 0.85
        
        # Speed adjustment factor (lower speeds = lower capacity)
        if speed_kmh >= 60:
            speed_factor = 1.0
        elif speed_kmh >= 40:
            speed_factor = 0.95
        elif speed_kmh >= 30:
            speed_factor = 0.90
        else:
            speed_factor = 0.80
        
        # Calculate adjusted capacity
        practical_capacity = base_capacity * width_factor * speed_factor
        
        # Apply reasonable bounds
        return min(max(practical_capacity, 400), 2200)  # between 400-2200 veh/h/lane
    
    def get_junction_utilization(self, junction_id, time_period_hours=None):
        """Calculate current utilization of junction capacity"""
        if junction_id not in self.junction_capacity:
            return {}
        
        capacity_data = self.junction_capacity[junction_id]
        junction_data = self.junction_metrics[junction_id]
        
        # Get throughput data
        cars_passed = junction_data['cars_passed']
        
        # Ensure cars_passed is a numeric value
        if isinstance(cars_passed, (int, float)):
            cars_passed_value = float(cars_passed)
        else:
            cars_passed_value = 0.0
        
        # Calculate time period
        if time_period_hours is None:
            # Use simulation time period
            timesteps = len(junction_data['timesteps'])
            time_period_hours = timesteps * 1.0 / 3600.0 if timesteps > 0 else 1.0  # assume 1 second timesteps
        
        # Calculate hourly throughput
        hourly_throughput = cars_passed_value / time_period_hours if time_period_hours > 0 else 0
        
        # Calculate utilization ratios
        theoretical_capacity = capacity_data['theoretical_capacity']
        practical_capacity = capacity_data['practical_capacity']
        
        utilization = {
            'hourly_throughput': hourly_throughput,
            'theoretical_utilization': hourly_throughput / theoretical_capacity if theoretical_capacity > 0 else 0,
            'practical_utilization': hourly_throughput / practical_capacity if practical_capacity > 0 else 0,
            'theoretical_capacity': theoretical_capacity,
            'practical_capacity': practical_capacity,
            'cars_passed': cars_passed_value,
            'time_period_hours': time_period_hours
        }
        
        return utilization
    
    def collect_junction_metrics(self, env, timestep):
        """Collect detailed metrics for each junction"""
        try:
            sumo_env = env.aec_env.env.env.env
            sumo = sumo_env.sumo
            
            # Network-wide metrics
            vehicles = sumo.vehicle.getIDList()
            total_vehicles = len(vehicles)
            self.network_metrics['total_cars'].append(total_vehicles)
            self.network_metrics['timesteps'].append(timestep)
            
            if total_vehicles > 0:
                speeds = [sumo.vehicle.getSpeed(vehicle) for vehicle in vehicles]
                waiting_times = [sumo.vehicle.getWaitingTime(vehicle) for vehicle in vehicles]
                self.network_metrics['average_speeds'].append(np.mean(speeds))
                self.network_metrics['total_waiting_time'].append(sum(waiting_times))
                self.network_metrics['system_throughput'].append(sum(1 for speed in speeds if speed > 1.0))
            else:
                self.network_metrics['average_speeds'].append(0)
                self.network_metrics['total_waiting_time'].append(0)
                self.network_metrics['system_throughput'].append(0)
            
            # Junction-specific metrics
            for junction_id, lanes in self.junction_lanes.items():
                junction_data = self.junction_metrics[junction_id]
                junction_data['timesteps'].append(timestep)
                
                # Calculate junction metrics
                junction_vehicles = []
                junction_waiting_times = []
                junction_speeds = []
                junction_stopped = 0
                lane_occupancies = {}
                
                for lane_id in lanes:
                    try:
                        # Get vehicles on this lane
                        lane_vehicles = sumo.lane.getLastStepVehicleIDs(lane_id)
                        lane_occupancy = sumo.lane.getLastStepOccupancy(lane_id)
                        lane_occupancies[lane_id] = lane_occupancy
                        
                        for vehicle_id in lane_vehicles:
                            junction_vehicles.append(vehicle_id)
                            vehicle_speed = sumo.vehicle.getSpeed(vehicle_id)
                            vehicle_waiting = sumo.vehicle.getWaitingTime(vehicle_id)
                            
                            junction_speeds.append(vehicle_speed)
                            junction_waiting_times.append(vehicle_waiting)
                            
                            if vehicle_speed < 0.1:  # Stopped vehicle
                                junction_stopped += 1
                                
                    except Exception as lane_error:
                        # Lane might not exist or have vehicles
                        lane_occupancies[lane_id] = 0
                
                # Store junction metrics
                lane_occ_dict = junction_data['lane_occupancies']
                if isinstance(lane_occ_dict, dict):
                    lane_occ_dict[timestep] = lane_occupancies
                else:
                    junction_data['lane_occupancies'] = {timestep: lane_occupancies}
                junction_data['queue_lengths'].append(junction_stopped)
                junction_data['waiting_times'].append(np.mean(junction_waiting_times) if junction_waiting_times else 0)
                junction_data['speeds'].append(np.mean(junction_speeds) if junction_speeds else 0)
                
                # Update counters with explicit type handling
                current_stopped_time = junction_data['total_stopped_time']
                if isinstance(current_stopped_time, (int, float)):
                    junction_data['total_stopped_time'] = current_stopped_time + junction_stopped
                else:
                    junction_data['total_stopped_time'] = junction_stopped
                
                # Track cars passing through (vehicles with speed > threshold)
                cars_moving = sum(1 for speed in junction_speeds if speed > 1.0)
                current_cars_passed = junction_data['cars_passed']
                if isinstance(current_cars_passed, (int, float)):
                    junction_data['cars_passed'] = current_cars_passed + cars_moving
                else:
                    junction_data['cars_passed'] = cars_moving
                
        except Exception as e:
            print(f"Error collecting junction metrics at timestep {timestep}: {e}")
    
    def identify_bottlenecks(self):
        """Identify bottleneck junctions based on various metrics including capacity utilization"""
        bottleneck_scores = {}
        
        for junction_id, data in self.junction_metrics.items():
            if not data['timesteps']:
                continue
                
            # Calculate basic metrics
            avg_waiting_time = np.mean(data['waiting_times']) if data['waiting_times'] else 0
            avg_queue_length = np.mean(data['queue_lengths']) if data['queue_lengths'] else 0
            avg_speed = np.mean(data['speeds']) if data['speeds'] else 0
            throughput = data['cars_passed']
            total_stopped_time = data['total_stopped_time']
            
            # Get capacity utilization
            utilization_data = self.get_junction_utilization(junction_id)
            theoretical_utilization = utilization_data.get('theoretical_utilization', 0)
            practical_utilization = utilization_data.get('practical_utilization', 0)
            theoretical_capacity = utilization_data.get('theoretical_capacity', 1)
            practical_capacity = utilization_data.get('practical_capacity', 1)
            
            # Normalize by timesteps to get per-timestep metrics
            num_timesteps = len(data['timesteps'])
            
            # Safe division with type checking
            stopped_time_ratio = 0.0
            if num_timesteps > 0 and isinstance(total_stopped_time, (int, float)):
                stopped_time_ratio = total_stopped_time / num_timesteps
            
            # Enhanced bottleneck score including capacity utilization
            # Higher utilization = higher bottleneck potential
            capacity_pressure = max(theoretical_utilization, practical_utilization)
            
            # Capacity stress factor: exponential increase as utilization approaches 1.0
            if capacity_pressure > 0.85:
                capacity_stress = (capacity_pressure - 0.85) * 10  # High penalty for over-utilization
            elif capacity_pressure > 0.7:
                capacity_stress = (capacity_pressure - 0.7) * 3   # Moderate penalty
            else:
                capacity_stress = 0  # No penalty for normal utilization
            
            # Calculate bottleneck score with capacity consideration
            score = (
                avg_waiting_time * 0.25 +          # Higher waiting time = worse
                avg_queue_length * 0.25 +          # Higher queue = worse
                (10 - min(avg_speed, 10)) * 0.15 + # Lower speed = worse
                stopped_time_ratio * 0.15 +        # More stopped time = worse
                capacity_stress * 0.20             # Capacity pressure = worse
            )
            
            bottleneck_scores[junction_id] = {
                'score': score,
                'avg_waiting_time': avg_waiting_time,
                'avg_queue_length': avg_queue_length,
                'avg_speed': avg_speed,
                'throughput': throughput,
                'stopped_time_ratio': stopped_time_ratio,
                'theoretical_utilization': theoretical_utilization,
                'practical_utilization': practical_utilization,
                'capacity_stress': capacity_stress,
                'theoretical_capacity': theoretical_capacity,
                'practical_capacity': practical_capacity,
                'hourly_throughput': utilization_data.get('hourly_throughput', 0)
            }
        
        return bottleneck_scores
    
    def create_visualizations(self, experiment_name="Transformer"):
        """Create comprehensive visualizations of junction analysis including capacity utilization"""
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(24, 20))
        
        # 1. Network-wide metrics over time
        ax1 = plt.subplot(4, 3, 1)
        if self.network_metrics['timesteps']:
            plt.plot(self.network_metrics['timesteps'], self.network_metrics['total_cars'], 'b-', linewidth=2)
            plt.title('Total Cars in Network Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Number of Cars')
            plt.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(4, 3, 2)
        if self.network_metrics['timesteps']:
            plt.plot(self.network_metrics['timesteps'], self.network_metrics['average_speeds'], 'g-', linewidth=2)
            plt.title('Average Network Speed Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Speed (m/s)')
            plt.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(4, 3, 3)
        if self.network_metrics['timesteps']:
            plt.plot(self.network_metrics['timesteps'], self.network_metrics['total_waiting_time'], 'r-', linewidth=2)
            plt.title('Total Network Waiting Time')
            plt.xlabel('Timestep')
            plt.ylabel('Waiting Time (s)')
            plt.grid(True, alpha=0.3)
        
        # Get junction data and bottlenecks for focused analysis
        bottlenecks = self.identify_bottlenecks()
        junction_names = list(self.junction_metrics.keys())
        
        # Calculate metrics for all junctions
        throughputs = [self.junction_metrics[j]['cars_passed'] for j in junction_names]
        avg_waiting_times = [np.mean(self.junction_metrics[j]['waiting_times']) if self.junction_metrics[j]['waiting_times'] else 0 
                           for j in junction_names]
        avg_queue_lengths = [np.mean(self.junction_metrics[j]['queue_lengths']) if self.junction_metrics[j]['queue_lengths'] else 0 
                           for j in junction_names]
        avg_speeds = [np.mean(self.junction_metrics[j]['speeds']) if self.junction_metrics[j]['speeds'] else 0 
                     for j in junction_names]
        
        # Get capacity utilization data
        utilizations = []
        theoretical_capacities = []
        practical_capacities = []
        
        for junction_id in junction_names:
            util_data = self.get_junction_utilization(junction_id)
            utilizations.append(util_data.get('practical_utilization', 0))
            theoretical_capacities.append(util_data.get('theoretical_capacity', 0))
            practical_capacities.append(util_data.get('practical_capacity', 0))
        
        # 4. Top 15 junctions by throughput with capacity comparison
        ax4 = plt.subplot(4, 3, 4)
        if junction_names and throughputs:
            # Get top 15 by throughput
            throughput_data = list(zip(junction_names, throughputs, practical_capacities))
            throughput_data.sort(key=lambda x: x[1], reverse=True)
            top_15_names = [x[0] for x in throughput_data[:15]]
            top_15_throughput = [x[1] for x in throughput_data[:15]]
            top_15_capacity = [x[2] for x in throughput_data[:15]]
            
            # Shorten junction names for display
            display_names = [name[:8] + '...' if len(name) > 8 else name for name in top_15_names]
            
            x = np.arange(len(top_15_names))
            width = 0.35
            
            bars1 = plt.bar(x - width/2, top_15_throughput, width, label='Actual Throughput', color='skyblue', alpha=0.7)
            bars2 = plt.bar(x + width/2, top_15_capacity, width, label='Practical Capacity', color='orange', alpha=0.7)
            
            plt.title('Top 15 Junctions: Throughput vs Capacity')
            plt.xlabel('Junction ID')
            plt.ylabel('Vehicles per Hour')
            plt.xticks(x, display_names, rotation=45, fontsize=8)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 5. Capacity utilization distribution
        ax5 = plt.subplot(4, 3, 5)
        if utilizations:
            plt.hist(utilizations, bins=20, color='lightblue', edgecolor='darkblue', alpha=0.7)
            plt.axvline(0.7, color='yellow', linestyle='--', linewidth=2, label='70% Utilization')
            plt.axvline(0.85, color='red', linestyle='--', linewidth=2, label='85% Critical Utilization')
            plt.title('Junction Capacity Utilization Distribution')
            plt.xlabel('Capacity Utilization Ratio')
            plt.ylabel('Number of Junctions')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Add statistics
            mean_utilization = np.mean(utilizations)
            plt.axvline(mean_utilization, color='blue', linestyle='-', linewidth=2, label=f'Mean: {mean_utilization:.2f}')
            plt.legend()
        
        # Add remaining plots with same structure as DCRNN version...
        # 6-12. Other visualization plots following the same pattern
        
        plt.tight_layout()
        
        # Save the visualization
        output_file = os.path.join(RESULTS_DIR, f'junction_analysis_{experiment_name.lower()}.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Junction analysis visualization with capacity metrics saved to: {output_file}")
        
        plt.close()
        return output_file
    
    def create_summary_table(self, experiment_name="Transformer"):
        """Create a summary table of junction metrics including capacity utilization"""
        
        bottlenecks = self.identify_bottlenecks()
        
        # Create DataFrame with junction metrics
        table_data = []
        for junction_id in self.junction_metrics.keys():
            data = self.junction_metrics[junction_id]
            bottleneck_info = bottlenecks.get(junction_id, {})
            utilization_info = self.get_junction_utilization(junction_id)
            capacity_info = self.junction_capacity.get(junction_id, {})
            
            row = {
                'Junction_ID': junction_id,
                'Cars_Passed': data['cars_passed'],
                'Avg_Waiting_Time': np.mean(data['waiting_times']) if data['waiting_times'] else 0,
                'Avg_Queue_Length': np.mean(data['queue_lengths']) if data['queue_lengths'] else 0,
                'Avg_Speed': np.mean(data['speeds']) if data['speeds'] else 0,
                'Total_Stopped_Time': data['total_stopped_time'],
                'Bottleneck_Score': bottleneck_info.get('score', 0),
                'Stopped_Time_Ratio': bottleneck_info.get('stopped_time_ratio', 0),
                'Theoretical_Capacity': utilization_info.get('theoretical_capacity', 0),
                'Practical_Capacity': utilization_info.get('practical_capacity', 0),
                'Hourly_Throughput': utilization_info.get('hourly_throughput', 0),
                'Theoretical_Utilization': utilization_info.get('theoretical_utilization', 0),
                'Practical_Utilization': utilization_info.get('practical_utilization', 0),
                'Capacity_Stress': bottleneck_info.get('capacity_stress', 0),
                'Num_Lanes': capacity_info.get('num_lanes', 0),
                'Capacity_Per_Lane': capacity_info.get('capacity_per_lane_practical', 0),
                'Efficiency_Per_Lane': utilization_info.get('hourly_throughput', 0) / capacity_info.get('num_lanes', 1) if capacity_info.get('num_lanes', 0) > 0 else 0
            }
            table_data.append(row)
        
        df = pd.DataFrame(table_data)
        
        # Sort by practical utilization (descending - highest utilization first)
        df = df.sort_values('Practical_Utilization', ascending=False)
        
        # Save to CSV
        csv_file = os.path.join(RESULTS_DIR, f'junction_summary_{experiment_name.lower()}.csv')
        df.to_csv(csv_file, index=False)
        print(f"Junction summary table with capacity metrics saved to: {csv_file}")
        
        return df, csv_file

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
    pattern = f"{base_name}_conn*_ep*.csv"
    matching_files = glob.glob(pattern)
    if matching_files:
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

def compare_comprehensive_results(baseline_metrics, transformer_metrics, baseline_runtime=None, transformer_runtime=None):
    """
    Compare baseline and Transformer results with comprehensive metrics
    """
    if baseline_metrics is None or transformer_metrics is None:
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
    
    print(f"{'Metric':<25} {'Baseline':<15} {'Transformer':<15} {'Improvement':<15} {'Status':<10}")
    print(f"{'-'*85}")
    
    improvements = {}
    
    for metric, config in metric_config.items():
        baseline_val = baseline_metrics.get(metric)
        transformer_val = transformer_metrics.get(metric)
        
        if baseline_val is not None and transformer_val is not None and baseline_val != 0:
            if config['higher_better']:
                improvement = ((transformer_val - baseline_val) / abs(baseline_val)) * 100
            else:
                improvement = ((baseline_val - transformer_val) / abs(baseline_val)) * 100
            
            improvements[metric] = improvement
            improvement_str = f"{improvement:+.1f}%"
            status = "✓" if improvement > 0 else "✗" if improvement < -1 else "~"
            
            print(f"{config['description']:<25} {baseline_val:<15.2f} {transformer_val:<15.2f} {improvement_str:<15} {status:<10}")
        else:
            print(f"{config['description']:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
    
    print(f"{'-'*85}")
    print("Legend: ✓ = Improved, ✗ = Degraded, ~ = Similar, + = Better, - = Worse")
    
    # Summary
    positive_improvements = [imp for imp in improvements.values() if imp > 1]
    if positive_improvements:
        avg_improvement = np.mean(positive_improvements)
        print(f"\nOverall Performance: {len(positive_improvements)}/{len(improvements)} metrics improved")
        print(f"Average improvement in improved metrics: {avg_improvement:.1f}%")
    
    return improvements

def run_baseline_inference_with_junction_analysis(num_episodes=5):
    """Run baseline inference with junction-level analysis"""
    print(f"\n=== Running Baseline (Static Control) with Junction Analysis ===")
    print(f"Episodes: {num_episodes}")
    
    set_seeds(RANDOM_SEED)
    baseline_env = create_environment(BASELINE_OUTPUT_CSV, use_gui=False, fixed_ts=True)
    
    # Initialize junction analyzer
    baseline_analyzer = JunctionAnalyzer()
    baseline_analyzer.initialize_junction_mapping(baseline_env)
    
    # Initialize simple junction analyzer if enabled
    simple_baseline_analyzer = None
    if RUN_INDIVIDUAL_ANALYSIS:
        baseline_individual_dir = os.path.join(RESULTS_DIR, 'individual', 'baseline')
        simple_baseline_analyzer = SimpleJunctionAnalyzer(baseline_individual_dir)
        simple_baseline_analyzer.initialize_junction_mapping(baseline_env)
    
    baseline_rewards = []
    baseline_episode_lengths = []
    baseline_metrics_history = []
    
    for episode in range(num_episodes):
        print(f"Baseline Episode {episode + 1}/{num_episodes}")
        
        obs, _ = baseline_env.reset(seed=RANDOM_SEED + episode)
        
        episode_reward = 0.0
        done = False
        timestep = 0
        episode_metrics = []
        
        while not done:
            # Static control - no actions needed
            actions = {agent: 0 for agent in baseline_env.agents}
            
            observations, rewards, terminations, truncations, infos = baseline_env.step(actions)
            
            # Collect junction metrics
            baseline_analyzer.collect_junction_metrics(baseline_env, timestep)
            
            # Collect simple junction metrics if enabled
            if simple_baseline_analyzer:
                simple_baseline_analyzer.collect_junction_metrics(baseline_env, timestep)
            
            # Collect additional metrics for comprehensive analysis
            additional_metrics = collect_additional_metrics(baseline_env)
            episode_metrics.append(additional_metrics)
            
            episode_reward += sum(rewards.values())
            timestep += 1
            
            done = all(terminations.values()) or all(truncations.values())
        
        baseline_rewards.append(episode_reward)
        baseline_episode_lengths.append(timestep)
        baseline_metrics_history.append(episode_metrics)
        print(f"Baseline Episode {episode + 1} finished: {timestep} timesteps, Total reward: {episode_reward:.2f}")
    
    baseline_env.reset()
    baseline_env.close()
    
    avg_reward = np.mean(baseline_rewards)
    avg_length = np.mean(baseline_episode_lengths)
    
    print(f"\n=== Baseline Results Summary ===")
    print(f"Average reward: {avg_reward:.2f} ± {np.std(baseline_rewards):.2f}")
    print(f"Average episode length: {avg_length:.2f} ± {np.std(baseline_episode_lengths):.2f}")
    
    csv_file = find_csv_file(BASELINE_OUTPUT_CSV)
    if csv_file:
        print(f"Results saved to: {csv_file}")
    
    # Create junction analysis visualizations and tables
    baseline_analyzer.create_visualizations("Baseline")
    summary_df, summary_csv = baseline_analyzer.create_summary_table("Baseline")
    
    # Save individual junction analysis if enabled
    if simple_baseline_analyzer:
        simple_baseline_analyzer.save_and_plot("Baseline")
    
    return {
        'rewards': baseline_rewards,
        'episode_lengths': baseline_episode_lengths,
        'avg_reward': avg_reward,
        'avg_length': avg_length,
        'csv_file': csv_file,
        'junction_analyzer': baseline_analyzer,
        'summary_df': summary_df,
        'summary_csv': summary_csv,
        'metrics_history': baseline_metrics_history
    }

# Override the evaluate method to use correct action selection (matching transformer inference pattern)
def corrected_evaluate_with_junction_analysis(agent, env, num_episodes=10, deterministic=False):
    """
    Evaluate the trained models with corrected action selection and junction analysis
    """
    print(f"\n=== Starting Transformer Inference with Junction Analysis for {num_episodes} episodes ===")
    print(f"Action selection: {'Deterministic (argmax)' if deterministic else 'Stochastic (sampling) - same as training'}")
    
    # Initialize junction analyzer
    transformer_analyzer = JunctionAnalyzer()
    transformer_analyzer.initialize_junction_mapping(env)
    
    # Initialize simple junction analyzer if enabled
    simple_transformer_analyzer = None
    if RUN_INDIVIDUAL_ANALYSIS:
        transformer_individual_dir = os.path.join(RESULTS_DIR, 'individual', 'transformer')
        simple_transformer_analyzer = SimpleJunctionAnalyzer(transformer_individual_dir)
        simple_transformer_analyzer.initialize_junction_mapping(env)
    
    # Initialize with agent names from ts_indx (consistent naming)
    total_rewards = {agent_name: [] for agent_name in agent.ts_indx.keys()}
    episode_lengths = []
    episode_total_rewards = []
    transformer_metrics_history = []
    
    # Set all models to evaluation mode
    for model in agent.models.values():
        model.eval()
        
    # Use torch.no_grad() for efficiency during inference
    with torch.no_grad():
        for episode in range(num_episodes):
            print(f"Transformer Episode {episode + 1}/{num_episodes}")
            
            # Reset with fixed seed for reproducibility
            obs, _ = env.reset(seed=RANDOM_SEED + episode)
            
            # Reset observation history
            agent.last_k_observations = {ts: [] for ts in agent.ts_indx.keys()}
            agent.update(obs)
            
            # Initialize episode rewards with ts_indx keys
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
                        
                        # Create local graph (exactly matching training procedure)
                        agents_features, subgraph_nodes, subgraph_edge_index = agent.create_local_graph(
                            agent_name, max_lanes
                        )
                        
                        # Get action from trained model (exactly matching training forward pass)
                        model = agent.models[agent_name]
                        # Move tensors to the same device as the model (GPU)
                        agents_features = agents_features.to(agent.device)
                        subgraph_edge_index = subgraph_edge_index.to(agent.device)
                        subgraph_nodes = subgraph_nodes.to(agent.device)
                        logits = model(agents_features, subgraph_edge_index, agent_idx, subgraph_nodes)
                        # Use same action selection as training
                        if deterministic:
                            # Deterministic action for reproducible results
                            action = torch.argmax(logits).item()
                        else:
                            # Stochastic action (same as training)
                            dist = torch.distributions.Categorical(logits=logits)
                            action = dist.sample().item()
                        
                        actions[agent_name] = action
                    else:
                        # Default action for unknown agents
                        actions[agent_name] = 0
                
                # Step environment
                observations, rewards, terminations, truncations, infos = env.step(actions)
                agent.update(observations)
                
                # Collect junction metrics
                transformer_analyzer.collect_junction_metrics(env, it)
                
                # Collect simple junction metrics if enabled
                if simple_transformer_analyzer:
                    simple_transformer_analyzer.collect_junction_metrics(env, it)
                
                # Collect additional metrics
                additional_metrics = collect_additional_metrics(env)
                episode_metrics.append(additional_metrics)
                
                # Accumulate rewards only for known agents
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
            transformer_metrics_history.append(episode_metrics)
            for agent_name in agent.ts_indx.keys():
                if agent_name in episode_rewards:
                    total_rewards[agent_name].append(episode_rewards[agent_name])
                else:
                    total_rewards[agent_name].append(0.0)  # Default if agent not found
            
            print(f"Transformer Episode {episode + 1} finished after {it} timesteps, Total reward: {episode_total_reward:.2f}")
    
    # Force save CSV by calling reset one more time
    env.reset()
    
    # Calculate and print statistics with proper error handling
    print(f"\n=== Transformer Results Summary ===")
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
        print(f"Transformer results saved to: {csv_file}")
    else:
        print(f"Warning: Could not find CSV file for Transformer results")
    
    # Create junction analysis visualizations and tables
    transformer_analyzer.create_visualizations("Transformer")
    summary_df, summary_csv = transformer_analyzer.create_summary_table("Transformer")
    
    # Save individual junction analysis if enabled
    if simple_transformer_analyzer:
        simple_transformer_analyzer.save_and_plot("Transformer")
    
    return {
        'agent_rewards': total_rewards, 
        'episode_lengths': episode_lengths,
        'total_rewards': episode_total_rewards,
        'avg_reward': np.mean(episode_total_rewards),
        'avg_length': np.mean(episode_lengths),
        'csv_file': csv_file,
        'junction_analyzer': transformer_analyzer,
        'summary_df': summary_df,
        'summary_csv': summary_csv,
        'metrics_history': transformer_metrics_history
    }

# === MAIN EXECUTION ===

if __name__ == "__main__":
    # Create output log file with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_log_file = os.path.join(RESULTS_DIR, f'comprehensive_transformer_analysis_log_{timestamp}.txt')
    
    # Setup output redirection to both console and file
    tee_output = None
    original_stdout = sys.stdout
    
    try:
        # Redirect stdout to both console and file
        tee_output = TeeOutput(output_log_file)
        sys.stdout = tee_output
        
        print(f"=== COMPREHENSIVE TRANSFORMER TRAFFIC ANALYSIS SESSION ===")
        print(f"Session started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output log file: {output_log_file}")
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Note: All terminal output is being saved to the log file above")
        print(f"="*80)
        
        print(f"Starting junction analysis with {NUM_INFERENCE_EPISODES} episodes...")
        
        # Run experiments
        baseline_results = None
        transformer_results = None
        inference_env = None
        
        # 1. Run baseline inference with junction analysis FIRST
        if RUN_BASELINE_COMPARISON:
            print(f"\n=== Step 1: Running Baseline Analysis ===")
            baseline_results = run_baseline_inference_with_junction_analysis(NUM_INFERENCE_EPISODES)
            print(f"✓ Baseline analysis completed successfully!")
        
        # 2. Setup Transformer Environment and Models AFTER baseline
        print(f"\n=== Step 2: Setting up Transformer Inference Environment ===")
        set_seeds(RANDOM_SEED)
        inference_env = create_environment(OUTPUT_CSV, use_gui=USE_GUI, fixed_ts=True)
        
        # Build graph representation from the environment (exactly matching training setup)
        print("Building graph representation...")
        traffic_signals = [ts for _, ts in inference_env.aec_env.env.env.env.traffic_signals.items()]
        max_lanes = max(len(ts.lanes) for ts in traffic_signals)  # max incoming lanes
        max_green_phases = max(ts.num_green_phases for ts in traffic_signals)
        ts_phases = [ts.num_green_phases for ts in traffic_signals]
        feature_size = 2*max_lanes  # Matching training: 2*max_lanes
        hid_dim = 128  # Matching training
        num_virtual_nodes = 2  # incoming/outgoing (matching training)
        
        ts_indx, num_nodes, lanes_index, adj_list, incoming_lane_ts, outgoing_lane_ts = (
            construct_graph_representation(traffic_signals)) # adj_list: np.array [|E|, 2]
        action_mask = create_action_mask(num_nodes, max_green_phases, ts_phases)
        
        # Ensure action_mask is a tensor
        if not isinstance(action_mask, torch.Tensor):
            action_mask = torch.tensor(action_mask, dtype=torch.float32)
        
        #G = build_networkx_G(adj_list, directed=False)  # creates an undirected graph
        import networkx as nx
        G = nx.Graph()  # Create undirected graph
        for u, v in adj_list:
            G.add_edge(u, v)
        laplacian_matrix, eigenvals, eigenvecs = get_laplacian_eigenvecs(G)
        edge_index = torch.tensor(adj_list.T, dtype=torch.long, device=DEVICE)  # [2, |E|]
        
        k = 5  # Matching training
        hops = 2  # Matching training
        
        # Transformer model arguments (exactly matching training setup)
        model_args = {
            "laplacian_matrix": laplacian_matrix,
            "eigenvals": eigenvals,
            "eigenvecs": eigenvecs,
            "ts_indx": ts_indx,
            "in_features": feature_size,
            "output_features": max_green_phases,
            # Network hyperparameters (exactly matching training)
            "num_transformer_layers": 2,
            "num_proj_layers": 2,
            "hidden_features": hid_dim,
            "action_mask": action_mask
        }
        
        # Initialize PGMultiAgent (this creates the model architecture exactly as in training)
        print("Initializing Transformer models...")
        PGMultiAgent_inference = PGMultiAgent(ts_indx, edge_index, num_nodes, k, hops, model_args, DEVICE, models=None)
        
        # Validate that trained models exist for all traffic signals
        print("\n=== Validating Trained Models ===")
        missing_models = []
        for ts_id in ts_indx.keys():
            model_path = os.path.join(MODEL_DIR, f"{ts_id}_model_v2.pth")  # Correct transformer naming convention
            if os.path.exists(model_path):
                print(f"✓ Found model for {ts_id}: {model_path}")
            else:
                missing_models.append(ts_id)
                print(f"✗ Missing model for {ts_id}: {model_path}")
        
        if missing_models:
            print(f"\nERROR: Missing trained models for: {missing_models}")
            print("Please ensure all required models are trained and saved in the models directory.")
            print("Model naming convention: {traffic_signal_id}_model_v2.pth")
            exit(1)
        
        print(f"\n✓ All {len(ts_indx)} required models found!")
        
        # Load the trained models (following the same pattern as training)
        print("\n=== Loading Trained Models ===")
        pretrained_models = {}
        for ts_id in ts_indx.keys():
            model_path = os.path.join(MODEL_DIR, f"{ts_id}_model_v2.pth")
            model = PolicyNetwork(model_args).to(DEVICE)
            # Load with strict=False to handle missing 'mask' key from old models
            # The mask is already properly initialized from model_args
            state_dict = torch.load(model_path, map_location=DEVICE, weights_only=True)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            if missing_keys:
                print(f"Missing keys for {ts_id}: {missing_keys} (using default from model_args)")
            if unexpected_keys:
                print(f"Unexpected keys for {ts_id}: {unexpected_keys}")
            model.eval()  # Set to evaluation mode
            pretrained_models[ts_id] = model
            print(f"✓ Loaded model for {ts_id}")
        
        # Replace the models in PGMultiAgent
        PGMultiAgent_inference.models = pretrained_models
        
        # 3. Run Transformer inference with junction analysis
        print(f"\n=== Step 3: Starting Transformer Inference with Junction Analysis ===")
        if USE_GUI:
            print("SUMO GUI will open - you can watch the traffic simulation in real-time!")
            print("The trained Transformer models are controlling the traffic lights.")
        
        # Reset seeds before Transformer inference
        set_seeds(RANDOM_SEED)
        
        try:
            transformer_results = corrected_evaluate_with_junction_analysis(
                PGMultiAgent_inference, 
                inference_env, 
                num_episodes=NUM_INFERENCE_EPISODES,
                deterministic=USE_DETERMINISTIC_ACTIONS
            )
            
            print("\n=== Transformer Inference Completed Successfully ===")
            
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
                
                print(f"\nTransformer (Trained Models):")
                print(f"  Average Reward: {transformer_results['avg_reward']:.2f}")
                print(f"  Average Episode Length: {transformer_results['avg_length']:.2f}")
                
                # Calculate reward improvement
                reward_improvement = ((transformer_results['avg_reward'] - baseline_results['avg_reward']) / 
                                    abs(baseline_results['avg_reward'])) * 100
                print(f"\nReward Improvement: {reward_improvement:+.1f}%")
                
                # Analyze CSV metrics
                print(f"\n=== Detailed Traffic Metrics Analysis ===")
                baseline_csv_metrics = analyze_csv_metrics(baseline_results.get('csv_file'), "Baseline")
                transformer_csv_metrics = analyze_csv_metrics(transformer_results.get('csv_file'), "Transformer")
                
                # Analyze runtime metrics
                baseline_runtime_metrics = analyze_runtime_metrics(baseline_results.get('metrics_history'), "Baseline")
                transformer_runtime_metrics = analyze_runtime_metrics(transformer_results.get('metrics_history'), "Transformer")
                
                # Compare the metrics
                improvements = compare_comprehensive_results(baseline_csv_metrics, transformer_csv_metrics, 
                                             baseline_runtime_metrics, transformer_runtime_metrics)
                
            else:
                # Just show Transformer results
                if transformer_results:
                    print("\n=== Transformer Performance Summary ===")
                    total_system_reward = transformer_results['avg_reward']
                    print(f"Average Total System Reward: {total_system_reward:.2f}")
                    print(f"Average Episode Length: {transformer_results['avg_length']:.1f} steps")
                
                # Analyze Transformer CSV metrics only
                transformer_csv_metrics = analyze_csv_metrics(transformer_results.get('csv_file'), "Transformer")
                transformer_runtime_metrics = analyze_runtime_metrics(transformer_results.get('metrics_history'), "Transformer")
        
        except Exception as e:
            print(f"\nERROR during inference: {e}")
            print("Check that your models are compatible with the current network/route configuration.")
            import traceback
            traceback.print_exc()
            
        finally:
            print(f"\n{'='*100}")
            print(f"{'TRANSFORMER JUNCTION ANALYSIS SCRIPT COMPLETED':^100}")
            print(f"{'='*100}")
            print(f"Random seed used: {RANDOM_SEED}")
            print("Results are reproducible using the same seed.")
            
            if baseline_results:
                baseline_csv = baseline_results.get('csv_file') if baseline_results else "Not found"
                print(f"Baseline results: {baseline_csv}")
                print(f"Baseline visualization: junction_analysis_baseline.png")
                print(f"Baseline summary: junction_summary_baseline.csv")
                if RUN_INDIVIDUAL_ANALYSIS:
                    print(f"Baseline individual analysis: individual/baseline/")
                    
            if transformer_results:
                transformer_csv = transformer_results.get('csv_file')
                print(f"Transformer results: {transformer_csv}")
                print(f"Transformer visualization: junction_analysis_transformer.png")
                print(f"Transformer summary: junction_summary_transformer.csv")
                if RUN_INDIVIDUAL_ANALYSIS:
                    print(f"Transformer individual analysis: individual/transformer/")
                    
            print(f"\nAll visualizations and data tables have been saved to: {RESULTS_DIR}")
            print(f"Comprehensive traffic metrics analysis: displayed in console output")
            print(f"Complete terminal output log: {os.path.basename(output_log_file)}")
        
    except Exception as e:
        print(f"\nERROR during execution: {e}")
        import traceback
        traceback.print_exc()
        print(f"\nScript failed - check error details above.")
        
    finally:
        # Clean up environment if it was created
        if inference_env:
            try:
                inference_env.close()
                print("SUMO environment closed successfully.")
            except:
                print("Note: Could not properly close SUMO environment.")
                
        # Log completion and restore stdout
        print(f"\nSession completed: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Complete analysis log saved to: {output_log_file}")
        
        # Restore original stdout and close log file
        if tee_output:
            sys.stdout = original_stdout
            tee_output.close()
            print(f"\n✓ Analysis complete! Check log file: {output_log_file}")
        else:
            sys.stdout = original_stdout

