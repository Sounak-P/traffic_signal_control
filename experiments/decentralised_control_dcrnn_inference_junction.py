import os
import sys
import random
import numpy as np
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import defaultdict

# Fix OpenMP conflict issue
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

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
import datetime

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
        
# Configuration - Modify these paths for different networks/routes 
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'static_mid-area.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'mid-area.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'inference_result_dcrnn_junction')
BASELINE_OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'results', 'baseline_result_static_junction')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models','Barcelona101')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'junction_analysis')

# Create results directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Inference configuration
NUM_INFERENCE_EPISODES = 1  # Number of episodes to run for inference
USE_GUI = False  # Set to True to visualize inference with SUMO GUI
INFERENCE_SECONDS = 2000  # Simulation time for each episode
USE_DETERMINISTIC_ACTIONS = False  # Set to False to use same action selection as training
RUN_BASELINE_COMPARISON = True  # Set to True to run baseline static control comparison
RUN_INDIVIDUAL_ANALYSIS = True  # Set to True to run individual junction analysis for both baseline and DCRNN

print("=== DCRNN Traffic Signal Control - Junction-Level Analysis with Comprehensive Reporting ===")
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
    
    def create_visualizations(self, experiment_name="DCRNN"):
        """Create comprehensive visualizations of junction analysis including capacity utilization - optimized for many junctions"""
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(24, 20))  # Increased size for additional plots
        
        # 1. Network-wide metrics over time
        ax1 = plt.subplot(4, 3, 1)  # Changed to 4x3 grid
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
            display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:8] + '...' if len(name) > 8 else name 
                           for name in top_15_names]
            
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
            # Color code by utilization level
            colors = ['green' if u < 0.7 else 'yellow' if u < 0.85 else 'red' for u in utilizations]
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
        
        # 6. Over-capacity junctions analysis
        ax6 = plt.subplot(4, 3, 6)
        if bottlenecks and utilizations:
            # Identify over-capacity junctions
            over_capacity = [(name, util, bottlenecks[name]['capacity_stress']) 
                           for name, util in zip(junction_names, utilizations) 
                           if util > 0.85 and name in bottlenecks]
            
            if over_capacity:
                over_capacity.sort(key=lambda x: x[1], reverse=True)  # Sort by utilization
                oc_names = [x[0] for x in over_capacity[:15]]  # Top 15
                oc_utils = [x[1] for x in over_capacity[:15]]
                oc_stress = [x[2] for x in over_capacity[:15]]
            
                # Shorten names
                display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:8] + '...' if len(name) > 8 else name 
                               for name in oc_names]
            
                colors = plt.cm.Reds(np.linspace(0.4, 1.0, len(oc_utils)))
                bars = plt.bar(range(len(oc_utils)), [u * 100 for u in oc_utils], color=colors, alpha=0.8)
                plt.axhline(85, color='red', linestyle='--', linewidth=2, label='85% Critical Threshold')
                plt.title('Over-Capacity Junctions (>85% Utilization)')
                plt.xlabel('Junction ID')
                plt.ylabel('Capacity Utilization (%)')
                plt.xticks(range(len(oc_utils)), display_names, rotation=45, fontsize=8)
                plt.legend()
                plt.grid(True, alpha=0.3)
            
                # Add value labels
                for bar, value in zip(bars, oc_utils):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                            f'{value:.1%}', ha='center', va='bottom', fontsize=7)
            else:
                plt.text(0.5, 0.5, 'No Over-Capacity\nJunctions Found', 
                        ha='center', va='center', transform=ax6.transAxes, fontsize=12)
                plt.title('Over-Capacity Junctions (>85% Utilization)')
        
        # 7. Utilization vs Performance scatter
        ax7 = plt.subplot(4, 3, 7)
        if junction_names and avg_waiting_times and utilizations and avg_speeds:
            # Color by speed for better insight
            scatter = plt.scatter(utilizations, avg_waiting_times, c=avg_speeds, cmap='viridis', 
                               s=60, alpha=0.7, edgecolors='black')
            plt.colorbar(scatter, label='Avg Speed (m/s)')
            plt.xlabel('Capacity Utilization')
            plt.ylabel('Average Waiting Time (s)')
            plt.title('Utilization vs Waiting Time\n(Color = Speed)')
            plt.grid(True, alpha=0.3)
            
            # Add capacity threshold lines
            plt.axvline(0.85, color='red', linestyle='--', alpha=0.7, label='Critical Utilization')
            plt.axvline(0.7, color='orange', linestyle='--', alpha=0.7, label='High Utilization')
            plt.legend()
        
        # 8. Capacity efficiency categories
        ax8 = plt.subplot(4, 3, 8)
        if utilizations:
            # Categorize junctions by utilization efficiency
            under_utilized = sum(1 for u in utilizations if u < 0.5)
            well_utilized = sum(1 for u in utilizations if 0.5 <= u < 0.85)
            over_utilized = sum(1 for u in utilizations if u >= 0.85)
            
            labels = ['Under-utilized\n(<50%)', 'Well-utilized\n(50%-85%)', 'Over-utilized\n(≥85%)']
            sizes = [under_utilized, well_utilized, over_utilized]
            colors = ['lightblue', 'lightgreen', 'lightcoral']
            
            plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            plt.title('Junction Capacity Utilization Categories')
        
        # 9. Theoretical vs Practical capacity comparison
        ax9 = plt.subplot(4, 3, 9)
        if theoretical_capacities and practical_capacities:
            plt.scatter(theoretical_capacities, practical_capacities, alpha=0.6, s=50, edgecolors='black')
            
            # Add diagonal line for reference
            max_cap = max(max(theoretical_capacities), max(practical_capacities))
            plt.plot([0, max_cap], [0, max_cap], 'r--', alpha=0.7, label='Equal Capacity Line')
            
            plt.xlabel('Theoretical Capacity (veh/h)')
            plt.ylabel('Practical Capacity (veh/h)')
            plt.title('Theoretical vs Practical Capacity')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 10. Network capacity summary
        ax10 = plt.subplot(4, 3, 10)
        if theoretical_capacities and practical_capacities and throughputs:
            # Network-wide capacity metrics
            total_theoretical = sum(theoretical_capacities)
            total_practical = sum(practical_capacities)
            total_throughput = sum(throughputs)
            
            # Convert to hourly rates (assuming simulation time)
            sim_hours = len(self.network_metrics['timesteps']) / 3600.0 if self.network_metrics['timesteps'] else 1.0
            hourly_throughput = total_throughput / sim_hours if sim_hours > 0 else 0
            
            metrics = ['Total Theoretical\nCapacity', 'Total Practical\nCapacity', 'Actual Network\nThroughput']
            values = [total_theoretical, total_practical, hourly_throughput]
            colors = ['skyblue', 'orange', 'lightgreen']
            
            bars = plt.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')
            plt.title('Network Capacity Summary (veh/h)')
            plt.ylabel('Vehicles per Hour')
            plt.xticks(rotation=15)
            
            # Add value labels
            for bar, value in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                        f'{value:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            # Add utilization percentage
            if total_practical > 0:
                util_pct = (hourly_throughput / total_practical) * 100
                plt.text(0.5, 0.95, f'Network Utilization: {util_pct:.1f}%', 
                        transform=ax10.transAxes, ha='center', va='top', 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                        fontsize=12, fontweight='bold')
        
        # 11. Junction capacity vs lane count
        ax11 = plt.subplot(4, 3, 11)
        if self.junction_capacity:
            lane_counts = []
            capacities = []
            
            for junction_id in junction_names:
                if junction_id in self.junction_capacity:
                    cap_data = self.junction_capacity[junction_id]
                    lane_counts.append(cap_data.get('num_lanes', 0))
                    capacities.append(cap_data.get('practical_capacity', 0))
            
            if lane_counts and capacities:
                plt.scatter(lane_counts, capacities, alpha=0.6, s=50, edgecolors='black')
                plt.xlabel('Number of Lanes')
                plt.ylabel('Practical Capacity (veh/h)')
                plt.title('Junction Capacity vs Lane Count')
                plt.grid(True, alpha=0.3)
                
                # Add trend line
                if len(lane_counts) > 1:
                    z = np.polyfit(lane_counts, capacities, 1)
                    p = np.poly1d(z)
                    plt.plot(sorted(set(lane_counts)), [p(x) for x in sorted(set(lane_counts))], 
                            "r--", alpha=0.8, linewidth=2, label=f'Trend: ~{z[0]:.0f} veh/h per lane')
            plt.legend()
        
        # 12. Bottleneck severity with capacity stress
        ax12 = plt.subplot(4, 3, 12)
        if bottlenecks:
            # Get capacity stress data
            stress_data = [(name, data['capacity_stress'], data['practical_utilization']) 
                          for name, data in bottlenecks.items()]
            stress_data.sort(key=lambda x: x[1], reverse=True)
            
            if stress_data:
                top_stress = stress_data[:15]  # Top 15 by stress
                stress_names = [x[0] for x in top_stress]
                stress_values = [x[1] for x in top_stress]
                stress_utils = [x[2] for x in top_stress]
                
                # Shorten names
                display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:8] + '...' if len(name) > 8 else name 
                               for name in stress_names]
                
                # Color by utilization level
                colors = ['red' if u > 0.85 else 'orange' if u > 0.7 else 'yellow' for u in stress_utils]
                bars = plt.bar(range(len(stress_values)), stress_values, color=colors, alpha=0.8, edgecolor='black')
                
                plt.title('Junction Capacity Stress Analysis')
                plt.xlabel('Junction ID')
                plt.ylabel('Capacity Stress Factor')
                plt.xticks(range(len(stress_values)), display_names, rotation=45, fontsize=8)
                plt.grid(True, alpha=0.3)
            
                # Add value labels
                for bar, value in zip(bars, stress_values):
                    if value > 0:
                        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stress_values)*0.01,
                                f'{value:.1f}', ha='center', va='bottom', fontsize=7)
            else:
                plt.text(0.5, 0.5, 'No Capacity Stress\nDetected', 
                        ha='center', va='center', transform=ax12.transAxes, fontsize=12)
                plt.title('Junction Capacity Stress Analysis')
        
        plt.tight_layout()
        
        # Save the visualization
        output_file = os.path.join(RESULTS_DIR, f'junction_analysis_{experiment_name.lower()}.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Junction analysis visualization with capacity metrics saved to: {output_file}")
        
        # Create additional focused visualizations
        self._create_detailed_bottleneck_analysis(experiment_name)
        self._create_performance_summary_chart(experiment_name)
        self._create_capacity_analysis_chart(experiment_name)
        
        # Create simple relationship visualizations
        self.create_simple_relationship_visualizations(experiment_name)
        
        return output_file
    
    def _create_detailed_bottleneck_analysis(self, experiment_name="DCRNN"):
        """Create a detailed bottleneck analysis chart"""
        bottlenecks = self.identify_bottlenecks()
        
        if not bottlenecks:
            return
        
        # Sort bottlenecks by score
        bottleneck_items = list(bottlenecks.items())
        bottleneck_items.sort(key=lambda x: x[1]['score'], reverse=True)
        
        # Take top 20 worst bottlenecks
        top_20 = bottleneck_items[:20]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left plot: Bottleneck components breakdown
        names = [item[0] for item in top_20]
        waiting_times = [item[1]['avg_waiting_time'] for item in top_20]
        queue_lengths = [item[1]['avg_queue_length'] for item in top_20]
        speed_penalties = [(10 - min(item[1]['avg_speed'], 10)) for item in top_20]
        stopped_ratios = [item[1]['stopped_time_ratio'] for item in top_20]
        
        # Shorten names for display
        display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:10] + '...' if len(name) > 10 else name 
                       for name in names]
        
        x = np.arange(len(top_20))
        width = 0.8
        
        # Stacked bar chart showing bottleneck components
        p1 = ax1.bar(x, [w*0.3 for w in waiting_times], width, label='Waiting Time (×0.3)', alpha=0.8)
        p2 = ax1.bar(x, [q*0.3 for q in queue_lengths], width, bottom=[w*0.3 for w in waiting_times], label='Queue Length (×0.3)', alpha=0.8)
        p3 = ax1.bar(x, [s*0.2 for s in speed_penalties], width, 
                    bottom=[w*0.3 + q*0.3 for w, q in zip(waiting_times, queue_lengths)], 
                    label='Speed Penalty (×0.2)', alpha=0.8)
        p4 = ax1.bar(x, [r*0.2 for r in stopped_ratios], width,
                    bottom=[w*0.3 + q*0.3 + s*0.2 for w, q, s in zip(waiting_times, queue_lengths, speed_penalties)],
                    label='Stopped Ratio (×0.2)', alpha=0.8)
        
        ax1.set_title('Top 20 Bottlenecks - Component Breakdown')
        ax1.set_xlabel('Junction ID')
        ax1.set_ylabel('Bottleneck Score Components')
        ax1.set_xticks(x)
        ax1.set_xticklabels(display_names, rotation=45, fontsize=8)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Right plot: Throughput vs Bottleneck Score
        throughputs = [self.junction_metrics[name]['cars_passed'] for name in names]
        scores = [item[1]['score'] for item in top_20]
        
        scatter = ax2.scatter(scores, throughputs, c=waiting_times, cmap='Reds', s=100, alpha=0.7, edgecolors='black')
        ax2.set_xlabel('Bottleneck Score')
        ax2.set_ylabel('Cars Passed (Throughput)')
        ax2.set_title('Bottleneck Score vs Throughput\n(Color = Waiting Time)')
        plt.colorbar(scatter, ax=ax2, label='Avg Waiting Time (s)')
        ax2.grid(True, alpha=0.3)
        
        # Add annotations for worst 5
        for i, (name, throughput, score) in enumerate(zip(display_names[:5], throughputs[:5], scores[:5])):
            ax2.annotate(f'{name}', (score, throughput), xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.tight_layout()
        
        # Save bottleneck analysis
        bottleneck_file = os.path.join(RESULTS_DIR, f'bottleneck_analysis_{experiment_name.lower()}.png')
        plt.savefig(bottleneck_file, dpi=300, bbox_inches='tight')
        print(f"Detailed bottleneck analysis saved to: {bottleneck_file}")
        
        plt.close()
    
    def _create_performance_summary_chart(self, experiment_name="DCRNN"):
        """Create a performance summary dashboard"""
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Network performance over time
        ax1.plot(self.network_metrics['timesteps'], self.network_metrics['total_cars'], 
                'b-', linewidth=2, label='Total Cars')
        ax1_twin = ax1.twinx()
        ax1_twin.plot(self.network_metrics['timesteps'], self.network_metrics['average_speeds'], 
                     'r-', linewidth=2, label='Avg Speed', alpha=0.7)
        
        ax1.set_xlabel('Timestep')
        ax1.set_ylabel('Total Cars', color='b')
        ax1_twin.set_ylabel('Average Speed (m/s)', color='r')
        ax1.set_title('Network Performance Over Time')
        ax1.grid(True, alpha=0.3)
        
        # Junction performance distribution
        junction_names = list(self.junction_metrics.keys())
        throughputs = [self.junction_metrics[j]['cars_passed'] for j in junction_names]
        
        ax2.hist(throughputs, bins=25, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
        ax2.axvline(np.mean(throughputs), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(throughputs):.1f}')
        ax2.axvline(np.median(throughputs), color='orange', linestyle='--', linewidth=2, label=f'Median: {np.median(throughputs):.1f}')
        ax2.set_xlabel('Cars Passed')
        ax2.set_ylabel('Number of Junctions')
        ax2.set_title(f'Throughput Distribution ({len(junction_names)} Junctions)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Performance metrics summary
        bottlenecks = self.identify_bottlenecks()
        if bottlenecks:
            waiting_times = [data['avg_waiting_time'] for data in bottlenecks.values()]
            queue_lengths = [data['avg_queue_length'] for data in bottlenecks.values()]
            speeds = [data['avg_speed'] for data in bottlenecks.values()]
            
            metrics = ['Waiting Time\n(seconds)', 'Queue Length\n(vehicles)', 'Speed\n(m/s)']
            values = [np.mean(waiting_times), np.mean(queue_lengths), np.mean(speeds)]
            stds = [np.std(waiting_times), np.std(queue_lengths), np.std(speeds)]
            
            bars = ax3.bar(metrics, values, yerr=stds, capsize=5, color=['orange', 'lightcoral', 'lightblue'], 
                          edgecolor='black', alpha=0.7)
            ax3.set_title('Average Junction Performance Metrics')
            ax3.set_ylabel('Value')
            ax3.grid(True, alpha=0.3)
            
            # Add value labels
            for bar, value, std in zip(bars, values, stds):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + max(values)*0.01,
                        f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Network summary statistics
        if self.network_metrics['total_cars']:
            stats_labels = ['Max Cars', 'Avg Cars', 'Total Timesteps', 'Peak Throughput']
            stats_values = [
                max(self.network_metrics['total_cars']),
                np.mean(self.network_metrics['total_cars']),
                len(self.network_metrics['timesteps']),
                max(self.network_metrics['system_throughput']) if self.network_metrics['system_throughput'] else 0
            ]
            
            colors = ['skyblue', 'lightgreen', 'gold', 'lightcoral']
            bars = ax4.bar(stats_labels, stats_values, color=colors, edgecolor='black', alpha=0.7)
            ax4.set_title('Network Summary Statistics')
            ax4.set_ylabel('Count')
            
            # Add value labels
            for bar, value in zip(bars, stats_values):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stats_values)*0.01,
                        f'{value:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save performance summary
        summary_file = os.path.join(RESULTS_DIR, f'performance_summary_{experiment_name.lower()}.png')
        plt.savefig(summary_file, dpi=300, bbox_inches='tight')
        print(f"Performance summary saved to: {summary_file}")
        
        plt.close()
    
    def create_summary_table(self, experiment_name="DCRNN"):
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
        
        # Print summary to console
        print(f"\n=== Junction Summary Table with Capacity Analysis ({experiment_name}) ===")
        
        # Create a display version with key metrics only
        display_df = df[['Junction_ID', 'Cars_Passed', 'Practical_Capacity', 'Practical_Utilization', 
                        'Hourly_Throughput', 'Avg_Waiting_Time', 'Bottleneck_Score', 'Num_Lanes']].copy()
        
        # Format the utilization as percentage
        display_df['Utilization_Pct'] = (display_df['Practical_Utilization'] * 100).round(1)
        display_df = display_df.drop('Practical_Utilization', axis=1)
        
        # Round numeric columns for better display
        numeric_columns = ['Cars_Passed', 'Practical_Capacity', 'Hourly_Throughput', 'Avg_Waiting_Time', 'Bottleneck_Score']
        for col in numeric_columns:
            if col in display_df.columns:
                display_df[col] = display_df[col].round(2)
        
        print(display_df.to_string(index=False))
        
        # Network summary with capacity information
        if self.network_metrics['total_cars']:
            print(f"\n=== Network Summary with Capacity Analysis ===")
            print(f"Max vehicles in network: {max(self.network_metrics['total_cars'])}")
            print(f"Avg vehicles in network: {np.mean(self.network_metrics['total_cars']):.1f}")
            print(f"Total simulation timesteps: {len(self.network_metrics['timesteps'])}")
            print(f"Average network speed: {np.mean(self.network_metrics['average_speeds']):.2f} m/s")
            print(f"Total waiting time: {sum(self.network_metrics['total_waiting_time']):.1f} s")
            
            # Calculate network capacity totals
            total_theoretical_capacity = df['Theoretical_Capacity'].sum()
            total_practical_capacity = df['Practical_Capacity'].sum()
            total_hourly_throughput = df['Hourly_Throughput'].sum()
            
            print(f"\n=== Network Capacity Totals ===")
            print(f"Total theoretical capacity: {total_theoretical_capacity:,.0f} veh/h")
            print(f"Total practical capacity: {total_practical_capacity:,.0f} veh/h")
            print(f"Total hourly throughput: {total_hourly_throughput:,.0f} veh/h")
            
            if total_practical_capacity > 0:
                network_utilization = total_hourly_throughput / total_practical_capacity
                print(f"Overall network utilization: {network_utilization:.1%}")
                
                # Capacity utilization analysis
                critical_junctions = len(df[df['Practical_Utilization'] > 0.85])
                high_util_junctions = len(df[(df['Practical_Utilization'] > 0.7) & (df['Practical_Utilization'] <= 0.85)])
                normal_junctions = len(df[df['Practical_Utilization'] <= 0.7])
                
                print(f"\n=== Junction Utilization Distribution ===")
                print(f"Normal utilization (≤70%): {normal_junctions} junctions")
                print(f"High utilization (70-85%): {high_util_junctions} junctions")
                print(f"Critical utilization (>85%): {critical_junctions} junctions")
                
                if critical_junctions > 0:
                    print(f"⚠️  WARNING: {critical_junctions} junctions are operating at critical capacity!")
                    # Show the most critical junctions
                    critical_df = df[df['Practical_Utilization'] > 0.85].head(5)
                    print(f"\nTop 5 Critical Junctions:")
                    for _, row in critical_df.iterrows():
                        print(f"  {row['Junction_ID']}: {row['Practical_Utilization']:.1%} utilization")
        
        return df, csv_file
    
    def _create_capacity_analysis_chart(self, experiment_name="DCRNN"):
        """Create a detailed capacity analysis chart focusing on utilization and efficiency"""
        
        if not self.junction_capacity:
            print("No capacity data available for detailed analysis")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        junction_names = list(self.junction_metrics.keys())
        
        # Get capacity and utilization data
        utilization_data = []
        efficiency_data = []
        capacity_data = []
        
        for junction_id in junction_names:
            util_info = self.get_junction_utilization(junction_id)
            cap_info = self.junction_capacity.get(junction_id, {})
            
            utilization_data.append({
                'name': junction_id,
                'theoretical_util': util_info.get('theoretical_utilization', 0),
                'practical_util': util_info.get('practical_utilization', 0),
                'hourly_throughput': util_info.get('hourly_throughput', 0),
                'theoretical_capacity': util_info.get('theoretical_capacity', 0),
                'practical_capacity': util_info.get('practical_capacity', 0)
            })
            
            # Calculate efficiency (throughput per lane)
            num_lanes = cap_info.get('num_lanes', 1)
            throughput_per_lane = util_info.get('hourly_throughput', 0) / num_lanes if num_lanes > 0 else 0
            
            efficiency_data.append({
                'name': junction_id,
                'throughput_per_lane': throughput_per_lane,
                'capacity_per_lane': cap_info.get('capacity_per_lane_practical', 0),
                'num_lanes': num_lanes
            })
        
        # 1. Capacity Utilization Comparison (Theoretical vs Practical)
        practical_utils = [d['practical_util'] for d in utilization_data]
        theoretical_utils = [d['theoretical_util'] for d in utilization_data]
        
        ax1.scatter(theoretical_utils, practical_utils, alpha=0.6, s=50, edgecolors='black')
        
        # Add diagonal line
        max_util = max(max(practical_utils), max(theoretical_utils))
        ax1.plot([0, max_util], [0, max_util], 'r--', alpha=0.7, label='Equal Utilization Line')
        
        # Add capacity threshold lines
        ax1.axhline(0.85, color='red', linestyle=':', alpha=0.7, label='85% Critical')
        ax1.axvline(0.85, color='red', linestyle=':', alpha=0.7)
        ax1.axhline(0.7, color='orange', linestyle=':', alpha=0.7, label='70% High')
        ax1.axvline(0.7, color='orange', linestyle=':', alpha=0.7)
        
        ax1.set_xlabel('Theoretical Utilization')
        ax1.set_ylabel('Practical Utilization')
        ax1.set_title('Capacity Utilization: Theoretical vs Practical')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Junction Efficiency Analysis (Throughput per Lane)
        lane_counts = [d['num_lanes'] for d in efficiency_data]
        throughput_per_lane = [d['throughput_per_lane'] for d in efficiency_data]
        
        # Color by number of lanes
        scatter = ax2.scatter(lane_counts, throughput_per_lane, 
                            c=lane_counts, cmap='viridis', s=60, alpha=0.7, edgecolors='black')
        plt.colorbar(scatter, ax=ax2, label='Number of Lanes')
        
        ax2.set_xlabel('Number of Lanes')
        ax2.set_ylabel('Throughput per Lane (veh/h/lane)')
        ax2.set_title('Junction Efficiency: Throughput per Lane')
        ax2.grid(True, alpha=0.3)
        
        # Add average line
        if throughput_per_lane:
            avg_throughput_per_lane = np.mean(throughput_per_lane)
            ax2.axhline(avg_throughput_per_lane, color='red', linestyle='--', 
                       label=f'Average: {avg_throughput_per_lane:.0f} veh/h/lane')
            ax2.legend()
        
        # 3. Capacity Utilization Distribution by Category
        over_85 = [d['practical_util'] for d in utilization_data if d['practical_util'] > 0.85]
        between_70_85 = [d['practical_util'] for d in utilization_data if 0.7 <= d['practical_util'] <= 0.85]
        under_70 = [d['practical_util'] for d in utilization_data if d['practical_util'] < 0.7]
        
        categories = ['Under 70%\n(Normal)', '70%-85%\n(High)', 'Over 85%\n(Critical)']
        counts = [len(under_70), len(between_70_85), len(over_85)]
        colors = ['lightgreen', 'orange', 'red']
        
        bars = ax3.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
        ax3.set_title('Junction Count by Utilization Level')
        ax3.set_ylabel('Number of Junctions')
        
        # Add value labels
        for bar, count in zip(bars, counts):
            if count > 0:
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                        f'{count}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax3.grid(True, alpha=0.3)
        
        # 4. Capacity vs Demand Comparison for Top Junctions
        # Sort by practical utilization and take top 15
        sorted_utils = sorted(utilization_data, key=lambda x: x['practical_util'], reverse=True)
        top_15 = sorted_utils[:15]
        
        if top_15:
            names = [d['name'] for d in top_15]
            practical_caps = [d['practical_capacity'] for d in top_15]
            hourly_throughputs = [d['hourly_throughput'] for d in top_15]
            
            # Shorten names
            display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:8] + '...' if len(name) > 8 else name 
                           for name in names]
            
            x = np.arange(len(display_names))
            width = 0.35
            
            bars1 = ax4.bar(x - width/2, practical_caps, width, label='Practical Capacity', 
                          color='orange', alpha=0.7)
            bars2 = ax4.bar(x + width/2, hourly_throughputs, width, label='Actual Throughput', 
                          color='skyblue', alpha=0.7)
            
            ax4.set_xlabel('Junction ID')
            ax4.set_ylabel('Vehicles per Hour')
            ax4.set_title('Top 15 Utilized Junctions: Capacity vs Demand')
            ax4.set_xticks(x)
            ax4.set_xticklabels(display_names, rotation=45, fontsize=8)
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # Add utilization percentages as text
            for i, (cap, demand) in enumerate(zip(practical_caps, hourly_throughputs)):
                if cap > 0:
                    util_pct = (demand / cap) * 100
                    color = 'red' if util_pct > 85 else 'orange' if util_pct > 70 else 'green'
                    ax4.text(i, max(cap, demand) + max(max(practical_caps), max(hourly_throughputs)) * 0.02,
                           f'{util_pct:.0f}%', ha='center', va='bottom', fontsize=8, 
                           color=color, fontweight='bold')
        
        plt.tight_layout()
        
        # Save capacity analysis
        capacity_file = os.path.join(RESULTS_DIR, f'capacity_analysis_{experiment_name.lower()}.png')
        plt.savefig(capacity_file, dpi=300, bbox_inches='tight')
        print(f"Detailed capacity analysis saved to: {capacity_file}")
        
        plt.close()
        
        # Print capacity summary statistics
        self._print_capacity_summary(utilization_data, efficiency_data)
    
    def _print_capacity_summary(self, utilization_data, efficiency_data):
        """Print summary statistics about network capacity utilization"""
        
        print(f"\n{'='*80}")
        print(f"{'NETWORK CAPACITY ANALYSIS SUMMARY':^80}")
        print(f"{'='*80}")
        
        # Overall utilization statistics
        practical_utils = [d['practical_util'] for d in utilization_data if d['practical_util'] > 0]
        theoretical_utils = [d['theoretical_util'] for d in utilization_data if d['theoretical_util'] > 0]
        
        if practical_utils:
            print(f"\n=== Capacity Utilization Statistics ===")
            print(f"Average practical utilization: {np.mean(practical_utils):.1%}")
            print(f"Maximum practical utilization: {np.max(practical_utils):.1%}")
            print(f"Standard deviation: {np.std(practical_utils):.1%}")
            
            # Count junctions by utilization level
            critical = sum(1 for u in practical_utils if u > 0.85)
            high = sum(1 for u in practical_utils if 0.7 <= u <= 0.85)
            normal = sum(1 for u in practical_utils if u < 0.7)
            
            print(f"\n=== Junction Distribution by Utilization Level ===")
            print(f"Normal operation (<70%): {normal} junctions ({normal/len(practical_utils)*100:.1f}%)")
            print(f"High utilization (70-85%): {high} junctions ({high/len(practical_utils)*100:.1f}%)")
            print(f"Critical utilization (>85%): {critical} junctions ({critical/len(practical_utils)*100:.1f}%)")
        
        # Efficiency statistics
        throughput_per_lane = [d['throughput_per_lane'] for d in efficiency_data if d['throughput_per_lane'] > 0]
        
        if throughput_per_lane:
            print(f"\n=== Efficiency Statistics ===")
            print(f"Average throughput per lane: {np.mean(throughput_per_lane):.0f} veh/h/lane")
            print(f"Maximum throughput per lane: {np.max(throughput_per_lane):.0f} veh/h/lane")
            print(f"Minimum throughput per lane: {np.min(throughput_per_lane):.0f} veh/h/lane")
        
        # Network totals
        total_theoretical_cap = sum(d['theoretical_capacity'] for d in utilization_data)
        total_practical_cap = sum(d['practical_capacity'] for d in utilization_data)
        total_throughput = sum(d['hourly_throughput'] for d in utilization_data)
        
        print(f"\n=== Network Capacity Summary ===")
        print(f"Total theoretical capacity: {total_theoretical_cap:,.0f} veh/h")
        print(f"Total practical capacity: {total_practical_cap:,.0f} veh/h")
        print(f"Total network throughput: {total_throughput:,.0f} veh/h")
        
        if total_practical_cap > 0:
            network_utilization = total_throughput / total_practical_cap
            print(f"Overall network utilization: {network_utilization:.1%}")
            
            if network_utilization > 0.85:
                print("⚠️  WARNING: Network is operating at critical capacity!")
            elif network_utilization > 0.7:
                print("⚠️  CAUTION: Network is operating at high capacity")
            else:
                print("✅ Network capacity is adequate")
        
        print(f"{'='*80}")
    
    def create_simple_relationship_visualizations(self, experiment_name="DCRNN"):
        """Create simple, easy-to-understand visualizations showing relationships between key metrics"""
        
        print(f"\n=== Creating Simple Relationship Visualizations for {experiment_name} ===")
        
        # Collect data for all junctions
        junction_names = list(self.junction_metrics.keys())
        if not junction_names:
            print("No junction data available for visualization")
            return
        
        # Extract key metrics
        cars_passed = []
        avg_waiting_times = []
        avg_queue_lengths = []
        avg_speeds = []
        total_stopped_times = []
        
        for junction_id in junction_names:
            data = self.junction_metrics[junction_id]
            
            cars_passed.append(data['cars_passed'])
            avg_waiting_times.append(np.mean(data['waiting_times']) if data['waiting_times'] else 0)
            avg_queue_lengths.append(np.mean(data['queue_lengths']) if data['queue_lengths'] else 0)
            avg_speeds.append(np.mean(data['speeds']) if data['speeds'] else 0)
            total_stopped_times.append(data['total_stopped_time'])
        
        # Create figure with 6 simple plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Simple Traffic Metrics Relationships - {experiment_name}', fontsize=16, fontweight='bold')
        
        # 1. Cars Passed vs Waiting Time (Most Important Relationship)
        ax1 = axes[0, 0]
        scatter1 = ax1.scatter(cars_passed, avg_waiting_times, c='red', s=50, alpha=0.7, edgecolors='black')
        ax1.set_xlabel('Cars Passed (Total Throughput)', fontsize=12)
        ax1.set_ylabel('Average Waiting Time (seconds)', fontsize=12)
        ax1.set_title('More Cars Passed = Less Waiting?\n(Lower is Better for Waiting)', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add correlation coefficient
        if len(cars_passed) > 1:
            correlation1 = np.corrcoef(cars_passed, avg_waiting_times)[0, 1]
            ax1.text(0.05, 0.95, f'Correlation: {correlation1:.3f}', transform=ax1.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                    fontsize=10, fontweight='bold')
        
        # 2. Cars Passed vs Queue Length
        ax2 = axes[0, 1]
        scatter2 = ax2.scatter(cars_passed, avg_queue_lengths, c='orange', s=50, alpha=0.7, edgecolors='black')
        ax2.set_xlabel('Cars Passed (Total Throughput)', fontsize=12)
        ax2.set_ylabel('Average Queue Length (vehicles)', fontsize=12)
        ax2.set_title('More Cars Passed = Longer Queues?\n(Lower is Better for Queues)', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        if len(cars_passed) > 1:
            correlation2 = np.corrcoef(cars_passed, avg_queue_lengths)[0, 1]
            ax2.text(0.05, 0.95, f'Correlation: {correlation2:.3f}', transform=ax2.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                    fontsize=10, fontweight='bold')
        
        # 3. Cars Passed vs Speed
        ax3 = axes[0, 2]
        scatter3 = ax3.scatter(cars_passed, avg_speeds, c='green', s=50, alpha=0.7, edgecolors='black')
        ax3.set_xlabel('Cars Passed (Total Throughput)', fontsize=12)
        ax3.set_ylabel('Average Speed (m/s)', fontsize=12)
        ax3.set_title('More Cars Passed = Higher Speed?\n(Higher is Better for Speed)', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        if len(cars_passed) > 1:
            correlation3 = np.corrcoef(cars_passed, avg_speeds)[0, 1]
            ax3.text(0.05, 0.95, f'Correlation: {correlation3:.3f}', transform=ax3.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                    fontsize=10, fontweight='bold')
        
        # 4. Waiting Time vs Queue Length (Should be strongly correlated)
        ax4 = axes[1, 0]
        scatter4 = ax4.scatter(avg_waiting_times, avg_queue_lengths, c='purple', s=50, alpha=0.7, edgecolors='black')
        ax4.set_xlabel('Average Waiting Time (seconds)', fontsize=12)
        ax4.set_ylabel('Average Queue Length (vehicles)', fontsize=12)
        ax4.set_title('Waiting Time vs Queue Length\n(Should Move Together)', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        if len(avg_waiting_times) > 1:
            correlation4 = np.corrcoef(avg_waiting_times, avg_queue_lengths)[0, 1]
            ax4.text(0.05, 0.95, f'Correlation: {correlation4:.3f}', transform=ax4.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                    fontsize=10, fontweight='bold')
        
        # 5. Speed vs Waiting Time (Should be negatively correlated)
        ax5 = axes[1, 1]
        scatter5 = ax5.scatter(avg_speeds, avg_waiting_times, c='brown', s=50, alpha=0.7, edgecolors='black')
        ax5.set_xlabel('Average Speed (m/s)', fontsize=12)
        ax5.set_ylabel('Average Waiting Time (seconds)', fontsize=12)
        ax5.set_title('Speed vs Waiting Time\n(Higher Speed = Less Waiting?)', fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        if len(avg_speeds) > 1:
            correlation5 = np.corrcoef(avg_speeds, avg_waiting_times)[0, 1]
            ax5.text(0.05, 0.95, f'Correlation: {correlation5:.3f}', transform=ax5.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                    fontsize=10, fontweight='bold')
        
        # 6. Performance Summary: Best vs Worst Junctions
        ax6 = axes[1, 2]
        
        # Identify best and worst performing junctions
        # Best = high throughput + low waiting time
        performance_score = [(cp / (awt + 1)) for cp, awt in zip(cars_passed, avg_waiting_times)]  # Add 1 to avoid division by zero
        
        # Get top 5 and bottom 5
        junction_performance = list(zip(junction_names, cars_passed, avg_waiting_times, performance_score))
        junction_performance.sort(key=lambda x: x[3], reverse=True)
        
        top_5 = junction_performance[:5]
        bottom_5 = junction_performance[-5:]
        
        # Create comparison
        categories = ['Top 5\nJunctions', 'Bottom 5\nJunctions']
        avg_throughput = [np.mean([x[1] for x in top_5]), np.mean([x[1] for x in bottom_5])]
        avg_waiting = [np.mean([x[2] for x in top_5]), np.mean([x[2] for x in bottom_5])]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax6.bar(x - width/2, avg_throughput, width, label='Avg Cars Passed', color='lightblue', alpha=0.8)
        ax6_twin = ax6.twinx()
        bars2 = ax6_twin.bar(x + width/2, avg_waiting, width, label='Avg Waiting Time', color='lightcoral', alpha=0.8)
        
        ax6.set_xlabel('Junction Groups', fontsize=12)
        ax6.set_ylabel('Average Cars Passed', color='blue', fontsize=12)
        ax6_twin.set_ylabel('Average Waiting Time (s)', color='red', fontsize=12)
        ax6.set_title('Best vs Worst Performing Junctions', fontweight='bold')
        ax6.set_xticks(x)
        ax6.set_xticklabels(categories)
        
        # Add value labels
        for bar, value in zip(bars1, avg_throughput):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(avg_throughput)*0.02,
                    f'{value:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color='blue')
        
        for bar, value in zip(bars2, avg_waiting):
            ax6_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(avg_waiting)*0.02,
                         f'{value:.1f}s', ha='center', va='bottom', fontsize=10, fontweight='bold', color='red')
        
        # Create combined legend
        lines1, labels1 = ax6.get_legend_handles_labels()
        lines2, labels2 = ax6_twin.get_legend_handles_labels()
        ax6.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.tight_layout()
        
        # Save the simple visualization
        simple_output_file = os.path.join(RESULTS_DIR, f'simple_relationships_{experiment_name.lower()}.png')
        plt.savefig(simple_output_file, dpi=300, bbox_inches='tight')
        print(f"Simple relationship visualization saved to: {simple_output_file}")
        
        # Print key insights
        self._print_simple_insights(cars_passed, avg_waiting_times, avg_queue_lengths, avg_speeds, 
                                   top_5, bottom_5, experiment_name)
        
        plt.close()
        return simple_output_file
    
    def _print_simple_insights(self, cars_passed, avg_waiting_times, avg_queue_lengths, avg_speeds, 
                              top_5, bottom_5, experiment_name):
        """Print simple, easy-to-understand insights from the traffic data"""
        
        print(f"\n{'='*80}")
        print(f"{'SIMPLE INSIGHTS FOR ' + experiment_name.upper():^80}")
        print(f"{'='*80}")
        
        if len(cars_passed) > 1:
            # Basic statistics
            print(f"\n📊 BASIC STATISTICS:")
            print(f"   Total Junctions Analyzed: {len(cars_passed)}")
            print(f"   Average Cars Passed per Junction: {np.mean(cars_passed):.1f}")
            print(f"   Average Waiting Time per Junction: {np.mean(avg_waiting_times):.1f} seconds")
            print(f"   Average Queue Length per Junction: {np.mean(avg_queue_lengths):.1f} vehicles")
            print(f"   Average Speed per Junction: {np.mean(avg_speeds):.1f} m/s")
            
            # Key relationships
            print(f"\n🔗 KEY RELATIONSHIPS:")
            
            corr_throughput_waiting = np.corrcoef(cars_passed, avg_waiting_times)[0, 1]
            corr_throughput_queue = np.corrcoef(cars_passed, avg_queue_lengths)[0, 1]
            corr_speed_waiting = np.corrcoef(avg_speeds, avg_waiting_times)[0, 1]
            corr_waiting_queue = np.corrcoef(avg_waiting_times, avg_queue_lengths)[0, 1]
            
            print(f"   Cars Passed ↔ Waiting Time: {corr_throughput_waiting:+.3f}")
            if corr_throughput_waiting < -0.3:
                print(f"     ✅ GOOD: More cars passed = less waiting (efficient)")
            elif corr_throughput_waiting > 0.3:
                print(f"     ⚠️  CONCERN: More cars passed = more waiting (congestion)")
            else:
                print(f"     ➡️  NEUTRAL: No clear relationship")
            
            print(f"   Cars Passed ↔ Queue Length: {corr_throughput_queue:+.3f}")
            if corr_throughput_queue < -0.3:
                print(f"     ✅ GOOD: More cars passed = shorter queues")
            elif corr_throughput_queue > 0.3:
                print(f"     ⚠️  CONCERN: More cars passed = longer queues")
            else:
                print(f"     ➡️  NEUTRAL: No clear relationship")
            
            print(f"   Speed ↔ Waiting Time: {corr_speed_waiting:+.3f}")
            if corr_speed_waiting < -0.3:
                print(f"     ✅ EXCELLENT: Higher speed = less waiting")
            elif corr_speed_waiting > 0.3:
                print(f"     ⚠️  PROBLEM: Higher speed = more waiting (unusual)")
            else:
                print(f"     ➡️  NEUTRAL: No clear relationship")
            
            print(f"   Waiting Time ↔ Queue Length: {corr_waiting_queue:+.3f}")
            if corr_waiting_queue > 0.7:
                print(f"     ✅ EXPECTED: Longer waits = longer queues (normal)")
            else:
                print(f"     ⚠️  UNUSUAL: Waiting and queues don't match expectations")
        
        # Best vs Worst Analysis
        if top_5 and bottom_5:
            print(f"\n🏆 BEST PERFORMING JUNCTIONS:")
            for i, (name, throughput, waiting, score) in enumerate(top_5, 1):
                short_name = name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:15]
                print(f"   {i}. {short_name}: {throughput} cars, {waiting:.1f}s waiting")
            
            print(f"\n🚨 WORST PERFORMING JUNCTIONS:")
            for i, (name, throughput, waiting, score) in enumerate(bottom_5, 1):
                short_name = name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:15]
                print(f"   {i}. {short_name}: {throughput} cars, {waiting:.1f}s waiting")
            
            # Key differences
            top_avg_throughput = np.mean([x[1] for x in top_5])
            bottom_avg_throughput = np.mean([x[1] for x in bottom_5])
            top_avg_waiting = np.mean([x[2] for x in top_5])
            bottom_avg_waiting = np.mean([x[2] for x in bottom_5])
            
            print(f"\n📈 PERFORMANCE GAP:")
            throughput_diff = ((top_avg_throughput - bottom_avg_throughput) / bottom_avg_throughput) * 100
            waiting_diff = ((bottom_avg_waiting - top_avg_waiting) / bottom_avg_waiting) * 100
            
            print(f"   Best junctions pass {throughput_diff:+.1f}% more cars")
            print(f"   Best junctions have {waiting_diff:+.1f}% less waiting time")
        
        print(f"\n💡 SIMPLE RECOMMENDATIONS:")
        
        # Generate simple recommendations
        if len(cars_passed) > 1:
            high_waiting_junctions = sum(1 for w in avg_waiting_times if w > np.mean(avg_waiting_times) * 1.5)
            low_throughput_junctions = sum(1 for c in cars_passed if c < np.mean(cars_passed) * 0.7)
            
            if high_waiting_junctions > 0:
                print(f"   🎯 Focus on {high_waiting_junctions} junctions with high waiting times")
            
            if low_throughput_junctions > 0:
                print(f"   🎯 Improve {low_throughput_junctions} junctions with low throughput")
            
            if corr_throughput_waiting > 0.3:
                print(f"   ⚠️  System shows signs of congestion - consider capacity improvements")
            
            if corr_speed_waiting < -0.5:
                print(f"   ✅ Good speed-waiting relationship - system is functioning well")
        
        print(f"{'='*80}")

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

def compare_comprehensive_results(baseline_metrics, dcrnn_metrics, baseline_runtime=None, dcrnn_runtime=None):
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

def corrected_evaluate_with_junction_analysis(agent, env, num_episodes=10, deterministic=False):
    """Evaluate the trained models with junction analysis"""
    print(f"\n=== Starting DCRNN Inference with Junction Analysis for {num_episodes} episodes ===")
    print(f"Action selection: {'Deterministic (argmax)' if deterministic else 'Stochastic (sampling) - same as training'}")
    
    # Initialize junction analyzer
    dcrnn_analyzer = JunctionAnalyzer()
    dcrnn_analyzer.initialize_junction_mapping(env)
    
    # Initialize simple junction analyzer if enabled
    simple_dcrnn_analyzer = None
    if RUN_INDIVIDUAL_ANALYSIS:
        dcrnn_individual_dir = os.path.join(RESULTS_DIR, 'individual', 'dcrnn')
        simple_dcrnn_analyzer = SimpleJunctionAnalyzer(dcrnn_individual_dir)
        simple_dcrnn_analyzer.initialize_junction_mapping(env)
    
    total_rewards = {agent_name: [] for agent_name in agent.ts_indx.keys()}
    episode_lengths = []
    episode_total_rewards = []
    dcrnn_metrics_history = []
    
    # Set all models to evaluation mode
    for model in agent.models.values():
        model.eval()
    
    with torch.no_grad():
        for episode in range(num_episodes):
            print(f"DCRNN Episode {episode + 1}/{num_episodes}")
            
            obs, _ = env.reset(seed=RANDOM_SEED + episode)
            
            # Reset observation history
            agent.last_k_observations = {ts: [] for ts in agent.ts_indx.keys()}
            agent.update(obs)
            
            episode_rewards = {agent_name: 0.0 for agent_name in agent.ts_indx.keys()}
            episode_total_reward = 0.0
            sumo_env = env.aec_env.env.env.env
            sumo_env.fixed_ts = True  # Start with warmup phase
            max_lanes = max(len(ts.lanes) for ts in sumo_env.traffic_signals.values())
            episode_metrics = []
            
            done = False
            it = 0
            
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
                    if agent_name in agent.ts_indx:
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
                        
                        if deterministic:
                            action = torch.argmax(logits).item()
                        else:
                            dist = torch.distributions.Categorical(logits=logits)
                            action = dist.sample().item()
                        
                        actions[agent_name] = action
                    else:
                        actions[agent_name] = 0
                
                # Step environment
                observations, rewards, terminations, truncations, infos = env.step(actions)
                agent.update(observations)
                
                # Collect junction metrics
                dcrnn_analyzer.collect_junction_metrics(env, it)
                
                # Collect simple junction metrics if enabled
                if simple_dcrnn_analyzer:
                    simple_dcrnn_analyzer.collect_junction_metrics(env, it)
                
                # Collect additional metrics for comprehensive analysis
                additional_metrics = collect_additional_metrics(env)
                episode_metrics.append(additional_metrics)
                
                # Accumulate rewards
                for agent_name in env.agents:
                    if agent_name in episode_rewards:
                        episode_rewards[agent_name] += float(rewards[agent_name])
                
                episode_total_reward += sum(rewards.values())
                
                done = all(terminations.values()) or all(truncations.values())
            
            # Store episode results
            episode_lengths.append(it)
            episode_total_rewards.append(episode_total_reward)
            dcrnn_metrics_history.append(episode_metrics)
            for agent_name in agent.ts_indx.keys():
                if agent_name in episode_rewards:
                    total_rewards[agent_name].append(episode_rewards[agent_name])
                else:
                    total_rewards[agent_name].append(0.0)
            
            print(f"DCRNN Episode {episode + 1} finished after {it} timesteps, Total reward: {episode_total_reward:.2f}")
    
    env.reset()
    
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
    
    print(f"Total system reward: {overall_reward:.2f}")
    print(f"Average total episode reward: {np.mean(episode_total_rewards):.2f} ± {np.std(episode_total_rewards):.2f}")
    
    csv_file = find_csv_file(OUTPUT_CSV)
    if csv_file:
        print(f"DCRNN results saved to: {csv_file}")
    
    # Create junction analysis visualizations and tables
    dcrnn_analyzer.create_visualizations("DCRNN")
    summary_df, summary_csv = dcrnn_analyzer.create_summary_table("DCRNN")
    
    # Save individual junction analysis if enabled
    if simple_dcrnn_analyzer:
        simple_dcrnn_analyzer.save_and_plot("DCRNN")
    
    return {
        'agent_rewards': total_rewards, 
        'episode_lengths': episode_lengths,
        'total_rewards': episode_total_rewards,
        'avg_reward': np.mean(episode_total_rewards),
        'avg_length': np.mean(episode_lengths),
        'csv_file': csv_file,
        'junction_analyzer': dcrnn_analyzer,
        'summary_df': summary_df,
        'summary_csv': summary_csv,
        'metrics_history': dcrnn_metrics_history
    }

def compare_junction_analysis(baseline_results, dcrnn_results):
    """Compare junction-level results between baseline and DCRNN"""
    print(f"\n{'='*100}")
    print(f"{'COMPREHENSIVE JUNCTION-LEVEL COMPARISON':^100}")
    print(f"{'='*100}")
    
    if not baseline_results or not dcrnn_results:
        print("Cannot compare - missing results")
        return
    
    baseline_analyzer = baseline_results['junction_analyzer']
    dcrnn_analyzer = dcrnn_results['junction_analyzer']
    
    # Compare network-wide metrics
    print(f"\n=== Network-Wide Comparison ===")
    
    baseline_max_cars = max(baseline_analyzer.network_metrics['total_cars']) if baseline_analyzer.network_metrics['total_cars'] else 0
    dcrnn_max_cars = max(dcrnn_analyzer.network_metrics['total_cars']) if dcrnn_analyzer.network_metrics['total_cars'] else 0
    
    baseline_avg_cars = np.mean(baseline_analyzer.network_metrics['total_cars']) if baseline_analyzer.network_metrics['total_cars'] else 0
    dcrnn_avg_cars = np.mean(dcrnn_analyzer.network_metrics['total_cars']) if dcrnn_analyzer.network_metrics['total_cars'] else 0
    
    baseline_avg_speed = np.mean(baseline_analyzer.network_metrics['average_speeds']) if baseline_analyzer.network_metrics['average_speeds'] else 0
    dcrnn_avg_speed = np.mean(dcrnn_analyzer.network_metrics['average_speeds']) if dcrnn_analyzer.network_metrics['average_speeds'] else 0
    
    baseline_total_waiting = sum(baseline_analyzer.network_metrics['total_waiting_time']) if baseline_analyzer.network_metrics['total_waiting_time'] else 0
    dcrnn_total_waiting = sum(dcrnn_analyzer.network_metrics['total_waiting_time']) if dcrnn_analyzer.network_metrics['total_waiting_time'] else 0
    
    print(f"Maximum cars in network - Baseline: {baseline_max_cars}, DCRNN: {dcrnn_max_cars}")
    print(f"Average cars in network - Baseline: {baseline_avg_cars:.1f}, DCRNN: {dcrnn_avg_cars:.1f}")
    print(f"Average network speed - Baseline: {baseline_avg_speed:.2f} m/s, DCRNN: {dcrnn_avg_speed:.2f} m/s")
    print(f"Total waiting time - Baseline: {baseline_total_waiting:.1f} s, DCRNN: {dcrnn_total_waiting:.1f} s")
    
    # Calculate improvements
    speed_improvement = ((dcrnn_avg_speed - baseline_avg_speed) / baseline_avg_speed * 100) if baseline_avg_speed > 0 else 0
    waiting_improvement = ((baseline_total_waiting - dcrnn_total_waiting) / baseline_total_waiting * 100) if baseline_total_waiting > 0 else 0
    
    print(f"Speed improvement: {speed_improvement:+.1f}%")
    print(f"Waiting time improvement: {waiting_improvement:+.1f}%")
    
    # Compare junction-level metrics
    print(f"\n=== Junction-Level Comparison ===")
    
    baseline_bottlenecks = baseline_analyzer.identify_bottlenecks()
    dcrnn_bottlenecks = dcrnn_analyzer.identify_bottlenecks()
    
    # Create comparison DataFrame
    comparison_data = []
    all_junctions = set(baseline_bottlenecks.keys()) | set(dcrnn_bottlenecks.keys())
    
    for junction_id in sorted(all_junctions):
        baseline_data = baseline_bottlenecks.get(junction_id, {})
        dcrnn_data = dcrnn_bottlenecks.get(junction_id, {})
        
        baseline_throughput = baseline_analyzer.junction_metrics[junction_id]['cars_passed'] if junction_id in baseline_analyzer.junction_metrics else 0
        dcrnn_throughput = dcrnn_analyzer.junction_metrics[junction_id]['cars_passed'] if junction_id in dcrnn_analyzer.junction_metrics else 0
        
        throughput_improvement = ((dcrnn_throughput - baseline_throughput) / baseline_throughput * 100) if baseline_throughput > 0 else 0
        
        baseline_waiting = baseline_data.get('avg_waiting_time', 0)
        dcrnn_waiting = dcrnn_data.get('avg_waiting_time', 0)
        waiting_improvement = ((baseline_waiting - dcrnn_waiting) / baseline_waiting * 100) if baseline_waiting > 0 else 0
        
        baseline_queue = baseline_data.get('avg_queue_length', 0)
        dcrnn_queue = dcrnn_data.get('avg_queue_length', 0)
        queue_improvement = ((baseline_queue - dcrnn_queue) / baseline_queue * 100) if baseline_queue > 0 else 0
        
        comparison_data.append({
            'Junction_ID': junction_id,
            'Baseline_Throughput': baseline_throughput,
            'DCRNN_Throughput': dcrnn_throughput,
            'Throughput_Improvement_%': throughput_improvement,
            'Baseline_Waiting': baseline_waiting,
            'DCRNN_Waiting': dcrnn_waiting,
            'Waiting_Improvement_%': waiting_improvement,
            'Baseline_Queue': baseline_queue,
            'DCRNN_Queue': dcrnn_queue,
            'Queue_Improvement_%': queue_improvement,
            'Baseline_Bottleneck_Score': baseline_data.get('score', 0),
            'DCRNN_Bottleneck_Score': dcrnn_data.get('score', 0)
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Sort by throughput improvement
    comparison_df = comparison_df.sort_values('Throughput_Improvement_%', ascending=False)
    
    # Save comparison table
    comparison_csv = os.path.join(RESULTS_DIR, 'junction_comparison.csv')
    comparison_df.to_csv(comparison_csv, index=False)
    print(f"Junction comparison saved to: {comparison_csv}")
    
    # Print summary
    print(f"\n=== Junction Comparison Summary ===")
    print(comparison_df.round(2).to_string(index=False))
    
    # Identify most improved junctions
    print(f"\n=== Top 5 Most Improved Junctions (by throughput) ===")
    top_improved = comparison_df.nlargest(5, 'Throughput_Improvement_%')
    for _, row in top_improved.iterrows():
        print(f"Junction {row['Junction_ID']}: {row['Throughput_Improvement_%']:+.1f}% throughput, {row['Waiting_Improvement_%']:+.1f}% waiting time")
    
    # Identify biggest bottlenecks
    print(f"\n=== Top 5 Biggest Bottlenecks (DCRNN) ===")
    biggest_bottlenecks = comparison_df.nlargest(5, 'DCRNN_Bottleneck_Score')
    for _, row in biggest_bottlenecks.iterrows():
        print(f"Junction {row['Junction_ID']}: Score {row['DCRNN_Bottleneck_Score']:.2f}, {row['DCRNN_Throughput']} cars passed")
    
    return comparison_df

# Create comparative visualization
def create_comparative_visualization(baseline_results, dcrnn_results):
    """Create side-by-side comparison visualization - optimized for many junctions"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    baseline_analyzer = baseline_results['junction_analyzer']
    dcrnn_analyzer = dcrnn_results['junction_analyzer']
    
    # Get common junctions
    baseline_junctions = list(baseline_analyzer.junction_metrics.keys())
    dcrnn_junctions = list(dcrnn_analyzer.junction_metrics.keys())
    common_junctions = sorted(set(baseline_junctions) & set(dcrnn_junctions))
    
    if not common_junctions:
        print("No common junctions found for comparison")
        return
    
    # 1. Network cars over time comparison
    axes[0, 0].plot(baseline_analyzer.network_metrics['timesteps'], 
                   baseline_analyzer.network_metrics['total_cars'], 
                   'b-', label='Baseline', linewidth=2, alpha=0.7)
    axes[0, 0].plot(dcrnn_analyzer.network_metrics['timesteps'], 
                   dcrnn_analyzer.network_metrics['total_cars'], 
                   'r-', label='DCRNN', linewidth=2, alpha=0.7)
    axes[0, 0].set_title('Total Cars in Network Over Time')
    axes[0, 0].set_xlabel('Timestep')
    axes[0, 0].set_ylabel('Number of Cars')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Top 20 junctions throughput comparison
    baseline_throughputs_all = [baseline_analyzer.junction_metrics[j]['cars_passed'] for j in common_junctions]
    dcrnn_throughputs_all = [dcrnn_analyzer.junction_metrics[j]['cars_passed'] for j in common_junctions]
    
    # Get top 20 junctions by combined throughput
    combined_throughputs = [(common_junctions[i], baseline_throughputs_all[i] + dcrnn_throughputs_all[i]) 
                           for i in range(len(common_junctions))]
    combined_throughputs.sort(key=lambda x: x[1], reverse=True)
    top_20_junctions = [x[0] for x in combined_throughputs[:20]]
    
    baseline_throughputs = [baseline_analyzer.junction_metrics[j]['cars_passed'] for j in top_20_junctions]
    dcrnn_throughputs = [dcrnn_analyzer.junction_metrics[j]['cars_passed'] for j in top_20_junctions]
    
    # Shorten junction names for display
    display_names = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:8] + '...' if len(name) > 8 else name 
                   for name in top_20_junctions]
    
    x = np.arange(len(top_20_junctions))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, baseline_throughputs, width, label='Baseline', alpha=0.7, color='skyblue')
    axes[0, 1].bar(x + width/2, dcrnn_throughputs, width, label='DCRNN', alpha=0.7, color='lightcoral')
    axes[0, 1].set_title('Top 20 Junctions: Cars Passed')
    axes[0, 1].set_xlabel('Junction ID')
    axes[0, 1].set_ylabel('Total Cars Passed')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(display_names, rotation=45, fontsize=8)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Performance improvement distribution
    all_improvements = [(dcrnn_throughputs_all[i] - baseline_throughputs_all[i]) / baseline_throughputs_all[i] * 100 
                       if baseline_throughputs_all[i] > 0 else 0 for i in range(len(common_junctions))]
    
    axes[0, 2].hist(all_improvements, bins=25, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
    axes[0, 2].axvline(0, color='black', linestyle='-', alpha=0.5)
    axes[0, 2].axvline(np.mean(all_improvements), color='red', linestyle='--', linewidth=2)
    axes[0, 2].set_title('Throughput Improvement Distribution')
    axes[0, 2].set_xlabel('Improvement (%)')
    axes[0, 2].set_ylabel('Number of Junctions')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Network speed comparison over time
    axes[1, 0].plot(baseline_analyzer.network_metrics['timesteps'], 
                   baseline_analyzer.network_metrics['average_speeds'], 
                   'b-', label='Baseline', linewidth=2, alpha=0.7)
    axes[1, 0].plot(dcrnn_analyzer.network_metrics['timesteps'], 
                   dcrnn_analyzer.network_metrics['average_speeds'], 
                   'r-', label='DCRNN', linewidth=2, alpha=0.7)
    axes[1, 0].set_title('Average Network Speed Over Time')
    axes[1, 0].set_xlabel('Timestep')
    axes[1, 0].set_ylabel('Speed (m/s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Most improved vs most degraded junctions
    junction_improvements = list(zip(common_junctions, all_improvements))
    junction_improvements.sort(key=lambda x: x[1])
    
    # Get 10 most degraded and 10 most improved
    most_degraded = junction_improvements[:10]
    most_improved = junction_improvements[-10:]
    
    degraded_names = [x[0] for x in most_degraded]
    degraded_values = [x[1] for x in most_degraded]
    improved_names = [x[0] for x in most_improved]
    improved_values = [x[1] for x in most_improved]
    
    # Create combined visualization
    all_names = degraded_names + improved_names
    all_values = degraded_values + improved_values
    colors = ['red' if val < 0 else 'green' for val in all_values]
    
    # Shorten names
    display_names_comp = [name.replace('cluster_', 'C_').replace('joinedS_', 'J_').replace('GS_', '')[:6] + '...' if len(name) > 6 else name 
                         for name in all_names]
    
    x_comp = np.arange(len(all_names))
    bars = axes[1, 1].bar(x_comp, all_values, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Most Degraded vs Most Improved Junctions')
    axes[1, 1].set_xlabel('Junction ID')
    axes[1, 1].set_ylabel('Throughput Change (%)')
    axes[1, 1].set_xticks(x_comp)
    axes[1, 1].set_xticklabels(display_names_comp, rotation=45, fontsize=7)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add separation line between degraded and improved
    axes[1, 1].axvline(x=9.5, color='black', linestyle=':', linewidth=2, alpha=0.7)
    axes[1, 1].text(4.5, max(all_values)*0.8, 'Most\nDegraded', ha='center', fontweight='bold', color='red')
    axes[1, 1].text(14.5, max(all_values)*0.8, 'Most\nImproved', ha='center', fontweight='bold', color='green')
    
    # 6. Performance summary comparison
    baseline_avg_throughput = np.mean(baseline_throughputs_all)
    dcrnn_avg_throughput = np.mean(dcrnn_throughputs_all)
    baseline_avg_speed = np.mean(baseline_analyzer.network_metrics['average_speeds']) if baseline_analyzer.network_metrics['average_speeds'] else 0
    dcrnn_avg_speed = np.mean(dcrnn_analyzer.network_metrics['average_speeds']) if dcrnn_analyzer.network_metrics['average_speeds'] else 0
    baseline_total_waiting = sum(baseline_analyzer.network_metrics['total_waiting_time']) if baseline_analyzer.network_metrics['total_waiting_time'] else 0
    dcrnn_total_waiting = sum(dcrnn_analyzer.network_metrics['total_waiting_time']) if dcrnn_analyzer.network_metrics['total_waiting_time'] else 0
    
    # Calculate percentage improvements
    throughput_improvement = ((dcrnn_avg_throughput - baseline_avg_throughput) / baseline_avg_throughput * 100) if baseline_avg_throughput > 0 else 0
    speed_improvement = ((dcrnn_avg_speed - baseline_avg_speed) / baseline_avg_speed * 100) if baseline_avg_speed > 0 else 0
    waiting_improvement = ((baseline_total_waiting - dcrnn_total_waiting) / baseline_total_waiting * 100) if baseline_total_waiting > 0 else 0
    
    metrics = ['Avg Throughput\nImprovement', 'Avg Speed\nImprovement', 'Total Waiting\nReduction']
    improvements = [throughput_improvement, speed_improvement, waiting_improvement]
    colors_summary = ['green' if imp > 0 else 'red' for imp in improvements]
    
    bars_summary = axes[1, 2].bar(metrics, improvements, color=colors_summary, alpha=0.7, edgecolor='black')
    axes[1, 2].set_title('Overall Performance Improvements')
    axes[1, 2].set_ylabel('Improvement (%)')
    axes[1, 2].axhline(0, color='black', linestyle='-', alpha=0.5)
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars_summary, improvements):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, 
                       bar.get_height() + (max(improvements) - min(improvements))*0.02 if value > 0 else bar.get_height() - (max(improvements) - min(improvements))*0.02,
                       f'{value:+.1f}%', ha='center', va='bottom' if value > 0 else 'top', 
                       fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the comparison visualization
    output_file = os.path.join(RESULTS_DIR, 'junction_comparison_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Comparison visualization saved to: {output_file}")
    
    # Create additional improvement summary
    _create_improvement_summary_chart(baseline_results, dcrnn_results, common_junctions)
    
    return output_file

def _create_improvement_summary_chart(baseline_results, dcrnn_results, common_junctions):
    """Create a detailed improvement summary chart"""
    
    baseline_analyzer = baseline_results['junction_analyzer']
    dcrnn_analyzer = dcrnn_results['junction_analyzer']
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Calculate all improvements
    throughput_improvements = []
    waiting_improvements = []
    queue_improvements = []
    speed_improvements = []
    
    for junction in common_junctions:
        # Throughput
        baseline_throughput = baseline_analyzer.junction_metrics[junction]['cars_passed']
        dcrnn_throughput = dcrnn_analyzer.junction_metrics[junction]['cars_passed']
        throughput_imp = ((dcrnn_throughput - baseline_throughput) / baseline_throughput * 100) if baseline_throughput > 0 else 0
        throughput_improvements.append(throughput_imp)
        
        # Waiting time
        baseline_waiting = np.mean(baseline_analyzer.junction_metrics[junction]['waiting_times']) if baseline_analyzer.junction_metrics[junction]['waiting_times'] else 0
        dcrnn_waiting = np.mean(dcrnn_analyzer.junction_metrics[junction]['waiting_times']) if dcrnn_analyzer.junction_metrics[junction]['waiting_times'] else 0
        waiting_imp = ((baseline_waiting - dcrnn_waiting) / baseline_waiting * 100) if baseline_waiting > 0 else 0
        waiting_improvements.append(waiting_imp)
        
        # Queue length
        baseline_queue = np.mean(baseline_analyzer.junction_metrics[junction]['queue_lengths']) if baseline_analyzer.junction_metrics[junction]['queue_lengths'] else 0
        dcrnn_queue = np.mean(dcrnn_analyzer.junction_metrics[junction]['queue_lengths']) if dcrnn_analyzer.junction_metrics[junction]['queue_lengths'] else 0
        queue_imp = ((baseline_queue - dcrnn_queue) / baseline_queue * 100) if baseline_queue > 0 else 0
        queue_improvements.append(queue_imp)
        
        # Speed
        baseline_speed = np.mean(baseline_analyzer.junction_metrics[junction]['speeds']) if baseline_analyzer.junction_metrics[junction]['speeds'] else 0
        dcrnn_speed = np.mean(dcrnn_analyzer.junction_metrics[junction]['speeds']) if dcrnn_analyzer.junction_metrics[junction]['speeds'] else 0
        speed_imp = ((dcrnn_speed - baseline_speed) / baseline_speed * 100) if baseline_speed > 0 else 0
        speed_improvements.append(speed_imp)
    
    # 1. Improvement distributions
    ax1.hist(throughput_improvements, bins=20, alpha=0.7, label=f'Throughput (μ={np.mean(throughput_improvements):.1f}%)', color='skyblue')
    ax1.axvline(0, color='black', linestyle='-', alpha=0.5)
    ax1.axvline(np.mean(throughput_improvements), color='red', linestyle='--', linewidth=2)
    ax1.set_title('Throughput Improvement Distribution')
    ax1.set_xlabel('Improvement (%)')
    ax1.set_ylabel('Number of Junctions')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(waiting_improvements, bins=20, alpha=0.7, label=f'Waiting Time Reduction (μ={np.mean(waiting_improvements):.1f}%)', color='lightgreen')
    ax2.axvline(0, color='black', linestyle='-', alpha=0.5)
    ax2.axvline(np.mean(waiting_improvements), color='red', linestyle='--', linewidth=2)
    ax2.set_title('Waiting Time Reduction Distribution')
    ax2.set_xlabel('Improvement (%)')
    ax2.set_ylabel('Number of Junctions')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 2. Correlation analysis
    ax3.scatter(throughput_improvements, waiting_improvements, alpha=0.6, s=50, edgecolors='black')
    ax3.set_xlabel('Throughput Improvement (%)')
    ax3.set_ylabel('Waiting Time Reduction (%)')
    ax3.set_title('Throughput vs Waiting Time Improvements\n(Each point = 1 junction)')
    ax3.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax3.axvline(0, color='black', linestyle='-', alpha=0.3)
    ax3.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    if len(throughput_improvements) > 1:
        correlation = np.corrcoef(throughput_improvements, waiting_improvements)[0, 1]
        ax3.text(0.05, 0.95, f'Correlation: {correlation:.3f}', transform=ax3.transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 3. Performance summary statistics
    metrics = ['Throughput', 'Waiting Time\nReduction', 'Queue Length\nReduction', 'Speed']
    mean_improvements = [np.mean(throughput_improvements), np.mean(waiting_improvements), 
                        np.mean(queue_improvements), np.mean(speed_improvements)]
    std_improvements = [np.std(throughput_improvements), np.std(waiting_improvements),
                       np.std(queue_improvements), np.std(speed_improvements)]
    
    colors = ['green' if imp > 0 else 'red' for imp in mean_improvements]
    bars = ax4.bar(metrics, mean_improvements, yerr=std_improvements, capsize=5, 
                  color=colors, alpha=0.7, edgecolor='black')
    ax4.set_title('Average Performance Improvements\n(with standard deviation)')
    ax4.set_ylabel('Average Improvement (%)')
    ax4.axhline(0, color='black', linestyle='-', alpha=0.5)
    ax4.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value, std in zip(bars, mean_improvements, std_improvements):
        ax4.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + std + max(mean_improvements)*0.02 if value > 0 else bar.get_height() - std - abs(min(mean_improvements))*0.02,
                f'{value:+.1f}%', ha='center', va='bottom' if value > 0 else 'top', 
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save improvement summary
    improvement_file = os.path.join(RESULTS_DIR, 'improvement_summary.png')
    plt.savefig(improvement_file, dpi=300, bbox_inches='tight')
    print(f"Improvement summary saved to: {improvement_file}")
    
    plt.close()

# === MAIN EXECUTION ===

if __name__ == "__main__":
    # Create output log file with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_log_file = os.path.join(RESULTS_DIR, f'comprehensive_analysis_log_{timestamp}.txt')
    
    # Setup output redirection to both console and file
    tee_output = None
    original_stdout = sys.stdout
    
    try:
        # Redirect stdout to both console and file
        tee_output = TeeOutput(output_log_file)
        sys.stdout = tee_output
        
        print(f"=== COMPREHENSIVE TRAFFIC ANALYSIS SESSION ===")
        print(f"Session started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output log file: {output_log_file}")
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Note: All terminal output is being saved to the log file above")
        print(f"="*80)
        
        print(f"Starting junction analysis with {NUM_INFERENCE_EPISODES} episodes...")
        
        # Run experiments
        baseline_results = None
        dcrnn_results = None
        inference_env = None
        
        # 1. Run baseline inference with junction analysis FIRST
        if RUN_BASELINE_COMPARISON:
            print(f"\n=== Step 1: Running Baseline Analysis ===")
            baseline_results = run_baseline_inference_with_junction_analysis(NUM_INFERENCE_EPISODES)
            print(f"✓ Baseline analysis completed successfully!")
        
        # 2. Setup DCRNN Environment and Models AFTER baseline
        print(f"\n=== Step 2: Setting up DCRNN Inference Environment ===")
        try:
            set_seeds(RANDOM_SEED)
            print("Creating SUMO environment...")
            inference_env = create_environment(OUTPUT_CSV, use_gui=USE_GUI, fixed_ts=True)
            print("✓ SUMO environment created successfully!")
            
            # Build graph representation from the environment
            print("Building graph representation...")
            traffic_signals = [ts for _, ts in inference_env.aec_env.env.env.env.traffic_signals.items()]
            max_lanes = max(len(ts.lanes) for ts in traffic_signals)
            max_green_phases = max(ts.num_green_phases for ts in traffic_signals)
            ts_phases = [ts.num_green_phases for ts in traffic_signals]
            feature_size = 2*max_lanes
            hid_dim = 128
            num_virtual_nodes = 2
            max_diffusion_step = 5
            num_rnn_layers = 1
            filter_type="dual_random_walk"
            print("✓ Graph parameters calculated!")
            
            print("Constructing graph representation...")
            ts_indx, num_nodes, lanes_index, adj_list, incoming_lane_ts, outgoing_lane_ts = construct_graph_representation(traffic_signals)
            action_mask = create_action_mask(num_nodes, max_green_phases, ts_phases)
            print(f"✓ Graph representation built with {num_nodes} nodes!")
            
            k = 5
            hops = 2
            
            # DCRNN model arguments
            model_args = {
                "ts_indx": ts_indx,
                "adj_list": adj_list,
                "num_nodes": num_nodes,
                "max_diffusion_step": max_diffusion_step,
                "max_green_phases": max_green_phases,
                "feat_dim": feature_size,
                "output_features": max_green_phases,
                "hid_dim": hid_dim,
                "mask": action_mask,
                "num_rnn_layers": num_rnn_layers,
                "filter_type": filter_type
            }
            print("✓ Model arguments prepared!")
            
            # Initialize PGMultiAgent
            print("Initializing DCRNN models...")
            PGMultiAgent_inference = PGMultiAgent(k, hops, model_args, DEVICE)
            print("✓ DCRNN models initialized!")
            
            # Validate trained models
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
                sys.exit(1)
            
            print(f"\n✓ All {len(ts_indx)} required models found!")
            
            # Load the trained models
            print("\n=== Loading Trained Models ===")
            PGMultiAgent_inference.load_model(MODEL_DIR)
            print(f"✓ DCRNN models loaded successfully!")
            
        except Exception as e:
            print(f"\nERROR during DCRNN setup: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # 3. Run DCRNN inference with junction analysis
        print(f"\n=== Step 3: Starting DCRNN Inference with Junction Analysis ===")
        try:
            if USE_GUI:
                print("SUMO GUI will open - you can watch the traffic simulation in real-time!")
            
            set_seeds(RANDOM_SEED)
            print("Starting DCRNN evaluation...")
            dcrnn_results = corrected_evaluate_with_junction_analysis(
                PGMultiAgent_inference, 
                inference_env, 
                num_episodes=NUM_INFERENCE_EPISODES,
                deterministic=USE_DETERMINISTIC_ACTIONS
            )
            print("✓ DCRNN evaluation completed!")
            
        except Exception as e:
            print(f"\nERROR during DCRNN inference: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        print("\n=== DCRNN Inference Completed Successfully ===")
        if inference_env:
            inference_env.close()
        
        # 3. Generate comprehensive comparison and analysis
        if RUN_BASELINE_COMPARISON and baseline_results is not None and dcrnn_results is not None:
            print(f"\n{'='*100}")
            print(f"{'GENERATING COMPREHENSIVE JUNCTION ANALYSIS':^100}")
            print(f"{'='*100}")
            
            # Compare results
            comparison_df = compare_junction_analysis(baseline_results, dcrnn_results)
            
            # Create comparative visualization
            comparison_viz = create_comparative_visualization(baseline_results, dcrnn_results)
            
            print(f"\n=== COMPREHENSIVE ANALYSIS ===")
            # Analyze CSV metrics
            baseline_csv_metrics = analyze_csv_metrics(baseline_results.get('csv_file'), "Baseline")
            dcrnn_csv_metrics = analyze_csv_metrics(dcrnn_results.get('csv_file'), "DCRNN")
            
            # Analyze runtime metrics
            baseline_runtime_metrics = analyze_runtime_metrics(baseline_results.get('metrics_history'), "Baseline")
            dcrnn_runtime_metrics = analyze_runtime_metrics(dcrnn_results.get('metrics_history'), "DCRNN")
            
            # Compare the comprehensive metrics
            improvements = compare_comprehensive_results(baseline_csv_metrics, dcrnn_csv_metrics, 
                                                       baseline_runtime_metrics, dcrnn_runtime_metrics)
            
            print(f"\n=== FINAL SUMMARY ===")
            print(f"Baseline (Static Control):")
            print(f"  Average Reward: {baseline_results['avg_reward']:.2f}")
            print(f"  Average Episode Length: {baseline_results['avg_length']:.2f}")
            
            print(f"\nDCRNN (Trained Models):")
            print(f"  Average Reward: {dcrnn_results['avg_reward']:.2f}")
            print(f"  Average Episode Length: {dcrnn_results['avg_length']:.2f}")
            
            reward_improvement = ((dcrnn_results['avg_reward'] - baseline_results['avg_reward']) / 
                                abs(baseline_results['avg_reward'])) * 100
            print(f"\nReward Improvement: {reward_improvement:+.1f}%")
            
        else:
            # Just show DCRNN results
            if dcrnn_results:
                print("\n=== DCRNN Performance Summary ===")
                print(f"Average Total System Reward: {dcrnn_results['avg_reward']:.2f}")
                print(f"Average Episode Length: {dcrnn_results['avg_length']:.1f} steps")
                
                # Analyze DCRNN metrics only
                print(f"\n=== DCRNN COMPREHENSIVE ANALYSIS ===")
                dcrnn_csv_metrics = analyze_csv_metrics(dcrnn_results.get('csv_file'), "DCRNN")
                dcrnn_runtime_metrics = analyze_runtime_metrics(dcrnn_results.get('metrics_history'), "DCRNN")
        
        # Print file locations
        print(f"\n{'='*100}")
        print(f"{'RESULTS FILES GENERATED':^100}")
        print(f"{'='*100}")
        print(f"Results directory: {RESULTS_DIR}")
        
        if baseline_results:
            print(f"Baseline visualization: junction_analysis_baseline.png")
            print(f"Baseline summary: junction_summary_baseline.csv")
            if RUN_INDIVIDUAL_ANALYSIS:
                print(f"Baseline individual analysis: individual/baseline/")
        
        if dcrnn_results:
            print(f"DCRNN visualization: junction_analysis_dcrnn.png")
            print(f"DCRNN summary: junction_summary_dcrnn.csv")
            if RUN_INDIVIDUAL_ANALYSIS:
                print(f"DCRNN individual analysis: individual/dcrnn/")
        
        if baseline_results and dcrnn_results:
            print(f"Comparison table: junction_comparison.csv")
            print(f"Comparison visualization: junction_comparison_visualization.png")
            print(f"Comprehensive performance comparison: displayed in console output")
        
        print(f"\nAll visualizations and data tables have been saved to: {RESULTS_DIR}")
        print(f"Comprehensive traffic metrics analysis: displayed in console output")
        print(f"Complete terminal output log: {os.path.basename(output_log_file)}")
        if RUN_INDIVIDUAL_ANALYSIS:
            print(f"Individual junction analysis (CSV + PNG per junction) saved to:")
            print(f"  - Baseline: {RESULTS_DIR}/individual/baseline/")
            print(f"  - DCRNN: {RESULTS_DIR}/individual/dcrnn/")
        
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
                
        print(f"\n{'='*100}")
        print(f"{'JUNCTION ANALYSIS SCRIPT COMPLETED':^100}")
        print(f"{'='*100}")
        print(f"Random seed used: {RANDOM_SEED}")
        
        if baseline_results:
            print("✓ Baseline analysis completed")
            print("✓ Baseline comprehensive metrics analysis completed")
        if dcrnn_results:
            print("✓ DCRNN analysis completed")
            print("✓ DCRNN comprehensive metrics analysis completed")
        if baseline_results and dcrnn_results:
            print("✓ Comprehensive performance comparison completed")
        
        print("✓ Terminal output export completed")
            
        print("Check the results directory for all generated files and visualizations.")
        print("Check the console output above for detailed traffic metrics analysis.")
        print("All terminal output has been saved to the log file for future reference.")
        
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