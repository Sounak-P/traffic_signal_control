import os
import sys

# Get the project root directory (to match DCRNN approach)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

import gymnasium as gym
import numpy as np

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")
import numpy as np
import traci
from stable_baselines3.dqn.dqn import DQN

from sumo_rl import SumoEnvironment

# Use absolute paths (to match DCRNN approach)
NET_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'static_101-Barcelona.net.xml')
ROUTE_FILE = os.path.join(PROJECT_ROOT, 'sumo_rl', 'nets', 'Barcelona', 'a-101-Barcelona.rou.xml')
OUTPUT_CSV = os.path.join(PROJECT_ROOT, 'outputs', 'Barcelona', 'dqn')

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

# Updated environment parameters to match DCRNN
env = SumoEnvironment(
    net_file=NET_FILE,
    route_file=ROUTE_FILE,
    out_csv_name=OUTPUT_CSV,
    use_gui=False,
    num_seconds=2000,      # Changed from 5400 to match DCRNN
    begin_time=100,        # Added to match DCRNN
    fixed_ts=True,         # Added to match DCRNN
    reward_fn="weighted_wait_queue",  # Added to match DCRNN
    yellow_time=4,
    min_green=5,
    max_green=60,
)

# Wrap the environment for single-agent use
env = SingleAgentWrapper(env)

model = DQN(
    env=env,
    policy="MultiInputPolicy",
    learning_rate=1e-3,
    learning_starts=0,
    buffer_size=50000,
    train_freq=1,
    target_update_interval=500,
    exploration_fraction=0.05,
    exploration_final_eps=0.01,
    verbose=1,
)

# Updated total_timesteps to match simulation duration
model.learn(total_timesteps=10000)  # Changed from 5400 to match num_seconds

# Save the trained model
model.save("models/dqn_barcelona101")
