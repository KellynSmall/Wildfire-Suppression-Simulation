"""
Author: Kellyn Small
Description: This file explores the additional data available in the CellObservationWrapper given by the FireCastRl
environment. This investigation will be used to determine which metrics are elpful for building agents.

Additional metrics available:
ignition_time - Time when cell will ignite
spread_rate - Fire spread rate
burn_time - Total burn duration
fire_state - Current fire state (Unburnt/Burning/Burnt)
is_river - Non-burnable water cells
is_unburnt_island - Isolated unburnt regions
helitack_drops - Number of times helitack performed on cell
elevation - Terrain elevation
zone - Vegetation/landcover zone
vegetation - Vegetation type
drought - Drought index
position - Normalized X,Y coordinates

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
}
"""

import gymnasium as gym
import firecastrl_env
import numpy as np
from firecastrl_env.wrappers import CellObservationWrapper
import random as rnd

# Modeled after wrapper example from environment
env = gym.make("firecastrl/Wildfire-env0")

# Get list of available properties
properties = [
    "ignition_time",
    "spread_rate",
    "burn_time",
    "fire_state",
    "is_river",
    "is_unburnt_island",
    "helitack_drops",
    "elevation",
    "zone",
    "vegetation",
    "drought",
    "position",
]

# Create environment with wrapper that includes all properties
env = CellObservationWrapper(
    env,
    properties,
    remove_basic_cells=True)


try:
    # Reset the environment
    obs, info = env.reset(seed=42)
    # 6 channels: ignition_time, spread_rate, fire_state, is_river, helitack_drops, elevation
    channels = obs["detailed_cells"]

    # See what the observation sapce looks like before the simulation is run (can also be seen in git repo)
    print("Observation Space:", obs.keys())

    print("Heli Coords", obs["helicopter_coord"], obs["helicopter_coord"].shape)
    print("Quenched Cells", obs["quenched_cells"], obs["quenched_cells"].shape)
    print("Channels", obs["detailed_cells"].shape, "\n")


    # for each channel now in the observations, get the basic data
    for i, name in enumerate(properties):
        prop = channels[i]

        print(name)
        print("Shape:", prop.shape)
        print("Data Type:", prop.dtype)
        print("Min:", np.min(prop))
        print("Max:", np.max(prop), "\n")

    # initial fire location
    ignition_time = channels[0]
    print("Initial fire location:", np.argwhere(ignition_time == 0))


    # now I want to investigate how some of the metrics change over time
    print("Fire Progression:\n")
    for step in range(1, 51):
        # Move the helicopter without dropping suppressant
        actions = [0, 1, 2, 3]
        action = rnd.choice(actions)

        # As stated by environment, the info dictionary returns cells_burning, cells_burnt, and simulation_time
        obs, reward, term, trunc, info = env.step(action)

        if step in [1, 5, 10, 25, 50]:
            channels = obs["detailed_cells"]

            spread_rate = channels[1]
            burn_time = channels[2]

            print(f"Step {step}")
            print("Burning Cells:", info["cells_burning"])
            print("Burnt Cells:", info["cells_burnt"])
            print("Max Spread Rate:", np.max(spread_rate))
            print("Max Burn Time:", np.max(burn_time), "\n")

        if term or trunc:
            break

finally:
    env.close()

#uv run python personal_code\wrapper_observations.py

"""
Observation Space: dict_keys(['helicopter_coord', 'quenched_cells', 'detailed_cells'])
Heli Coords [70 30] (2,)
Quenched Cells [0.] (1,)
Cells (13, 160, 240)

ignition_time
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 1.0

spread_rate
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 0.0

burn_time
Shape: (160, 240)
Data Type: float32
Min: 0.05
Max: 0.05

fire_state
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 0.0

is_river
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 1.0

is_unburnt_island
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 0.0

helitack_drops
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 0.0

elevation
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 0.9987956

zone
Shape: (160, 240)
Data Type: float32
Min: 0.05882353
Max: 1.0

vegetation
Shape: (160, 240)
Data Type: float32
Min: 0.05882353
Max: 1.0

drought
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 1.0

position
Shape: (160, 240)
Data Type: float32
Min: 0.0
Max: 1.0

Initial fire location: [[ 79 119]]
Fire Progression:

Step 1
Burning Cells: 1
Burnt Cells: 0
Max Spread Rate: 0.005205617
Max Burn Time: 0.05

Step 5
Burning Cells: 1
Burnt Cells: 0
Max Spread Rate: 0.005205617
Max Burn Time: 0.05

Step 10
Burning Cells: 1
Burnt Cells: 0
Max Spread Rate: 0.005205617
Max Burn Time: 0.05

Step 25
Burning Cells: 10
Burnt Cells: 0
Max Spread Rate: 0.0072222697
Max Burn Time: 0.05

Step 50
Burning Cells: 23
Burnt Cells: 17
Max Spread Rate: 0.023343686
Max Burn Time: 0.05

"""
