"""
Author: Kellyn Small
Description: This file creates the reinforcement learning representation of the fire state

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import numpy as np
from firecastrl_env import config

def get_state(obs):
    # Reusing code from the greedy agent
    # Get the observations
    fire_state = obs["detailed_cells"][0]
    ignition_time = obs["detailed_cells"][1]
    heli_x, heli_y = obs["helicopter_coord"]

    # Get which cell are actively burning (when fire state is 0.5)
    cells = np.argwhere(fire_state == 0.5)
    actively_burning_cells = len(cells) > 0

    # IF there is no active fire burning, find the closest ignition
    if not actively_burning_cells:
        cells = np.argwhere((ignition_time < 1) & (fire_state == 0))

        if len(cells) ==0:
            # cant literally return none because that will be seen as a terminal state
            return ('none')

        times = ignition_time[cells[:, 0], cells[:, 1]]
        cells = cells[times == np.min(times)]

    # Get the distance to the target cell using euclidean distance
    dists = np.sqrt(
        (cells[:, 1] - heli_x) ** 2 +
        (cells[:, 0] - heli_y) ** 2)

    # Get the nearest target
    closest = np.argmin(dists)
    target_y, target_x = cells[closest]

    # get the distance between the helicopter and the cell
    left_right = int(np.sign(target_x - heli_x))
    up_down = int(np.sign(target_y - heli_y))

    dist = float(dists[closest])

    # calculating suppression radius like in example code
    suppression_radius = (
            config.helitackDropRadius / config.cellSize
    )

    # putting the distances into 3 bins, otherwise its too many different samples and the learning deosnt work
    if dist == 0:
        dist_bin = 0
    elif dist <= suppression_radius:
        dist_bin = 1
    elif dist < 2*suppression_radius:
        dist_bin = 2
    else:
        dist_bin = 3

    # complete representation of the fire that I will use for the RL agents
    return (left_right, up_down, dist_bin, int(actively_burning_cells))