"""
Author: Kellyn Small
Description: This file creates the Greedy wildfire agent. The greedy agent targets the nearest actively burning cell
and drops suppressant

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import gymnasium as gym
import firecastrl_env
import numpy as np
from firecastrl_env.wrappers import CellObservationWrapper
from evaluation import eval
import pandas as pd
from scenarios import scenarios
import random as rnd

# Implement global variables based on fire state
DOWN = 0
UP = 1
LEFT = 2
RIGHT = 3
HELITACK = 4

# Create greedy function
def greedy(obs):
    """This function gets the helicopter coords, and the coords of the actively burning cells.
    Then, locates the nearest burning cell and drops fire retardant. If there are no actively burning cells, the
    helicopter will go to the cell with the lowest ignition time"""

    # Get the observations need to do the distance calculations
    fire_state = obs["detailed_cells"][0]
    ignition_time = obs["detailed_cells"][1]
    heli_x, heli_y = obs["helicopter_coord"]

    # Get which cell are actively burning (when fire state is 0.5)
    cells = np.argwhere(fire_state == 0.5)
    actively_burning_cells = len(cells) > 0

    # if there are no actively burning cells, go to nearest cell that will start burning (low ignition time)
    if not actively_burning_cells:
        # get cells where the ignition time is soon, and somewhere that has not already been burned (fire_state==0)
        cells = np.argwhere((ignition_time < 1) & (fire_state ==0))

        # If there are no cells to be ignited, return a random action
        if len(cells) ==0:
            return rnd.choice([0, 1, 2, 3])

        # go first to the earliest scheduled ignition time
        times = ignition_time[cells[:, 0], cells[:, 1]]
        cells = cells[times == np.min(times)]

    # Get the manhattan distance to the target cell
    dists = (
        np.abs(cells[:, 1] - heli_x) +
        np.abs(cells[:, 0] - heli_y))

    # Get the nearest target
    closest = np.argmin(dists)
    target_y, target_x = cells[closest]

    # drop fire suppressant if teh helicopter is above the target, otherwise keep moving towards it
    if actively_burning_cells:
        if heli_x == target_x and heli_y == target_y:
            return HELITACK

    # if not within range, get the distance between the helicopter and the cell
    left_right = target_x - heli_x
    up_down = target_y - heli_y

    # go the way the has the greater distance
    if abs(left_right) >= abs(up_down):
        if left_right > 0:
            return RIGHT
        else:
            return LEFT
    elif up_down > 0:
        return DOWN
    else:
        return UP

def main():
    #make environment
    env = gym.make('firecastrl/Wildfire-env0', env_id=0, render_mode='3d')
    # add wrapper to get additional metrics
    # only need the two metrics for this agent
    env = CellObservationWrapper(env, properties = ["fire_state", "ignition_time"],
                                 remove_basic_cells=True)

    all_results = []

    try:
        # Run agent across 5 preset scenarios
        for scenario, vars in scenarios.items():
            results = eval(env, greedy, seed=42, render=True, options=vars)
            results['scenario'] = scenario
            all_results.append(results)

            # print out the evaluations for each metric and scenario combination
            print(f'Scenario: {scenario}')
            for metric, value in results.items():
                print(f'{metric}: {value}')
    finally:
        env.close()

    # Save all results to a dataframe
    df = pd.DataFrame(all_results)

    # Get mean and standard deviation of overall metrics acors all scenarios
    print(f"Mean: {df.mean(numeric_only=True)}")
    print(f'Standard Deviation: {df.std(numeric_only=True)}')
    df.to_csv("greedy_results.csv", index=False)

    print(df)

if __name__ == '__main__':
    main()


"""
Scenario: default
total_reward: 0.030000000000001137
cells_burnt: 0
peak_burning: 18
total_drops: 1
total_quenched: 18.0
contained: True
truncated: False
simulation_time: 394.89120000000014
steps: 33
runtime: 2.098612100002356
scenario: default
Scenario: different_helicopter
total_reward: -425.65000000000117
cells_burnt: 573
peak_burning: 92
total_drops: 20
total_quenched: 158.0
contained: True
truncated: False
simulation_time: 6162.696000000011
steps: 515
runtime: 36.63975069997832
scenario: different_helicopter
Scenario: different_ignition
total_reward: 8.129999999999999
cells_burnt: 2
peak_burning: 18
total_drops: 2
total_quenched: 20.0
contained: True
truncated: False
simulation_time: 406.85760000000016
steps: 34
runtime: 2.3612634000601247
scenario: different_ignition
Scenario: two_ignitions
total_reward: 6.100000000000002
cells_burnt: 3
peak_burning: 19
total_drops: 2
total_quenched: 20.0
contained: True
truncated: False
simulation_time: 502.58880000000033
steps: 42
runtime: 2.96004510007333
scenario: two_ignitions
Scenario: combined_helicopter_ignition
total_reward: -151.6300000000002
cells_burnt: 282
peak_burning: 57
total_drops: 18
total_quenched: 139.0
contained: True
truncated: False
simulation_time: 3589.9199999999764
steps: 300
runtime: 21.133520899922587
scenario: combined_helicopter_ignition
Mean: total_reward       -112.604000
cells_burnt         172.000000
peak_burning         40.800000
total_drops           8.600000
total_quenched       71.000000
contained             1.000000
truncated             0.000000
simulation_time    2211.390720
steps               184.800000
runtime              13.038638
dtype: float64
Standard Deviation: total_reward        187.666315
cells_burnt         254.924499
peak_burning         33.161725
total_drops           9.528903
total_quenched       71.070388
contained             0.000000
truncated             0.000000
simulation_time    2597.555133
steps               217.070726
runtime              15.474238
dtype: float64
   total_reward  cells_burnt  ...    runtime                      scenario
0          0.03            0  ...   2.098612                       default
1       -425.65          573  ...  36.639751          different_helicopter
2          8.13            2  ...   2.361263            different_ignition
3          6.10            3  ...   2.960045                 two_ignitions
4       -151.63          282  ...  21.133521  combined_helicopter_ignition

[5 rows x 11 columns]
"""