"""
Author: Kellyn Small
Description: This file is the random agent for the environment, set up mostly using the provided example code as a
reference, with changes made to acomodate my evaluation.py function

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import gymnasium as gym
import firecastrl_env
import pandas as pd
from evaluation import eval
from scenarios import scenarios
from firecastrl_env.wrappers import CellObservationWrapper


def main():
    # E make environment
    env = gym.make('firecastrl/Wildfire-env0', env_id=0, render_mode='3d')
    # add wrapper to get additional metrics
    env = CellObservationWrapper(env, properties=["fire_state", "ignition_time"],
                                 remove_basic_cells=True)

    def random(observation):
        return env.action_space.sample()

    all_results = []

    try:
        # Run agent across 5 preset scenarios
        for scenario, vars in scenarios.items():
            results = eval(env, random, seed=42, render=False, options=vars)
            results['scenario'] = scenario
            all_results.append(results)

            print(f'Scenario: {scenario}')
            for metric, value in results.items():
                print(f'{metric}: {value}')
    finally:
        env.close()

    # Save all results to a dataframe
    df = pd.DataFrame(all_results)

    print(f"Mean: {df.mean(numeric_only=True)}")
    print(f'Standard Deviation: {df.std(numeric_only=True)}')
    df.to_csv("random_results.csv", index=False)

    print(df)


if __name__ == '__main__':
    main()

# uv run python personal_code/random_agent.py

"""
Scenario: default
seed: 42
total_reward: -1792.8299999999933
cells_burnt: 1664
peak_burning: 105
simulation_time: 10267.171199999939
steps: 858
total_drops: 161
total_quenched: 0.0
contained: True
truncated: False
runtime: 35.79591300000902
scenario: default
Scenario: different_helicopter
seed: 42
total_reward: -1790.8299999999936
cells_burnt: 1664
peak_burning: 105
simulation_time: 10267.171199999939
steps: 858
total_drops: 183
total_quenched: 0.0
contained: True
truncated: False
runtime: 51.5780866999994
scenario: different_helicopter
Scenario: different_ignition
seed: 42
total_reward: -2278.930000000003
cells_burnt: 2145
peak_burning: 126
simulation_time: 8735.472000000023
steps: 730
total_drops: 165
total_quenched: 15.0
contained: True
truncated: False
runtime: 53.385839299997315
scenario: different_ignition
Scenario: two_ignitions
seed: 42
total_reward: -1741.1399999999976
cells_burnt: 1600
peak_burning: 129
simulation_time: 6031.065600000008
steps: 504
total_drops: 111
total_quenched: 0.0
contained: True
truncated: False
runtime: 35.88875609997194
scenario: two_ignitions
Scenario: combined_helicopter_ignition
seed: 42
total_reward: -2444.64000000001
cells_burnt: 2200
peak_burning: 129
simulation_time: 9321.825599999991
steps: 779
total_drops: 152
total_quenched: 0.0
contained: True
truncated: False
runtime: 58.06568269996205
scenario: combined_helicopter_ignition
Mean: seed                 42.000000
total_reward      -2009.674000
cells_burnt        1854.600000
peak_burning        118.800000
simulation_time    8924.541120
steps               745.800000
total_drops         154.400000
total_quenched        3.000000
contained             1.000000
truncated             0.000000
runtime              46.942856
dtype: float64
Standard Deviation: seed                  0.000000
total_reward        327.383086
cells_burnt         292.023629
peak_burning         12.657014
simulation_time    1744.354733
steps               145.771053
total_drops          26.754439
total_quenched        6.708204
contained             0.000000
truncated             0.000000
runtime              10.406274
dtype: float64
   seed  total_reward  ...    runtime                      scenario
0    42      -1792.83  ...  35.795913                       default
1    42      -1790.83  ...  51.578087          different_helicopter
2    42      -2278.93  ...  53.385839            different_ignition
3    42      -1741.14  ...  35.888756                 two_ignitions
4    42      -2444.64  ...  58.065683  combined_helicopter_ignition

[5 rows x 12 columns]
"""