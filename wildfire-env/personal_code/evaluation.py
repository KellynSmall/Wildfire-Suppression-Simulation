"""
Author: Kellyn Small
Description: This function will be used to evaluate agents for each environment to ensure consistency for analysis. This
function is meant to be re-used for each agent

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import time
import numpy as np

# defining the function
def eval(env, agent, seed=42, render=False, options=None):
    """This function will return the evaluation metrics, given by the prewriten wrapper function,
    for a specific agent and seed combination"""

    # if seed is not specified, assume it is random
    observations, info = env.reset(seed=seed, options=options)

    if render:
        env.render()

    term = False
    trunc = False
    total_reward = 0
    total_drops = 0
    total_quenched = 0
    peak_burning = 0
    cells_burnt = 0
    steps = 0
    start_time = time.perf_counter()

    while not (term or trunc):
        action = agent(observations)

        observations, reward, term, trunc, info = env.step(action)

        total_reward += reward
        steps += 1

        if action == 4:
            total_drops += 1

        total_quenched += float(np.asarray(observations["quenched_cells"]).item())

        peak_burning = max(peak_burning, info['cells_burning'])

    return {
            "total_reward": total_reward,
            "cells_burnt": info['cells_burnt'],
            "peak_burning": peak_burning,
            "total_drops": total_drops,
            "total_quenched": total_quenched,
            "contained": term,
            "truncated": trunc,
            "simulation_time": info['simulation_time'],
            "steps": steps,
            "runtime": time.perf_counter() - start_time
        }