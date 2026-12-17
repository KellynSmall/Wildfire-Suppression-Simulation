"""
Author: Kellyn Small
Description: This file is for the training of the SARSA agent

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import pandas as pd
from qlearning_state import get_state

def train(env, agent, eps, options):
    """Train the q-learning agent using multiple wildfire scenarios. This will return a dataframe containing the
        performance metrics or each training episode"""
    # get metrics for each training episode
    results = []

    # for the number of episodes specified, run the agent through the given scenarios
    for e in range(eps):
        scenario = options[e % len(options)]
        # after each scenario, reset the environment
        obs, info = env.reset(seed=42, options=scenario)

        # convert observations into discrete state
        state = get_state(obs)
        action = agent.getAction(state)

        terminated = False
        truncated = False
        total_reward = 0
        steps = 0

        # continue training while the episode has not stopped
        while not (terminated or truncated):
            # execue the selected action and get the results
            next_obs, reward, terminated, truncated, info = env.step(action)

            # getting the next states and action
            if terminated:
                next_state = None
                next_action = None
            else:
                next_state = get_state(next_obs)
                next_action = agent.getAction(next_state)

            # updating the q val with the next state action pair
            agent.update(state, action, next_state, next_action, reward)

            state = next_state
            action = next_action

            # accumulate the reward
            total_reward += reward
            steps += 1

        # get all the results
        results.append({
            'episode': e + 1,
            'total_reward': total_reward,
            'steps': steps,
            'epsilon': agent.epsilon,
            'q_vals': len(agent.q_vals)
        })

    return pd.DataFrame(results)