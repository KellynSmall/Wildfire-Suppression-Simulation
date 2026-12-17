""""
Author: Kellyn Small
Description: This file creates the SARSA agent. The steup of this file is much the same as the q-learning agent
primarily just with a different update rule

@software{firecastrl2025,
  title={Spatiotemporal Wildfire Prediction and Reinforcement Learning for Helitack Suppression},
  author={Shaurya Mathur, Shreyas Bellary Manjunath, Nitin Kulkarni, Alina Vereshchaka},
  year={2025},
  url={https://sites.google.com/view/firecastrl},
  doi={10.48550/arXiv.2601.14238}
"""

import random as rnd
from collections import defaultdict
import gymnasium as gym
import pandas as pd
from firecastrl_env.wrappers import CellObservationWrapper
import firecastrl_env
from evaluation import eval
from sarsa_train import train
from scenarios import scenarios
from qlearning_state import get_state


class SARSAAgent:

    def __init__(self, epsilon=0.2, alpha=0.1, discount=0.99, num_actions=5):
        """Initialize hyperparameters"""
        self.epsilon = epsilon
        self.alpha = alpha
        self.discount = discount
        self.num_actions = num_actions
        self.q_vals = defaultdict(float)

    def getActions(self, state):
        """Return the possible actions for the current state"""
        if state is None:
            return []
        return list(range(self.num_actions))

    def getQValues(self, state, action):
        """Return the q-value for a state action pair, returns 0 if pair has not yet been seen"""
        return self.q_vals.get((state, action), 0)

    def computeValueFromQValues(self, state):
        """Return the maximum q-value accross all actions for the given state"""
        actions = self.getActions(state)

        # Get q-value for each action adn return the highest value
        if actions:
            best = []
            for a in actions:
                best.append(self.getQValues(state, a))
            return max(best)
        else:
               return 0

    def computeActionFromQValues(self, state):
        """Return the best action", the one with the highest q-value"""
        actions = self.getActions(state)

        if actions:
            # get max qval from given state
            best = self.computeValueFromQValues(state)
            best_actions = []

            # get action(s) that has max qval
            for a in actions:
                if self.getQValues(state, a) == best:
                    best_actions.append(a)
            # if theres ties, randomly break them
            return rnd.choice(best_actions)
        else:
            return None

    def getAction(self, state):
        """Select an action using epsilon greedy policy"""
        legal_actions = self.getActions(state)

        if not legal_actions:
            return None

        #  exploration and exploitation
        if rnd.random() < self.epsilon:
            return rnd.choice(legal_actions)
        return self.computeActionFromQValues(state)

    def update(self, state, action, nextState, nextAction, reward):
        """Update the q-value for the state action pair using SARSA update rule"""
        # get the current value and the one for the chosen action
        old = self.getQValues(state, action)

        # get the estimated value of the chosen next action, if there is none, terminated
        if nextState is None or nextAction is None:
            nextq = 0
        # else get te q-value of the action selected
        else:
            nextq = self.getQValues(nextState, nextAction)

        # Apply the SARSA update rule and store the value
        new = old + self.alpha * (reward + self.discount * nextq - old)
        self.q_vals[(state, action)] = new

    def getPolicy(self, state):
        """Return the best learned action"""
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        """Return the maximum q-value of the given state"""
        return self.computeValueFromQValues(state)

def main():
    rnd.seed(42)

    # make the env and use the wrapper for more observations
    env = gym.make('firecastrl/Wildfire-env0', env_id=0)
    env = CellObservationWrapper(env, properties=['fire_state', 'ignition_time'],
                                 remove_basic_cells=True)

    # initialize the q-learning agent with the given hyperparemters
    agent = SARSAAgent(epsilon=0.2, alpha=0.1, discount=0.99, num_actions=5)
    results = []

    try:

        # select the scenarios on which to train the agent
        train_scenarios = [scenarios['default'], scenarios['different_helicopter'], scenarios['different_ignition']]
        # train the agent for 100 episodes
        train(env, agent, eps=100, options=train_scenarios)

        # get the policy to evaluate
        def sarsa_policy(obs):
            """Convert te observation into a discrete state representation"""
            state = get_state(obs)
            # Choose the best learned action
            return agent.getPolicy(state)

        # eval the results across the different scenarios
        for scenario, vars in scenarios.items():
            result = eval(env, sarsa_policy, seed=42, render=False, options=vars)

            result['scenario'] = scenario
            results.append(result)

            print('Scenario:', scenario)
            for metric, val in result.items():
                print(f'{metric}: {val}')
    finally:
        env.close()

    # get all the data
    df = pd.DataFrame(results)

    print(f'Mean: {df.mean(numeric_only=True)}')
    print(f'Standard deviation: {df.std(numeric_only=True)}')
    df.to_csv("sarsa_results.csv", index=False)

    print(df)

if __name__ == '__main__':
    main()