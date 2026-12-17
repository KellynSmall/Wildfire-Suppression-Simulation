"""
Author: Kellyn Small
Description: Initial exploration of the given observation state by the environment. This file is mostly for making sure
I set the environment up corretcly and can run scripts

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

# Make envronment
env = gym.make("firecastrl/Wildfire-env0")

# Reset
observations, info = env.reset(seed=42)

# Print observation space
print("Observation Keys:", observations.keys())

print("Initial Info:")
print(info)

for key, val in observations.items():
    print(key)
    print("Shape:", np.shape(val))
    print("Data Type:", np.asarray(val).dtype)

env.close()

#uv run python "personal_code\exploration.py"

"""
Observation Space:
Dict('cells': Box(0.0, 1e+06, (160, 240), float32), 'helicopter_coord': Box(0, [239 159], (2,), int32), 'quenched_cells': Box(0.0, 38400.0, (1,), float32))
Action Space:
Discrete(5)
Observation Keys:
dict_keys(['cells', 'helicopter_coord', 'quenched_cells'])
Initial Info:
{}
cells
Shape: (160, 240)
Data Type: float32
helicopter_coord
Shape: (2,)
Data Type: int32
quenched_cells
Shape: (1,)
Data Type: float32
"""