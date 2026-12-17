import firecastrl_env
import gymnasium as gym

env = gym.make('firecastrl/Wildfire-env0', env_id=0, render_mode='3d')
import numpy as np

observation, info = env.reset(seed=42)

cells = observation["cells"]

values, counts = np.unique(
    cells,
    return_counts=True
)

print("Helicopter:", observation["helicopter_coord"])

print("Cell values and counts:")

for value, count in zip(values, counts):
    print(f"Value: {value}, Count: {count}")