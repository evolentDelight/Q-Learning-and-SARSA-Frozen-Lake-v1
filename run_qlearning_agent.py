import numpy as np
import gymnasium as gym
from auxFunctions import load_obj

IS_SLIPPERY = True
EVAL_EPISODES = 500
MAX_STEPS = 100  
RENDER = False   

env = gym.make("FrozenLake-v1", is_slippery=IS_SLIPPERY, render_mode="human" if RENDER else None)

# Load Q-table trained with Q-learning
Q = load_obj('Q-Learning-trained-run')

successes = 0
returns = []

for ep in range(EVAL_EPISODES):
    obs, info = env.reset()
    state = obs
    done = False
    total_reward = 0.0
    steps = 0

    while not done and steps < MAX_STEPS:
        action = int(np.argmax(Q[state]))  # greedy
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        state = obs
        total_reward += reward
        steps += 1

    returns.append(total_reward)
    if total_reward > 0:
        successes += 1

env.close()

print(f"Q-learning eval over {EVAL_EPISODES} episodes (slippery={IS_SLIPPERY}):")
print(f"  Success rate: {successes / EVAL_EPISODES:.3f}")
print(f"  Mean return:  {np.mean(returns):.3f}  (std {np.std(returns):.3f})")