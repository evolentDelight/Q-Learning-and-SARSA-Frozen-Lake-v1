import numpy as np
import gymnasium as gym

IS_SLIPPERY = True
EVAL_EPISODES = 100
MAX_STEPS = 100
RENDER = True

env = gym.make("FrozenLake-v1", is_slippery=IS_SLIPPERY, render_mode="human" if RENDER else None)

successes = 0
returns = []

for ep in range(EVAL_EPISODES):
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    steps = 0

    while not done and steps < MAX_STEPS:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1

    returns.append(total_reward)
    if total_reward > 0:
        successes += 1

env.close()

print(f"Random agent eval over {EVAL_EPISODES} episodes (slippery={IS_SLIPPERY}):")
print(f"  Success rate: {successes / EVAL_EPISODES:.3f}")
print(f"  Mean return:  {np.mean(returns):.3f}  (std {np.std(returns):.3f})")