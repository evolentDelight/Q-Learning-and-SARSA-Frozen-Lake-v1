import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True)
for i in range(10):
    observation = env.reset()
    for t in range(100):
        env.render()
        print(observation)
        action = env.action_space.sample()
        observation, reward, done, info = env.step(action)
        if done:
            break
env.close()