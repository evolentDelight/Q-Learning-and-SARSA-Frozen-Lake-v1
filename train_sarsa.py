from auxFunctions import save_obj
import gymnasium as gym
import random
import numpy as np

import time
import datetime

start_time = time.perf_counter()

env = gym.make("FrozenLake-v1", is_slippery=True)

# Provided discrete states
num_states = env.observation_space.n
num_actions = env.action_space.n
Q = np.zeros((num_states, num_actions))

# Hyperparameters 
alpha = 0.1 # Learning Rate
gamma = 0.99 # Discount Factor 
epsilon = 1 # e-Greedy 
epsilon_min = 0.01 # Minimum epsilon
epsilon_decay = 0.999 # Multiplicative Decay 
episodes = 50000 # number of episodes

score = 0
# Variable to keep track of the total score obtained at each episode
total_score = np.zeros(episodes)

for i in range(episodes):
    if i % 500 == 0:
        print(f'episode: {i}, score: {score}, epsilon: {epsilon:0.3f}')
    
    observation, info = env.reset()
    state = observation

    # e-Greedy strategy
    # Explore random action with probability epsilon
    if random.uniform(0, 1) < epsilon:
        action = env.action_space.sample()
    # Take best action with probability 1-epsilon
    else:
        action = np.argmax(Q[state])
    
    score = 0
    done = False
    while not done:
        # Take action and observe next state
        next_observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        next_state = next_observation
        
        # Get next action following e-Greedy policy, thus on-policy
        if random.uniform(0, 1) < epsilon:
            next_action = env.action_space.sample()
        else:
            next_action= np.argmax(Q[next_state])
        
        # Add reward to the score of the episode
        score += reward

        # Update Q value for state and action given the bellman equation
        Q[state, action] = Q[state, action] + alpha * (reward + gamma * Q[next_state, next_action] - Q[state, action]) 
        
        # Move to next state, and next action
        state, action = next_state, next_action

    total_score[i] = score
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# Save Q-table as .pkl file
#folder_name = '2. E Tweak'
#save_obj(Q, f'./results/{folder_name}/SARSA-trained')
#save_obj(total_score, f'./results/{folder_name}/SARSA-scores')

# Save Q-table for run
save_obj(Q, 'SARSA-trained-run')

end_time = time.perf_counter()
elapsed_seconds = end_time - start_time
time_elapsed = datetime.timedelta(seconds=elapsed_seconds)
print(f"Duration: {time_elapsed}")