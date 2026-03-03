import numpy as np
import gymnasium as gym
import pickle

# Saves a variable as a file
def save_obj(obj, name ):
    with open(name + '.pkl', 'wb') as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)

# Load a variable from file
def load_obj(name ):
    with open(name + '.pkl', 'rb') as f:
        return pickle.load(f)