import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scipy

from mu_interference import modelInterference # Import class

if __name__ == "__main__":
    np.random.seed(123) # For reproducibility of results wherever randomness was applied
    # Declare all variable here
    simulation_time = 300000 # The higher the value, the more accurate the results
    M = 6 # Number of users
    P_user = 0.2 # The transmit power level of a user
    P_tx = np.array([P_user] * M) # Transmit power for all users on the channel
    channel_gain_mean = 1
    alpha = 4.0 # Path loss exponent for indoor scenario 
    distances = np.linspace(4, 10, M) # generate user distance from access point (AP)
    channel_gains_det = distances ** (-alpha) # Deterministic channel gain due to path loss
    # Create class instance
    interference_model = modelInterference(M, P_tx, alpha, distances, channel_gain_mean, simulation_time) 
    interference_model.run_simulation()