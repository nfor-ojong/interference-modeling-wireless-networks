import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scipy

class modelInterference():
    def __init__(self, M, transmit_powers, alpha, distances, channel_gain_mean, simulation_time):
        self.M = M # Number of users connected to the access point (AP)
        self.transmit_powers = transmit_powers # Stores deterministic transmit power level for each user
        self.alpha = alpha # Path loss exponent
        self.distances = distances # Stores each user's distance from the AP (deterministic)
        self.channel_gain_mean = channel_gain_mean
        self.simulation_time = simulation_time
    def compute_received_powers(self):
        det_channel_gain = self.distances**(-self.alpha) # Deterministic channel gain due to path loss
        random_channel_gain = np.random.exponential(scale=self.channel_gain_mean, size=self.M) # Generate channel gain for each user (fading component)
        total_channel_gain = det_channel_gain * random_channel_gain # product of deterministic and random components
        self.received_powers = self.transmit_powers * total_channel_gain # Compute received powers for all users
        return self.received_powers
    def run_monte_carlo(self):
        # Run Monte Carlo simulation for "simulation_time" iterations and collect many samples of total interference experienced by all users
        self.total_interferences = [] # list that will store total interference samples for a user
        for time in range(self.simulation_time):
            self.received_powers = self.compute_received_powers()
            self.interferences = self.received_powers.sum() - self.received_powers
            self.total_interferences.append(self.interferences) # Store interference values at each iteration
        self.total_interferences_per_user = np.array(self.total_interferences)[:, 0] # Take all samples of user 1's interference in all time steps
        return self.total_interferences_per_user
    def compute_shape_scale_params(self):
        # Here we compute the shape and scale parameter of the Gamma distribution using moment matching
        total_interference = self.run_monte_carlo()
        # Compute mean and variance of aggregate interference
        self.mean_interference = total_interference.mean()
        self.var_interference = total_interference.var()
        # Calculate shape and scale parameters of the Gamma distribution
        self.gamma_shape = (self.mean_interference)**2 / self.var_interference
        self.gamma_scale = self.var_interference / self.mean_interference 
        return self.gamma_shape, self.gamma_scale # Return tuple of shape and scale parameters
    def hypo_vs_gamma_pdf(self):
        # Here, we use seaborn to plot a histogram of the simuated Monte Carlo interference samples and
        # the moment matched Gamma PDF. We then observe and conclude
        # Generate interference samples from the moment matched Gamma distribution
        self.gamma_approx = np.random.gamma(shape=self.gamma_shape, scale=self.gamma_scale, size=self.simulation_time)
        # Plot histograms on the same axis to estimate the PDF of each random variable
        plt.figure(figsize=(6, 4))
        sns.histplot(self.total_interferences_per_user, stat="density", kde=True, color="blue", label="Real Interference Distribution") 
        sns.histplot(self.gamma_approx, stat="density", kde=True, color="red",label="Moment Matched Gamma Distribution")
        plt.xlabel("Interference Values")
        plt.ylabel("Probability Density")
        plt.legend(loc="upper right")
        plt.tight_layout() # To prevent jargon appearance 
        #plt.savefig(os.path.join(r"C:\Users\Ojong\Desktop\AIMS_PROJECTS\IM_SC_MU_Wireless_Network\plots", "gamma_vs_real.png"))
        plt.show()
    def kstest_result(self):
        # Here, we carry out the Kolmogorov-Smirnov (K-S) test to determine if the total interference experienced by a user on the channel
        # can be modeled using a Gamma distribution with the parameters we derived using moment matching
        gamma_params = (self.gamma_shape, 0, self.gamma_scale) # 0 is for the location parameter
        D, p = scipy.stats.kstest(self.total_interferences_per_user, "gamma", gamma_params)
        print("Test Statistic (D): ", np.round(D, 5)) # Very low D means that gamma distribution is a good approximate for user interference
        print("p-Value: ", p) # High p means that the original hypothesis (total interference modeled by gamma distribution) is true. False otherwise
    def hypo_vs_gamma_cdf(self):
        # Here, we plot the CDF of the moment matched Gamma distribution
        # We also estimate the CDF of the original hypoexponentially distributed user aggregate interference
        # We plot them on the same axis and do a visual comparison

        # To plot the CDF, we take x_values from 0 to the maximum interference since the CDF is P(I <= x_values)
        plt.figure(figsize=(6, 4))
        x_values = np.linspace(0, self.total_interferences_per_user.max() * 1.1, self.total_interferences_per_user.size)
        # Plot of the Moment matched Gamma distribution CDF
        theoritical_gamma_cdf = scipy.stats.gamma.cdf(x_values, a=self.gamma_shape, scale=self.gamma_scale)
        # Plot the emperical CDF (ECDF) of the original aggregate interference data
        y_samples = np.sort(self.total_interferences_per_user)
        emperical_cdf = np.arange(1, y_samples.size + 1) / len(y_samples)
        plt.plot(x_values, theoritical_gamma_cdf, color="red", label="Gamma CDF")
        plt.plot(y_samples, emperical_cdf, color="blue", label="Emperical CDF of User Interference")
        plt.legend(loc="lower right")
        plt.xlabel("Interference Values")
        plt.ylabel("Probabilities")
        plt.tight_layout()
        #plt.savefig(os.path.join(r"C:\Users\Ojong\Desktop\AIMS_PROJECTS\IM_SC_MU_Wireless_Network\plots", "ECDF_vs_gammaCDF"))
        plt.show()
    def run_simulation(self): # Call this method in "main" to run the entire simulation after creating a class instance
        self.compute_received_powers()
        self.run_monte_carlo()
        self.compute_shape_scale_params()
        self.hypo_vs_gamma_pdf()
        self.hypo_vs_gamma_cdf()
        self.kstest_result()