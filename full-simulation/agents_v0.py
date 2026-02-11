import mesa
# mariamthedev was here
# import numpy as np
import random
import pandas as pd
# from model import Model_v0.0
# check out optimization libraries PuLP, Pyomo, cvxpy

# create a Consumer class -> Consumer_v0.0
    # features: utility, energy(?), information packets, money
    # has a function for maximizing utility
    # consume step function: make buying choice to maximize utility gain
    # work step function(?): make choice to supply work
class Consumer_v0_0(mesa.Agent):
    """
    The most basic consumer agent we make for this project. Consumers
    earn exogenous income and then make a consumption choice each period
    given the firms' posted prices.
    """
    def __init__(self, model:mesa.Model, income_mean=100.0, income_std=10.0):
        super.__init__(model)
        # static parameters
        self.INCOME = random.gauss(mu=income_mean, sigma=income_std)
        self.ALPHA = random.uniform(0, 1) # Cobb-Douglas preference structure
        # dynamic parameters
        self.utility = 0
        self.money = 0
    def work(self):
        """Earn exogenous income. (For more advanced agents later, this
        will be something more sophisticated.)"""
        self.money += self.INCOME
        return
    def choose_consumption(self, prices):
        """The consumer maximizes the utiility function u(c)=c^ALPHA subject
        to a standard budget constraint."""
        # maximize u(c) = c^ALPHA subject to p_c c <= self.money
        return 67 # dictionary of {firm_id: amount to consume}
    def consume(self, prices, consumption):
        """Buy chosen amounts of consumption goods, gaining utility."""
        self.money -= consumption * prices
        self.utility += consumption^self.ALPHA
    def reset(self):
        """Resets the agent for the next time step."""    
        self.utility = 0
        self.money = 0

    
# create a Firm class -> Firm_v0.0
    # features(?): labor, capital, money, inventory
    # produce step function: use labor and capital, produce inventory