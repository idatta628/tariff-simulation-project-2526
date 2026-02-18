import mesa
# mariamthedev was here
# import numpy as np
import random
import pandas as pd
# from model import Model_v0.0
# check out optimization libraries PuLP, Pyomo, cvxpy

class Consumer_v0_0(mesa.Agent):
    """
    The most basic consumer agent we make for this project. Consumers
    earn exogenous income and then make a consumption choice each period
    given the firms' posted prices.
    """
    def __init__(self, model:mesa.Model, income_mean=100.0, income_std=10.0):
        super().__init__(model)
        # static parameters
        self.INCOME = max(random.gauss(mu=income_mean, sigma=income_std), 1)
        self.ALPHA = random.uniform(0, 1) # Cobb-Douglas preference structure
        # dynamic parameters
        self.utility = 0
        self.consume_queue = [] # list of dictionaries for indiv demand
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
    def get_demand(self):
        return self.consume_queue[0]
    def consume(self, prices, consumption):
        """Buy chosen amounts of consumption goods, gaining utility."""
        self.money -= consumption * prices
        self.utility += consumption**self.ALPHA
    def reset(self):
        """Resets the agent for the next time step."""    
        self.utility = 0
        self.money = 0

class Firm_v0_0(mesa.Agent):
    """
    The most basic firm agent we make for this project. Firms post prices,
    then produce as much as needed to match consumer demand. After this,
    firms update their prices for the next period.
    """
    def __init__(self, model:mesa.Model, 
                 init_price_mean=5.0, init_price_std=1.0,
                 fixed_cost_mean=20.0, fixed_cost_std=2.0):
        super().__init__(model)
        # static parameters
        self.CAPITAL = max(random.gauss(mu=10.0, sigma=1.0), 1)
        self.LABOR = max(random.gauss(mu=10.0, sigma=1.0), 1)
            # K, L will be more dynamic in future model iterations
        self.FIXED_COST = max(random.gauss
                              (mu=fixed_cost_mean, sigma=fixed_cost_std), 1)
        # dynamic parameters
        self.money = 0
        self.price = max(random.gauss
                         (mu=init_price_mean, sigma=init_price_std), 0.01) 
    def set_price(self):
        """Returns the firm's price so the model can store it."""
        return self.price
    def produce(self, demand):
        # locate their demand in the model's demand list
        self.firm_demand = 0 # placeholder term for now
        # produce as much, make revenue, then incur cost
        if self.firm_demand == 0:
            self.cost = 0
        else:
            self.cost = self.firm_demand**((self.LABOR*self.CAPITAL)
                                      /(self.LABOR + self.CAPITAL))
        self.money += self.price * self.firm_demand - self.cost
    def update_prices(self):
        self.price += 1 # placeholder for now
