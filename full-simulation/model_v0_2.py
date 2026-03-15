import mesa
import numpy as np
from agents_v0_2 import Household, Firm
from mesa.datacollection import DataCollector


class Model(mesa.Model):
    """Don't worry about this yet."""
    def __init__(
            self, seed=None,
            # household parameters
            # firm parameters
            fixed_cost = lambda: 3.0,
            alpha = lambda: 0.67,
            tfp = lambda: 4.0,
            exit_thres = lambda: 5,
            carry_wealth = False,
            carry_firm_cash = False
            ):
        super().__init__(seed=seed)