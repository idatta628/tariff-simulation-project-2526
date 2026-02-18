import mesa
import numpy as np
import pandas as pd
from agents_v0 import ConsumerV0_0, FirmV0_0


class Model_v0_0(mesa.Model):
    def __init__(self, consumer_num = 100, firm_num = 1, seed=None):
        super.__init__(seed=seed)
        # create firm_num firm agents and consumer_num consumer agents
        for i in range(firm_num):
            # f = Firm_v0_0(self)
            print("hi")
        for i in range(consumer_num):
            # c = Consumer_v0_0(self)
            print("bye")
        self.prices = {} # add firms and their initial prices (None?)
            # later on will be renamed to "supply" to account for quantity
        self.demand = {} # add firms and make demand 0 for now
    def step(self):
        # all consumers work, doesn't affect firm production functions
        # firms set prices
        # store prices in prices dictionary
        # consumers make consumption choices
            # https://coin-or.github.io/pulp/main/the_optimisation_process.html
        # store demand in demand dictionary
        # transactions occur
        # self.datacollector.collect(self)
        return super().step()
		ishan is a good guy
    
# class DataCollector_v0_0(mesa.datacollection):
    # how do you initialize this?
    # https://mesa.readthedocs.io/stable/apis/datacollection.html#datacollection.DataCollector

# class Model_v0_0(mesa.Model):
# 	def __init__(self, consumer_num = 100, firm_num = 1):
# 		super.__init__()
# 		# attributes for per-period operations
# 		self.time = 0
# 		self.demand = {} # {firm agent id: firm level demand}
# 		self.consumers = []
# 		self.firms = []
# 		# attributes for per-period data collection
# 		self.gdp = 0
# 		self.prices = {} # {firm agent id: their prices}
# 		self.welfares = []

		
# 		initialize consumer_num agents and firm_num firms
# 		store them in the consumers and firms lists (and shuffle?)
# 			# later for location: add more sophisticated data structures
# 		return 0 # indicates successful initialization
# 	def step():
# 		firms post prices -> store them in a data structure 
# 		consumers make intertemporal choice (put in firms/prices list)
# 			# which firms to consume from, how much to consume this period
# 		combine consumer choices in demand dictionary
# 		firms produce to match aggregate demand
# 			# consumers spend money to consume and firms incur C(q) and make money
# 		firms then update prices
# 		data_collection()
# 		time += 1
# 		return 0 # indicates successful run
# 	def data_collection():	# may require a separate DataCollector idk
# 		...
# 		return 0 # indicates successful data collection
# 			# may return 1 later to indicate incomplete data collection
