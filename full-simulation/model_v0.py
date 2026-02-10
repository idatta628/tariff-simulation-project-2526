import mesa
import numpy as np
import pandas as pd
# from agents import ConsumerV0.0, FirmV0.0

# class Model_v0.0(mesa.Model):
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