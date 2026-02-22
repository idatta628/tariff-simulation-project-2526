import mesa
import numpy as np
import pandas as pd
import seaborn as sns
import random
from model_v0_0 import Model

random.seed(67)

# consumer income: max(random.gauss(mu=100.0, sigma=10.0), 1)
# consumer alpha: random.uniform(0, 1)