import mesa
import numpy as np




class Household(mesa.Agent):
    """
    The Consumer from previous models, renamed to reflect the agent's more
    dynamic role in the economy. Households still work, choose consumption, and
    consume, but they choose over more goods and participate in a labor
    market, supplying labor.

   Households choose domestic and import varieties of a target good and a
    composite good. For each good, Armington modelling is applied, and a new
    utility wrapper combines these into a cohesive utility function.
    """
    def __init__(self, model:mesa.Model):
        super().__init__(model)
        ## Armington parameters
        self.sigma = self.model.sigma() # elasticity of substitution
        self.theta = self.model.theta() # home preference weight
        ## market parameters
        self.labor = self.model.labor()
        self.capital = self.model.capital()
        self.money = 0.0
        ## consumption parameters
        self.utility = 0.0
        self.consume_queue = []
        self.last_cd = 0.0
        self.last_cm = 0.0
    
    def supply_factors(self):
        """Household suppliers labor and capital to the economy for firms."""
        # NOTE: Needs to be filled in
        return 67
    
    def earn(self):
        """Household earns income based on supplied factors."""
        # NOTE: Needs to be filled in
        return 67
    
    def choose_consumption(self):
        """Chooses where to get items between firms, balancing out optimal
        choices for each good."""
        # NOTE: Needs to be filled in
        return 67
    
    def choose_best_good(self):
        """Helpful function.For a particular good, choose which firm to buy 
        from given a list of options."""
        # NOTE: Needs to be filled in
        return 67
    
    def consume(self):
        """Take consumption choice and consume as much as possible, gaining
        utility."""
        # NOTE: Needs to be filled in
        return 67
    
    def reset(self):
        """Reset the agent parameters for the upcoming period."""
        # NOTE: Needs to be filled in
        return 67
    

class Firm(mesa.Agent):
    """
    Fill this in later. Firm is very similar to before but also actually
    gets L and K, giving it a more dynamic cost function.
    """
    def __init__(self, model:mesa.Model):
        super().__init__(model)
        ## production parameters
        self.labor = 0.0
        self.capital = 0.0
        self.fixed_cost = self.model.fixed_cost()
        self.alpha = self.model.alpha()
        self.tfp = self.model.tfp()
        ## money parameters
        self.money = 0.0
        self.profits = [] # defined lookback period of ???
        self.lose_streak = 0
        self.exit_threshold = self.model.exit_threshold()

    def buy_factors(self):
        """Observes factors in the factor market and chooses to buy them,
        incurring some costs."""
        # NOTE: Need to fill this in
            # might be similar to Household choose_consumption()
        return 67
    
    def produce(self):
        """Produces as much as possible, making revenue."""
        # NOTE: Need to fill this in
        return 67
    
    def update_prices(self):
        """Updates prices based on previous profit (and production?)."""
        # NOTE: Need to fill this in
        return 67
    
    def reset(self):
        """Resets all relevant parameters for the upcoming period."""
        # NOTE: Need to fill this in
        return 67