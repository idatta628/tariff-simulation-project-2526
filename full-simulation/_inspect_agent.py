class FakeModel:
    def __init__(self):
        self._agents_count = 0
    def register_agent(self, a):
        self._agents_count += 1
        a.unique_id = self._agents_count

from mesa.agent import Agent
m = FakeModel()
a = Agent(m)
print('has unique_id?', hasattr(a, 'unique_id'))
print('attrs:', a.__dict__)
print('model.register_agent called, agent.unique_id =', a.unique_id)
