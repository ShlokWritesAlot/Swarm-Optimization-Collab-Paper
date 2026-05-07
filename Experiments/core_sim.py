import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

class Agent:
    def __init__(self, id, pos, role=1):
        self.id = id
        self.pos = np.array(pos, dtype=float)
        self.vel = np.random.uniform(-1, 1, 2)
        self.vitality = 1.0
        self.quality = 1.0
        self.role = role  # 0: Delegate, 1: Scout
        self.history = {'vitality': [], 'quality': [], 'role': [], 'pos': []}

    def update_state(self, v_decay, q_noise):
        self.vitality = max(0, self.vitality - v_decay)
        self.quality = np.clip(self.quality + q_noise, 0, 1)
        self.history['vitality'].append(self.vitality)
        self.history['quality'].append(self.quality)
        self.history['role'].append(self.role)
        self.history['pos'].append(self.pos.copy())

class SwarmSimulation:
    def __init__(self, num_agents=100, arena_size=1000, comm_range=25):
        self.num_agents = num_agents
        self.arena_size = arena_size
        self.comm_range = comm_range
        self.agents = [Agent(i, np.random.uniform(0, arena_size, 2)) for i in range(num_agents)]
        self.time = 0
        self.connectivity_history = []
        self.scout_fraction_history = []

    def get_connectivity(self):
        positions = np.array([a.pos for a in self.agents])
        dist_matrix = squareform(pdist(positions))
        adj_matrix = dist_matrix < self.comm_range
        
        # Simple BFS/DFS to find largest connected component
        visited = np.zeros(self.num_agents, dtype=bool)
        max_cc = 0
        for i in range(self.num_agents):
            if not visited[i]:
                component = []
                stack = [i]
                visited[i] = True
                while stack:
                    u = stack.pop()
                    component.append(u)
                    for v in np.where(adj_matrix[u])[0]:
                        if not visited[v]:
                            visited[v] = True
                            stack.append(v)
                max_cc = max(max_cc, len(component))
        
        return max_cc / self.num_agents

    def step(self, switching_logic_fn):
        self.time += 1
        
        # Role-based dynamics
        for agent in self.agents:
            # Physics (Simple random walk for now, can be PSO-based)
            agent.pos += agent.vel
            # Bounce off walls
            agent.pos = np.clip(agent.pos, 0, self.arena_size)
            if agent.pos[0] <= 0 or agent.pos[0] >= self.arena_size: agent.vel[0] *= -1
            if agent.pos[1] <= 0 or agent.pos[1] >= self.arena_size: agent.vel[1] *= -1
            
            # Decay and Noise
            v_decay = 0.002 if agent.role == 1 else 0.001
            q_noise = np.random.normal(0, 0.01)
            agent.update_state(v_decay, q_noise)
            
            # Apply switching logic
            switching_logic_fn(agent, self.agents)

        self.connectivity_history.append(self.get_connectivity())
        scouts = sum(1 for a in self.agents if a.role == 1)
        self.scout_fraction_history.append(scouts / self.num_agents)

    def run(self, steps, switching_logic_fn):
        for _ in range(steps):
            self.step(switching_logic_fn)
        return {
            'connectivity': self.connectivity_history,
            'scout_fraction': self.scout_fraction_history,
            'avg_vitality': np.mean([a.vitality for a in self.agents])
        }

if __name__ == "__main__":
    # Test run with static roles
    sim = SwarmSimulation(num_agents=50)
    def static_logic(agent, neighbors): pass
    results = sim.run(100, static_logic)
    print(f"Final connectivity (Static): {results['connectivity'][-1]}")
