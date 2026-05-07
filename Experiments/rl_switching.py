import numpy as np

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1):
        # State: quantized (vitality, quality)
        # Actions: 0 (Stay), 1 (Switch)
        self.q_table = {} 
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = [0, 1]

    def get_state(self, agent):
        # Discretize states into bins
        v_bin = int(agent.vitality * 10)
        q_bin = int(agent.quality * 10)
        return (v_bin, q_bin, agent.role)

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(len(self.actions))
            
        old_value = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        
        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        self.q_table[state][action] = new_value

# Global RL instance to be used in simulation
rl_model = QLearningAgent()

def rl_logic(agent, neighbors):
    state = rl_model.get_state(agent)
    action = rl_model.choose_action(state)
    
    # Calculate reward (simplified: +connectivity, -switching_cost)
    # This is a bit tricky to do inside the logic call without future state,
    # but we can use the current state's improvement as an approximation.
    
    prev_v = agent.history['vitality'][-1] if agent.history['vitality'] else agent.vitality
    
    if action == 1: # Switch
        agent.role = 1 - agent.role
        reward = -0.1 # Switching cost
    else:
        reward = 0.1 if agent.vitality > 0.5 else -0.1 # Reward staying alive
    
    next_state = rl_model.get_state(agent)
    rl_model.update(state, action, reward, next_state)
