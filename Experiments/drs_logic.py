import numpy as np

def drs_logic(agent, all_agents, v_min=0.3, q_min=0.5):
    """
    Implements the core Dual Role Switching logic as defined in the paper.
    If vitality or quality falls below thresholds, toggle role.
    """
    if agent.vitality < v_min or agent.quality < q_min:
        # Toggle role
        agent.role = 1 - agent.role
        
        # Recovery/Transition effects (as described in simulation details)
        if agent.role == 0: # Switched to Delegate
            agent.quality = min(1.0, agent.quality + 0.2)
        else: # Switched to Scout
            agent.vitality = min(1.0, agent.vitality + 0.1)

def random_switching_logic(agent, all_agents, p=0.01):
    """A baseline logic that switches roles randomly."""
    if np.random.rand() < p:
        agent.role = 1 - agent.role

def pso_logic(agent, all_agents):
    """
    Standard PSO-like movement (for later integration).
    Roles are static in standard PSO.
    """
    # Roles remain unchanged
    pass
