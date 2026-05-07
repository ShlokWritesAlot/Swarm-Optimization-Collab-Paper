import numpy as np
from Experiments.core_sim import SwarmSimulation
from Experiments.drs_logic import drs_logic

def fitness_function(params):
    v_min, q_min = params
    sim = SwarmSimulation(num_agents=30)
    
    def current_logic(agent, neighbors):
        drs_logic(agent, neighbors, v_min=v_min, q_min=q_min)
        
    results = sim.run(50, current_logic)
    
    # Fitness: w1*Connectivity + w2*Energy
    avg_conn = np.mean(results['connectivity'])
    final_vitality = results['avg_vitality']
    
    return avg_conn + final_vitality

def run_ga(generations=5, pop_size=10):
    print("Running Genetic Algorithm optimization...")
    # Population: (v_min, q_min) pairs
    population = np.random.uniform(0.1, 0.7, (pop_size, 2))
    
    for g in range(generations):
        fitness = np.array([fitness_function(p) for p in population])
        # Selection
        idx = np.argsort(fitness)[-pop_size//2:]
        parents = population[idx]
        
        # Crossover & Mutation
        children = []
        for _ in range(pop_size - len(parents)):
            p1, p2 = parents[np.random.choice(len(parents), 2, replace=False)]
            child = (p1 + p2) / 2 + np.random.normal(0, 0.05, 2)
            children.append(np.clip(child, 0.1, 0.9))
            
        population = np.vstack([parents, children])
        print(f"Gen {g}: Best Fitness = {max(fitness):.4f}")
        
    best_params = population[np.argmax(fitness)]
    print(f"Optimized Parameters: V_min={best_params[0]:.2f}, Q_min={best_params[1]:.2f}")
    return best_params

if __name__ == "__main__":
    run_ga()
