import numpy as np
import pandas as pd
import os

def generate_swarm_data(num_agents=100, num_steps=1000):
    """
    Generates synthetic swarm telemetry data based on the DRS mathematical model.
    """
    # Initial states
    vitality = np.random.uniform(0.5, 1.0, num_agents)
    quality = np.random.uniform(0.5, 1.0, num_agents)
    roles = np.random.choice([0, 1], size=num_agents)  # 0: Delegate, 1: Scout
    
    # Parameters from paper
    V_min = 0.3
    Q_min = 0.5
    
    data = []
    
    for t in range(num_steps):
        # Update states with some noise and trends
        # Scouts consume more energy, Delegates consume less but depend on connectivity
        v_decay = np.where(roles == 1, 0.002, 0.001) + np.random.normal(0, 0.0005, num_agents)
        q_fluctuation = np.random.normal(0, 0.02, num_agents)
        
        v_prev = vitality.copy()
        q_prev = quality.copy()
        
        vitality = np.clip(vitality - v_decay, 0, 1)
        quality = np.clip(quality + q_fluctuation, 0, 1)
        
        # Simulate neighborhood density (random for synthetic data)
        density = np.random.randint(1, 15, num_agents)
        
        # Calculate rates of change
        v_dot = vitality - v_prev
        q_dot = quality - q_prev
        
        for i in range(num_agents):
            # Label: 1 if thresholds are violated or predicted to be violated soon
            # This serves as the "optimal" decision the ML should learn
            should_switch = 1 if (vitality[i] < V_min or quality[i] < Q_min) else 0
            
            # Predictive element: if rate of decay is high
            if v_dot[i] < -0.005 or q_dot[i] < -0.05:
                should_switch = 1
                
            data.append({
                'vitality': vitality[i],
                'quality': quality[i],
                'density': density[i],
                'v_dot': v_dot[i],
                'q_dot': q_dot[i],
                'current_role': roles[i],
                'label': should_switch
            })
            
            # Apply switching for the next step in this simulation
            if should_switch:
                roles[i] = 1 - roles[i]
                # Recovery when switching (simulating role-based resource reallocation)
                if roles[i] == 0: # Switched to Delegate
                    quality[i] = min(1.0, quality[i] + 0.2)
                else: # Switched to Scout
                    vitality[i] = min(1.0, vitality[i] + 0.1)

    return pd.DataFrame(data)

if __name__ == "__main__":
    print("Generating synthetic swarm data...")
    df = generate_swarm_data()
    
    # Ensure directory exists
    os.makedirs("Datasets", exist_ok=True)
    
    output_path = "Datasets/swarm_telemetry.csv"
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    print(df.head())
    print("\nLabel distribution:")
    print(df['label'].value_counts(normalize=True))
