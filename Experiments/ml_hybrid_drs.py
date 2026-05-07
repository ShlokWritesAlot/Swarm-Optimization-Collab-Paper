import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from Experiments.core_sim import SwarmSimulation
from Experiments.drs_logic import drs_logic
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

class MLHybridDRS:
    def __init__(self, model_path="Results/rf_model.joblib"):
        self.model_path = model_path
        self.model = None
        
    def train(self, data_path="Datasets/swarm_telemetry.csv"):
        print("Training Random Forest model...")
        df = pd.read_csv(data_path)
        X = df[['vitality', 'quality', 'density', 'v_dot', 'q_dot', 'current_role']]
        y = df['label']
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X, y)
        
        os.makedirs("Results", exist_ok=True)
        import joblib
        joblib.dump(self.model, self.model_path)
        print(f"Model saved to {self.model_path}")
        
    def load(self):
        import joblib
        self.model = joblib.load(self.model_path)

    def predict_switch(self, agent, neighbors):
        if self.model is None:
            self.load()
            
        # Feature engineering from current state
        # v_dot and q_dot need history
        if len(agent.history['vitality']) < 2:
            v_dot = 0
            q_dot = 0
        else:
            v_dot = agent.vitality - agent.history['vitality'][-2]
            q_dot = agent.quality - agent.history['quality'][-2]
            
        density = len(neighbors) # Simplified
        
        features = np.array([[
            agent.vitality,
            agent.quality,
            density,
            v_dot,
            q_dot,
            agent.role
        ]])
        
        # Random Forest prediction
        should_switch = self.model.predict(features)[0]
        
        if should_switch:
            agent.role = 1 - agent.role
            # Apply transition effects
            if agent.role == 0: agent.quality = min(1.0, agent.quality + 0.2)
            else: agent.vitality = min(1.0, agent.vitality + 0.1)

if __name__ == "__main__":
    hybrid = MLHybridDRS()
    hybrid.train()
    
    # Test in simulation
    sim = SwarmSimulation(num_agents=50)
    print("Running hybrid simulation...")
    results = sim.run(100, hybrid.predict_switch)
    print(f"Final connectivity (Hybrid): {results['connectivity'][-1]}")
