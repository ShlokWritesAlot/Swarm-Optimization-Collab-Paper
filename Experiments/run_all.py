import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from Experiments.core_sim import SwarmSimulation
from Experiments.drs_logic import drs_logic
from Experiments.ml_hybrid_drs import MLHybridDRS
from Experiments.rl_switching import rl_logic

def run_experiments():
    print("Starting all experiments...")
    steps = 200
    num_agents = 100
    
    # 1. Static Roles (Baseline)
    print("Running Static Roles baseline...")
    sim_static = SwarmSimulation(num_agents=num_agents)
    res_static = sim_static.run(steps, lambda a, n: None)
    
    # 2. DRS (Paper Implementation)
    print("Running DRS implementation...")
    sim_drs = SwarmSimulation(num_agents=num_agents)
    res_drs = sim_drs.run(steps, drs_logic)
    
    # 3. Hybrid ML-DRS
    print("Running Hybrid ML-DRS...")
    hybrid = MLHybridDRS()
    if not os.path.exists("Results/rf_model.joblib"):
        hybrid.train()
    sim_ml = SwarmSimulation(num_agents=num_agents)
    res_ml = sim_ml.run(steps, hybrid.predict_switch)
    
    # 4. RL-based switching
    print("Running RL-based switching...")
    sim_rl = SwarmSimulation(num_agents=num_agents)
    res_rl = sim_rl.run(steps, rl_logic)
    
    # Compile results
    metrics = {
        'Metric': ['Connectivity', 'Final Vitality', 'Scout Fraction'],
        'Static': [np.mean(res_static['connectivity']), res_static['avg_vitality'], res_static['scout_fraction'][-1]],
        'DRS': [np.mean(res_drs['connectivity']), res_drs['avg_vitality'], res_drs['scout_fraction'][-1]],
        'ML-Hybrid': [np.mean(res_ml['connectivity']), res_ml['avg_vitality'], res_ml['scout_fraction'][-1]],
        'RL': [np.mean(res_rl['connectivity']), res_rl['avg_vitality'], res_rl['scout_fraction'][-1]]
    }
    
    df_results = pd.DataFrame(metrics)
    os.makedirs("Results", exist_ok=True)
    df_results.to_csv("Results/metrics_comparison.csv", index=False)
    print("\nFinal Metrics Comparison:")
    print(df_results)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(res_static['connectivity'], label='Static', linestyle='--')
    plt.plot(res_drs['connectivity'], label='DRS')
    plt.plot(res_ml['connectivity'], label='ML-Hybrid')
    plt.plot(res_rl['connectivity'], label='RL')
    plt.title("Connectivity Ratio over Time")
    plt.xlabel("Time Steps")
    plt.ylabel("Connectivity")
    plt.legend()
    plt.grid(True)
    plt.savefig("Results/connectivity_plot.png")
    print("Plot saved to Results/connectivity_plot.png")

if __name__ == "__main__":
    run_experiments()
