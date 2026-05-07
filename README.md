# Swarm Optimization: Dual Role Switching (DRS) in Dual Swarms

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official implementation and experimental framework for the research paper **"Swarm Optimization: Dual Role Switching in Dual Swarms"**. The project explores a decentralized coordination framework where swarm agents dynamically adapt their roles between exploration (Scouts) and communication (Delegates) to maximize connectivity and energy efficiency.

## 📖 Abstract
Swarm intelligence systems are based on decentralized interactions between simple agents to accomplish complex collective behavior. However, most existing frameworks use fixed role assignments, limiting flexibility in dynamic environments. We propose a **Dual-Swarm system** utilizing a **Dual Role Switching (DRS)** framework. Agents dynamically switch between scout and delegate roles based on local vitality ($V$) and communication quality ($Q$). Our model integrates control-theoretic stability (Lyapunov analysis) with data-driven intelligence (Random Forest & Q-Learning) to achieve superior connectivity and fault tolerance.

## 🚀 Key Features
- **Decentralized DRS Algorithm**: Threshold-based role transitions for autonomous self-regulation.
- **ML-Augmented Decision Making**: Predictive switching using a Random Forest classifier trained on synthetic swarm telemetry.
- **Reinforcement Learning (Q-Learning)**: Individual agent adaptation for long-term optimization of mission rewards.
- **Genetic Algorithm (GA)**: Global parameter tuning for $\alpha$, $\beta$, and switching thresholds.
- **Comprehensive Visualization**: Automated plotting of connectivity ratios, energy decay, and role equilibrium.

## 📂 Project Structure
```text
├── Datasets/
│   ├── generate_synthetic_data.py  # Pipeline for swarm trajectory simulation
│   └── swarm_telemetry.csv         # Generated training data
├── Experiments/
│   ├── core_sim.py                 # Swarm simulation engine
│   ├── drs_logic.py                # Threshold-based switching logic
│   ├── ml_hybrid_drs.py            # Random Forest integration
│   ├── rl_switching.py             # Q-Learning implementation
│   ├── ga_optimizer.py             # Genetic Algorithm for parameter tuning
│   └── run_all.py                  # Orchestration script for experiments
├── Notebooks/
│   ├── 1_Data_Generation_and_ML.ipynb  # ML training walkthrough
│   └── 2_Performance_Analysis.ipynb    # Result visualization and analysis
├── Paper/
│   ├── Swarm_Optimization.pdf      # Research paper
│   └── main.tex                    # LaTeX source
├── Results/
│   ├── metrics_comparison.csv       # Comparative experimental results
│   └── connectivity_plot.png       # Connectivity retention graph
└── README.md                       # Project documentation
```

## 🛠️ Installation & Setup
1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-repo/swarm-drs.git
   cd swarm-drs
   ```

2. **Install Dependencies**:
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn joblib
   ```

## 🏃 Usage
### Running Experiments
To execute the full suite of experiments (Static vs. DRS vs. ML-Hybrid vs. RL):
```bash
python -m Experiments.run_all
```
This will generate the comparative metrics in `Results/metrics_comparison.csv` and visualizations in `Results/`.

### Training the ML Model
To regenerate the synthetic dataset and retrain the predictive model:
```bash
python Datasets/generate_synthetic_data.py
python -m Experiments.ml_hybrid_drs
```

### Parameter Optimization
To run the Genetic Algorithm for threshold optimization:
```bash
python -m Experiments.ga_optimizer
```

## 📊 Methodology
The system adopts a three-tier architecture:
1. **Agent Layer**: Manages local perception and role switching logic.
2. **Coordination Layer**: Facilitates local consensus and threshold monitoring.
3. **Inter-Swarm Layer**: Synchronizes collective intelligence vectors across swarms.

Stability is mathematically guaranteed through a **Lyapunov candidate function**:
$$L = \frac{1}{2}(\tilde{S}^2 + k_1\tilde{V}^2 + k_2\tilde{Q}^2)$$
Ensuring asymptotic stability at the equilibrium point $(S^*, V^*, Q^*)$.

## 👥 Authors
- **Sushant Singh** - Manipal University Jaipur ([sushantsingh1204@gmail.com](mailto:sushantsingh1204@gmail.com))
- **Shlok Pandey** - Manipal University Jaipur ([shlokpandey8219@gmail.com](mailto:shlokpandey8219@gmail.com))

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
