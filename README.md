# 2D & 3D UAV Swarm Simulator

A multi-agent UAV swarm simulation environment featuring **Artificial Potential Field (APF)** collision avoidance, **Hungarian vs. Greedy** dynamic task allocation, and real-time **fault injection** (automatic task reallocation upon UAV failure).

## Features
- **2D Interactive Simulator (`swarm_sim.py`):** Real-time 60 FPS Pygame simulation with live target placement, dynamic obstacle spawning, and click-to-fail fault injection.
- **3D Airspace Simulator (`swarm_sim_3d.py`):** Full 3D kinematic simulation with altitude separation, spherical no-fly zones, ground/ceiling protection, and interactive 360° camera view.
- **Global Optimization:** Live comparison between **Hungarian Algorithm** (`scipy.optimize.linear_sum_assignment`) and **Greedy** distance-based allocation.
- **Safety Telemetry (HUD):** Real-time tracking of active UAVs, total mission cost, minimum inter-UAV separation, and collision count.

## Tech Stack
- Python 3
- NumPy, SciPy (Optimization & Kinematics)
- Pygame (2D Real-Time Engine), Matplotlib (3D Visualization)

## Setup & Usage
```bash
pip install -r requirements.txt

# Run 2D Simulator
python swarm_sim.py

# Run 3D Simulator
python swarm_sim_3d.py