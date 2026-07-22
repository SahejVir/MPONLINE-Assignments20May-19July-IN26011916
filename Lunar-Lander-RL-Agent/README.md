# 🚀 Lunar Lander Reinforcement Learning Agent

## 📌 Project Overview
This project implements a Reinforcement Learning (RL) agent trained to solve the `LunarLander-v3` environment. Using the **Proximal Policy Optimization (PPO)** algorithm, the agent learns to safely navigate a spacecraft to a landing pad by firing its main, left, and right thrusters while accounting for gravity and momentum.

## 🚀 Features
* **Environment:** OpenAI's `Gymnasium` (`LunarLander-v3` with Box2D physics).
* **Algorithm:** Proximal Policy Optimization (PPO) via `stable-baselines3`.
* **Automated Evaluation:** Evaluates the deterministic policy over multiple episodes to test landing consistency.
* **Training Visualization:** Generates a rolling-average learning curve to visualize the agent's transition from crashing to successfully landing.

## 🛠️ Tech Stack
* **Language:** Python
* **RL Framework:** Stable-Baselines3
* **Environment:** Gymnasium, Box2D
* **Data & Visualization:** pandas, matplotlib

## 📂 Repository Structure
    Lunar-Lander-RL-Agent/
    ├── main.py                # Main script for training, evaluating, and plotting
    ├── requirements.txt       # Project dependencies (requires swig & box2d)
    ├── .gitignore             # Ignored files (logs, zip models)
    └── README.md              # Project documentation