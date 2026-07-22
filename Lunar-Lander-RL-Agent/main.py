import warnings
warnings.filterwarnings('ignore')
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

# Setup logging directory
log_dir = "./rl_logs/"
os.makedirs(log_dir, exist_ok=True)

print("="*60)
print("LUNAR LANDER RL AGENT TRAINING (PPO ALGORITHM)")
print("="*60)

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================
print("\nInitializing LunarLander-v3 Environment...")
env = gym.make("LunarLander-v3")
env = Monitor(env, log_dir)

# ==========================================
# 2. MODEL BUILDING
# ==========================================
print("Building Proximal Policy Optimization (PPO) Agent...")
model = PPO("MlpPolicy", env, verbose=0)

# ==========================================
# 3. MODEL TRAINING
# ==========================================
print("Training Agent for 100,000 timesteps...")
print("(This may take 2 to 5 minutes depending on your CPU. Grab a coffee!)")
model.learn(total_timesteps=100000)

# ==========================================
# 4. MODEL SAVING
# ==========================================
model.save("ppo_lunar_lander")
print("[✔] Model saved successfully as 'ppo_lunar_lander.zip'")

# ==========================================
# 5. PERFORMANCE EVALUATION
# ==========================================
print("\nEvaluating trained policy (Testing on 10 landing attempts)...")
eval_env = Monitor(gym.make("LunarLander-v3"))
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
print(f"[✔] Evaluation Results: Mean Reward = {mean_reward:.2f} +/- {std_reward:.2f}")
print("(Note: A score of 200+ is considered a perfect landing. If the score is negative, the agent is still learning!)")

# ==========================================
# 6. PLOT TRAINING CURVE
# ==========================================
def plot_results(log_folder):
    try:
        with open(os.path.join(log_folder, "monitor.csv"), 'rt') as fh:
            firstline = fh.readline()
            assert firstline[0] == '#'
            df = pd.read_csv(fh, index_col=None)
        
        fig = plt.figure(figsize=(8, 5))
        plt.plot(df['r'].rolling(window=20).mean(), color='#DD8452', linewidth=2)
        plt.title('Lunar Lander Training - Rolling Average Reward (PPO)', fontsize=14, fontweight='bold')
        plt.xlabel('Episodes', fontsize=12)
        plt.ylabel('Reward', fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_curve.png', dpi=120)
        plt.close()
        print("[✔] Training curve saved as 'training_curve.png'.")
    except Exception as e:
        print(f"Could not generate plot: {e}")

plot_results(log_dir)

print("\n" + "="*60)
print("PROJECT EXECUTION COMPLETE")
print("="*60)