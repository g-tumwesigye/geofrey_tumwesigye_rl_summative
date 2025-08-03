import os
import torch
import optuna
from torch import nn
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.callbacks import CheckpointCallback
from environment.custom_env import WombGuardEnv

# Hyperparameter search spaces
TUNING_SPACES = {
    'ppo': {
        'learning_rate': (1e-5, 1e-3, 'log'),
        'n_steps': (64, 2048),
        'batch_size': (32, 256),
        'n_epochs': (3, 20),
        'gamma': (0.9, 0.9999),
        'gae_lambda': (0.8, 0.99),
        'ent_coef': (0.0, 0.1)
    },
    'a2c': {
        'learning_rate': (1e-5, 1e-3, 'log'),
        'n_steps': (5, 100),
        'gamma': (0.9, 0.9999),
        'ent_coef': (0.0, 0.1)
    },
    'reinforce': {
        'learning_rate': (1e-5, 1e-2, 'log'),
        'hidden_dim': (32, 256),
        'gamma': (0.9, 0.99)
    }
}

class ReinforceAgent(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Softmax(dim=-1))

    def forward(self, x):
        return self.policy(x)

def train_reinforce(env, trial=None, timesteps=50_000):
    """REINFORCE training with Optuna tuning"""
    params = {
        'lr': trial.suggest_float('learning_rate', *TUNING_SPACES['reinforce']['learning_rate']) if trial else 1e-3,
        'hidden_dim': trial.suggest_int('hidden_dim', *TUNING_SPACES['reinforce']['hidden_dim']) if trial else 64,
        'gamma': trial.suggest_float('gamma', *TUNING_SPACES['reinforce']['gamma']) if trial else 0.99
    }

    agent = ReinforceAgent(env.observation_space.shape[0], env.action_space.n, params['hidden_dim'])
    optimizer = torch.optim.Adam(agent.parameters(), lr=params['lr'])
    total_rewards = []

    for episode in range(timesteps // 1000):  # Assuming ~1000 steps/episode
        state = env.reset()[0]
        episode_data = {'states': [], 'actions': [], 'rewards': []}
        done = False

        # Collect trajectory
        while not done:
            probs = agent(torch.FloatTensor(state))
            action = torch.multinomial(probs, 1).item()
            next_state, reward, done, _, _ = env.step(action)
            
            episode_data['states'].append(state)
            episode_data['actions'].append(action)
            episode_data['rewards'].append(reward)
            state = next_state

        # Calculate returns and loss
        returns = []
        G = 0
        for r in reversed(episode_data['rewards']):
            G = r + params['gamma'] * G
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        loss = 0
        for s, a, G in zip(episode_data['states'], episode_data['actions'], returns):
            prob = agent(torch.FloatTensor(s))[a]
            loss += -torch.log(prob) * G
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_rewards.append(sum(episode_data['rewards']))
        if trial and episode % 5 == 0:
            trial.report(np.mean(total_rewards[-10:]), episode)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return np.mean(total_rewards[-10:])

def train_sb3(env, algo, trial=None, timesteps=100_000):
    """PPO/A2C training with Optuna tuning"""
    model_params = {
        'policy': 'MlpPolicy',
        'env': env,
        'verbose': 0,
        'tensorboard_log': f"logs/{algo}_tuning"
    }

    # Add tunable parameters
    if trial:
        for param, (low, high, *extra) in TUNING_SPACES[algo].items():
            if extra and extra[0] == 'log':
                model_params[param] = trial.suggest_float(param, low, high, log=True)
            elif isinstance(low, int):
                model_params[param] = trial.suggest_int(param, low, high)
            else:
                model_params[param] = trial.suggest_float(param, low, high)

    model = PPO(**model_params) if algo == 'ppo' else A2C(**model_params)
    
    # Training with pruning
    eval_callback = None  # Can add EvalCallback here
    model.learn(
        total_timesteps=timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    # Evaluate
    mean_reward = evaluate_sb3_model(model, env)
    if trial:
        trial.set_user_attr("model_path", f"models/pg/{algo}_tuned")
        model.save(f"models/pg/{algo}_tuned")
        return mean_reward

def evaluate_sb3_model(model, env, n_episodes=10):
    rewards = []
    for _ in range(n_episodes):
        obs = env.reset()[0]
        episode_reward = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(action)
            episode_reward += reward
        rewards.append(episode_reward)
    return np.mean(rewards)

def objective(trial, algo, timesteps):
    """Optuna objective function"""
    env = WombGuardEnv()
    try:
        if algo == 'reinforce':
            return train_reinforce(env, trial, timesteps)
        else:
            return train_sb3(env, algo, trial, timesteps)
    finally:
        env.close()

def tune_hyperparameters(algo, n_trials=50, timesteps=50_000):
    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5)
    )
    study.optimize(
        lambda trial: objective(trial, algo, timesteps),
        n_trials=n_trials,
        show_progress_bar=True
    )
    print(f"Best params for {algo}: {study.best_params}")
    return study.best_params

def train_pg(algo='ppo', timesteps=100_000, tune=False, n_trials=20):
    """Main training interface"""
    os.makedirs("models/pg", exist_ok=True)
    
    if tune:
        print(f"Tuning {algo.upper()} with {n_trials} trials...")
        best_params = tune_hyperparameters(algo, n_trials, timesteps)
        print(f"Training final model with best params: {best_params}")
        env = WombGuardEnv()
        if algo == 'reinforce':
            train_reinforce(env, None, timesteps)  # Train with best params
        else:
            model = (PPO if algo == 'ppo' else A2C)('MlpPolicy', env, **best_params)
            model.learn(timesteps)
            model.save(f"models/pg/wombguard_{algo}_tuned_final")
        env.close()
    else:
        # Normal training (no tuning)
        env = WombGuardEnv()
        try:
            if algo == 'reinforce':
                train_reinforce(env, None, timesteps)
            else:
                model = (PPO if algo == 'ppo' else A2C)('MlpPolicy', env, verbose=1)
                model.learn(timesteps)
                model.save(f"models/pg/wombguard_{algo}_final")
        finally:
            env.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', choices=['ppo', 'a2c', 'reinforce'], default='ppo')
    parser.add_argument('--timesteps', type=int, default=100_000)
    parser.add_argument('--tune', action='store_true', help="Enable hyperparameter tuning")
    parser.add_argument('--n_trials', type=int, default=20, help="Number of tuning trials")
    args = parser.parse_args()
    
    train_pg(
        algo=args.algo,
        timesteps=args.timesteps,
        tune=args.tune,
        n_trials=args.n_trials
    )
