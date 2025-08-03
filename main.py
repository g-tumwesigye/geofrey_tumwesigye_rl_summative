#!/usr/bin/env python3
"""
WombGuard RL 
"""
import argparse
import torch
from pathlib import Path
from environment.custom_env import WombGuardEnv
from stable_baselines3 import DQN, PPO, A2C

MODEL_PATHS = {
    'dqn': 'models/dqn',
    'ppo': 'models/pg',
    'a2c': 'models/pg',
    'reinforce': 'models/pg'
}

class ReinforceAgent(torch.nn.Module):
    """PyTorch implementation of REINFORCE"""
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
            torch.nn.Softmax(dim=-1)
        )
    
    def forward(self, x):
        return self.net(x)

def test_environment(episodes: int = 3):
    """Test environment with random actions"""
    env = WombGuardEnv(render_mode='human')
    try:
        for episode in range(1, episodes + 1):
            obs, _ = env.reset()
            done = False
            while not done:
                action = env.action_space.sample()
                obs, _, done, _, _ = env.step(action)
                env.render()
    finally:
        env.close()

def evaluate_model(algo: str, model_name: str, episodes: int = 3):
    """Evaluate trained model"""
    model_path = Path(MODEL_PATHS[algo]) / model_name
    
    # Handle file extensions
    if algo == 'reinforce':
        model_path = model_path.with_suffix('.pt')
        if not model_path.exists():
            raise FileNotFoundError(f"REINFORCE model not found at {model_path}")
            
        agent = ReinforceAgent(4, 6)  # state_dim=4, action_dim=6
        agent.load_state_dict(torch.load(str(model_path)))
        agent.eval()
        
        env = WombGuardEnv(render_mode='human')
        try:
            for _ in range(episodes):
                obs, _ = env.reset()
                done = False
                while not done:
                    with torch.no_grad():
                        action_probs = agent(torch.FloatTensor(obs))
                        action = torch.multinomial(action_probs, 1).item()
                    obs, _, done, _, _ = env.step(action)
                    env.render()
        finally:
            env.close()
    else:
        # Handle SB3 models (PPO/A2C/DQN)
        model_path = model_path.with_suffix('.zip')
        if not model_path.exists():
            available = list(Path(MODEL_PATHS[algo]).glob('*.zip'))
            raise FileNotFoundError(f"Model not found. Available: {[f.name for f in available]}")

        model = (DQN if algo == 'dqn' else PPO if algo == 'ppo' else A2C).load(str(model_path.with_suffix('')))
        env = WombGuardEnv(render_mode='human')
        try:
            for _ in range(episodes):
                obs, _ = env.reset()
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, _, _ = env.step(action)
                    env.render()
        finally:
            env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WombGuard RL Controller")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # Test command
    test_parser = subparsers.add_parser('test', help="Test environment")
    test_parser.add_argument('--episodes', type=int, default=3)
    
    # Evaluate command
    eval_parser = subparsers.add_parser('eval', help="Evaluate model")
    eval_parser.add_argument('algo', choices=list(MODEL_PATHS.keys()))
    eval_parser.add_argument('model_name')
    eval_parser.add_argument('--episodes', type=int, default=3)
    
    args = parser.parse_args()
    
    try:
        if args.command == 'test':
            test_environment(args.episodes)
        elif args.command == 'eval':
            evaluate_model(args.algo, args.model_name, args.episodes)
    except Exception as e:
        print(f"Error: {str(e)}")

def test_environment(episodes: int = 3):
    """Test environment with proper event handling"""
    env = WombGuardEnv(render_mode='human')
    try:
        for episode in range(episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                action = env.action_space.sample()
                obs, _, done, _, _ = env.step(action)
                
                # Add small delay for smooth rendering
                pygame.time.delay(200)
                
                # Check if window was closed
                if env.render() is None:
                    return
    finally:
        env.close()
