from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from environment.custom_env import WombGuardEnv
import os
from typing import Dict, Optional

# Default parameters
DEFAULT_PARAMS = {
    'learning_rate': 0.0003,
    'buffer_size': 10000,
    'learning_starts': 2000,
    'batch_size': 16,
    'gamma': 0.99,
    'tau': 0.005,
    'exploration_fraction': 0.3,
    'exploration_final_eps': 0.02,
    'target_update_interval': 1000,
    'train_freq': 8,
    'gradient_steps': 1,
    'policy_kwargs': {'net_arch': [256, 256]}
}

def train_dqn(
    params: Optional[Dict] = None,
    total_timesteps: int = 50000,
    reward_threshold: float = 15.0,
    log_dir: str = "../tensorboard_logs/dqn"
):
    """
    Training with custom  parameters
    
    Args:
        params: Dictionary of parameters to override defaults
        total_timesteps: Total training timesteps
        reward_threshold: Early stopping threshold
        log_dir: Path for TensorBoard logs
    """
    # Mering of the default and custom parameters
    training_params = {**DEFAULT_PARAMS, **(params or {})}
    
    env = WombGuardEnv(render_mode=None)
    
    model = DQN(
        "MlpPolicy",
        env,
        verbose=2,
        tensorboard_log=log_dir,
        **training_params
    )
    
    # Setup callbacks
    eval_env = WombGuardEnv(render_mode=None)
    stop_callback = StopTrainingOnRewardThreshold(
        reward_threshold=reward_threshold,
        verbose=1
    )
    
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=stop_callback,
        best_model_save_path="./models/dqn/best",
        log_path="./logs/dqn",
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    # Training
    print(f"Starting training with parameters:\n{training_params}")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=eval_callback,
            progress_bar=True,
            tb_log_name="dqn_tuning",
            reset_num_timesteps=False
        )
    except KeyboardInterrupt:
        print("Training interrupted by user")
    finally:
        os.makedirs("models/dqn", exist_ok=True)
        model.save("models/dqn/wombguard_dqn_final")
        model.save_replay_buffer("models/dqn/wombguard_replay_buffer")
        env.close()
        eval_env.close()
    
    print("Training complete!")
    print(f"Model saved to: models/dqn/wombguard_dqn_final")

if __name__ == "__main__":
    # Example manual tuning - override specific parameters
    custom_params = {
        'learning_rate': 0.0001,      
        'batch_size': 32,           
        'exploration_final_eps': 0.01
    }
    
    train_dqn(
        params=custom_params,
        total_timesteps=50000,  
        reward_threshold=18.0   
    )
