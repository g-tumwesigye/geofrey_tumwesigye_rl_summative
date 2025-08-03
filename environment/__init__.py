"""
WombGuard RL Environment Package

Official implementation of the maternal healthcare worker simulation environment.
"""

from .custom_env import WombGuardEnv

__version__ = "1.0.0"
__all__ = ['WombGuardEnv']

# Gymnasium Registration
from gymnasium.envs.registration import register

register(
    id="WombGuard-v0",
    entry_point="environment.custom_env:WombGuardEnv",
    max_episode_steps=200,
    reward_threshold=15.0,
    kwargs={
        'render_mode': None,
        'grid_size': 5
    },
    nondeterministic=False,
)
