import numpy as np
import pygame
from gymnasium import Env, spaces
from pathlib import Path
from typing import Optional, Tuple, Dict
from .rendering import WombGuardRenderer

class WombGuardEnv(Env):
    """Custom environment for maternal healthcare simulation"""
    metadata = {'render_modes': ['human', 'rgb_array', 'ansi'], 'render_fps': 4}

    def __init__(self, render_mode: Optional[str] = None, grid_size: int = 5):
        super().__init__()
        self.grid_size = grid_size
        self.render_mode = render_mode
        self.cell_size = 100
        self.window_size = (grid_size * self.cell_size + 250, grid_size * self.cell_size)
        
        # Gym spaces
        self.action_space = spaces.Discrete(6)  # [up, down, left, right, pickup, deliver]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0]),
            high=np.array([grid_size-1, grid_size-1, 1, 1]),
            dtype=np.int32
        )

        # Initialize renderer if needed
        if render_mode in ['human', 'rgb_array']:
            self.renderer = WombGuardRenderer(self)
        
        # Environment state
        self.reset()

    def _get_obs(self) -> np.ndarray:
        return np.array([
            self.agent_pos[0],  # Agent X
            self.agent_pos[1],  # Agent Y
            self.has_kit,       # Carrying kit?
            int(np.array_equal(self.agent_pos, self.patient_pos))  # At patient?
        ], dtype=np.int32)

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        positions = self.np_random.choice(
            self.grid_size*self.grid_size, 
            size=4,  # agent, kit, patient, walls
            replace=False
        )
        
        self.agent_pos = np.array(divmod(positions[0], self.grid_size))
        self.kit_pos = np.array(divmod(positions[1], self.grid_size))
        self.patient_pos = np.array(divmod(positions[2], self.grid_size))
        
        self.walls = []
        for i in range(3):
            wall = divmod(positions[3], self.grid_size)
            if not any(np.array_equal(wall, pos) for pos in [self.agent_pos, self.kit_pos, self.patient_pos]):
                self.walls.append(tuple(wall))
        
        self.has_kit = 0
        self.current_step = 0
        self.total_reward = 0
        self.successful_deliveries = 0
        
        if hasattr(self, 'renderer'):
            self.renderer.render()
            
        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        reward = -0.1
        terminated = False
        
        if action < 4:  # Movement
            direction = [np.array([0,-1]), np.array([0,1]), np.array([-1,0]), np.array([1,0])][action]
            new_pos = self.agent_pos + direction
            if (0 <= new_pos[0] < self.grid_size and 
                0 <= new_pos[1] < self.grid_size and 
                not any(np.array_equal(new_pos, wall) for wall in self.walls)):
                self.agent_pos = new_pos
            else:
                reward = -1.0
        elif action == 4:  # Pickup
            if np.array_equal(self.agent_pos, self.kit_pos) and not self.has_kit:
                self.has_kit = 1
                reward = 1.0
            else:
                reward = -0.5
        elif action == 5:  # Deliver
            if np.array_equal(self.agent_pos, self.patient_pos) and self.has_kit:
                reward = 10.0
                terminated = True
                self.successful_deliveries += 1
            else:
                reward = -2.0

        self.current_step += 1
        self.total_reward += reward
        
        if hasattr(self, 'renderer'):
            if self.renderer.render() is None:  # Window closed
                terminated = True
        
        return self._get_obs(), reward, terminated, False, {}

    def render(self):
        return self.renderer.render() if hasattr(self, 'renderer') else None

    def close(self):
        if hasattr(self, 'renderer'):
            self.renderer.close()
