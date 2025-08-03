import os
import torch
import numpy as np
from torch import nn
from torch.optim import Adam
from environment.custom_env import WombGuardEnv
from collections import deque

class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.softmax(self.fc3(x), dim=-1)

def train_reinforce():
    env = WombGuardEnv(render_mode=None)
    policy = PolicyNetwork(env.observation_space.shape[0], env.action_space.n)
    optimizer = Adam(policy.parameters(), lr=1e-3)
    
    scores = []
    batch_size = 10
    gamma = 0.99
    
    for episode in range(500):
        state, _ = env.reset()
        states = []
        actions = []
        rewards = []
        
        terminated = False
        while not terminated:
            state_t = torch.FloatTensor(state)
            probs = policy(state_t)
            action = torch.multinomial(probs, 1).item()
            
            next_state, reward, terminated, _, _ = env.step(action)
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            
            state = next_state
        
        # Calculate discounted returns
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        
        # Normalize returns
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        
        # Update policy
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        
        log_probs = torch.log(policy(states).gather(1, actions.unsqueeze(1)))
        loss = -(log_probs.squeeze() * returns).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        scores.append(sum(rewards))
        if episode % 10 == 0:
            print(f"Episode {episode}, Score: {np.mean(scores[-10:])}")
    
    torch.save(policy.state_dict(), "models/reinforce.pth")

if __name__ == "__main__":
    train_reinforce()
