# WombGuard: Reinforcement Learning Agent for Maternal Health intervention

WombGuard is a mission-based reinforcement learning environment designed to simulate the behavior of a Community Health Worker (CHW) in rural Rwanda. The goal is to train an RL agent that learns to navigate a 5×5 grid, collect medical kits, identify high-risk patients, and provide appropriate intervention.
It includes a custom Gym environment, Pygame visualization, and comparative training of four RL algorithms (DQN, PPO, A2C, and REINFORCE).

##  Project Structure

```

geofrey_tumwesigye_rl_summative/
├── environment/
│   ├── custom\_env.py          
│   ├── rendering.py         
├── training/
│   ├── dqn\_training.py         
│   ├── pg\_training.py       
│ 
├── models/
│   ├── dqn/                  
│   └── pg/                   
├── assets/                     
├── main.py                    
├── requirements.txt            
└── README.md                   

````

---

##  How to run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
````

### 2. Train Models

#### DQN

```bash
python training/dqn_training.py
```

#### PPO & A2C

```bash
python training/pg_training.py
```

#### REINFORCE

```bash
python training/reinforce_training.py
```

### 3. Evaluate & Visualize

#### Run Agent with Visual Feedback

```bash
python main.py --algo dqn --model_path models/dqn/wombguard_dqn_model.zip --episodes 3
```

Replace `--algo` with `ppo`, `a2c`, or `reinforce` as needed.

#### Record GIF (rgb\_array mode)

```bash
python main.py --mode record --algo dqn --model_path models/dqn/wombguard_dqn_model.zip --render rgb_array --save_gif
```

---

## 📊 Algorithms implemented

| Algorithm | Type            | Implementation    |
| --------- | --------------- | ----------------- |
| DQN       | Value-Based     | Stable-Baselines3 |
| PPO       | Policy Gradient | Stable-Baselines3 |
| A2C       | Actor-Critic    | Stable-Baselines3 |
| REINFORCE | Policy Gradient | Custom PyTorch    |

All models were evaluated on:

* **Average Reward**
* **Steps per Episode**
* **Convergence Time**
* **Success Rate**

---

## Environment Details

* Grid: 5×5
* Elements:

  * Agent (CHW)
  * Medical Kit (collectible)
  * Patient (high-risk)
  * Obstacle
* Action Space:

  * 0: Move Up
  * 1: Move Down
  * 2: Move Left
  * 3: Move Right
  * 4: Collect Kit 
  * 5: Trigger alert for high-risk patient

---

## Mission Objective

The agent must:

1. Collect a medical kit from the supply center.
2. Navigate to a high-risk patient.
3. Administer care if equipped & trigger alert accordingly.
4. Minimize steps and maximize efficiency.

---

## Visualization

The environment is visualized using **Pygame** with:


---

## 📈 Results Summary

* **Best Model**: DQN

---

## Author

**Geofrey Tumwesigye**


