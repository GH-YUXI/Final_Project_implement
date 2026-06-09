import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

class DuelingQNetwork(nn.Module):
    """
    Dueling DQN 網路結構：將 Q 值拆分為 狀態價值 V(s) 與 動作優勢 A(s, a)
    """
    def __init__(self, state_dim, action_dim):
        super(DuelingQNetwork, self).__init__()
        
        # 共享特徵提取層
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # 狀態價值分支 V(s)
        self.value_layer = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 動作優勢分支 A(s, a)
        self.advantage_layer = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
    def forward(self, state):
        features = self.feature_layer(state)
        values = self.value_layer(features)
        advantages = self.advantage_layer(features)
        
        # 組合 V 與 A: Q(s, a) = V(s) + (A(s, a) - mean(A(s, a)))
        q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return q_values


class ReplayBuffer:
    """
    經驗回放緩衝區 (Experience Replay Buffer)
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (np.array(state, dtype=np.float32),
                np.array(action, dtype=np.int64),
                np.array(reward, dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array(done, dtype=np.float32))
                
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Double Dueling DQN 代理人
    """
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, 
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=5000,
                 buffer_size=50000, batch_size=128, target_update_freq=500,
                 double_dqn=True):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.double_dqn = double_dqn
        self.target_update_freq = target_update_freq
        
        # 探索參數
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        
        # 裝置選擇 (CPU/GPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化網路
        self.policy_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size)
        
    def select_action(self, state, evaluate=False):
        """
        使用 epsilon-greedy 策略選擇動作
        """
        # 衰減 epsilon
        if not evaluate:
            self.epsilon = self.epsilon_end + (1.0 - self.epsilon_end) * \
                           np.exp(-1. * self.steps_done / self.epsilon_decay)
            self.steps_done += 1
            
        if evaluate or random.random() > self.epsilon:
            # 選擇最優動作
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_t)
                return q_values.argmax(dim=-1).item()
        else:
            # 隨機探索
            return random.randint(0, self.action_dim - 1)
            
    def store_transition(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
        
    def update(self):
        """
        從 Replay Buffer 採樣並更新 Policy 網路 (Double DQN 學習公式)
        """
        if len(self.memory) < self.batch_size:
            return None
            
        # 1. 隨機採樣一小批經驗
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # 轉換為 PyTorch 張量
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # 2. 計算目前的 Q(s, a)
        curr_q = self.policy_net(states_t).gather(1, actions_t)
        
        # 3. 計算目標 Q 值 (可選用 Double DQN 或標準 DQN)
        with torch.no_grad():
            if self.double_dqn:
                # 使用 Policy 網路選擇 next_state 的最佳動作 (Double DQN)
                next_actions = self.policy_net(next_states_t).argmax(dim=-1, keepdim=True)
                # 使用 Target 網路估算該動作的 Q 值
                next_q = self.target_net(next_states_t).gather(1, next_actions)
            else:
                # 使用標準 DQN (Nature DQN): 直接取 Target 網路的最大 Q 值
                next_q = self.target_net(next_states_t).max(dim=-1, keepdim=True)[0]
            # Bellman 方程
            target_q = rewards_t + (1 - dones_t) * self.gamma * next_q
            
        # 4. 計算 MSE 損失並反向傳播
        loss = nn.MSELoss()(curr_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度剪裁，防止梯度爆炸
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # 5. 定期更新 Target 網路
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            
        return loss.item()
        
    def save(self, path):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done
        }, path)
        print(f"DQN 權重已儲存至: {path}")
        
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        print(f"DQN 權重已從 {path} 載入成功")
