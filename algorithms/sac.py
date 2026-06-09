import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import random
from collections import deque

class SquashedGaussianPolicy(nn.Module):
    """
    SAC 的 Actor 網路：輸出 Squashed Gaussian 分佈的均值與標準差。
    使用 Tanh 確保動作輸出在 [-1, 1] 區間，並利用重參數化技巧 (Reparameterization Trick) 採樣。
    """
    def __init__(self, state_dim, action_dim, log_std_min=-20, log_std_max=2):
        super(SquashedGaussianPolicy, self).__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        self.mean_linear = nn.Linear(128, action_dim)
        self.log_std_linear = nn.Linear(128, action_dim)
        
    def forward(self, state):
        features = self.net(state)
        mean = self.mean_linear(features)
        log_std = self.log_std_linear(features)
        log_std = torch.clamp(log_std, min=self.log_std_min, max=self.log_std_max)
        return mean, log_std
        
    def sample(self, state):
        """
        輸入狀態，輸出採樣動作與對應的對數機率 (log prob)
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        
        # 建立高斯分佈
        normal = Normal(mean, std)
        
        # 重參數化採樣: x = mean + std * epsilon
        x_t = normal.rsample()
        
        # 限制在 [-1, 1] 區間 (Squash)
        action = torch.tanh(x_t)
        
        # 計算糾正後的對數機率: log pi(a|s) = log N(x|s) - sum(log(1 - tanh(x)^2))
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action, log_prob


class TwinQNetwork(nn.Module):
    """
    SAC 的 Critic 網路：雙 Q 網路 (Double Q-learning 減少高估偏差)
    """
    def __init__(self, state_dim, action_dim):
        super(TwinQNetwork, self).__init__()
        
        # Q1 網路
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Q2 網路
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class SACAgent:
    """
    Soft Actor-Critic (SAC) 代理人 (連續動作空間)
    """
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, tau=0.005, 
                 alpha=0.2, auto_entropy_tuning=True, buffer_size=50000, batch_size=128):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.auto_entropy_tuning = auto_entropy_tuning
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. 策略網路 (Actor)
        self.policy = SquashedGaussianPolicy(state_dim, action_dim).to(self.device)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # 2. 雙估值網路 (Critic)
        self.critic = TwinQNetwork(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQNetwork(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval()
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # 3. 熵溫度係數 alpha 調諧
        if self.auto_entropy_tuning:
            # 目標熵: 一般設為動作空間維度的負值 -dim(A)
            self.target_entropy = -float(action_dim)
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha
            
        # 經驗回放
        self.memory = ReplayBuffer(buffer_size)
        
    def select_action(self, state, evaluate=False):
        """
        選擇動作：若為評估，則直接輸出 tanh(mean)，若為訓練，則從分佈中重參數化採樣。
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        if evaluate:
            with torch.no_grad():
                mean, _ = self.policy(state_t)
                action = torch.tanh(mean)
                return action.cpu().numpy()[0]
        else:
            with torch.no_grad():
                action, _ = self.policy.sample(state_t)
                return action.cpu().numpy()[0]
                
    def store_transition(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
        
    def update(self):
        """
        更新 Critic 網路、Actor 網路與溫度係數 Alpha
        """
        if len(self.memory) < self.batch_size:
            return None
            
        # 採樣
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.FloatTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # --- 1. 更新 Critic (Twin Q-Networks) ---
        with torch.no_grad():
            # 在 next_state 下根據目前 Policy 採樣下一動作與其對數機率
            next_actions, next_log_pi = self.policy.sample(next_states_t)
            # 目標 Critic 估計下一狀態之 Q 值
            target_q1_next, target_q2_next = self.critic_target(next_states_t, next_actions)
            # 取雙 Q 最小者，減少高估偏置，並加入 Entropy 項
            target_q_next = torch.min(target_q1_next, target_q2_next) - self.alpha * next_log_pi
            # 計算 TD 目標值
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * target_q_next
            
        # 計算目前狀態的雙 Q 估計
        curr_q1, curr_q2 = self.critic(states_t, actions_t)
        critic_loss = nn.MSELoss()(curr_q1, target_q) + nn.MSELoss()(curr_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # --- 2. 更新 Actor (Policy) ---
        # 採樣目前狀態下的新動作與機率
        new_actions, log_pi = self.policy.sample(states_t)
        # 用 Critic 評估新動作的值
        q1_new, q2_new = self.critic(states_t, new_actions)
        min_q_new = torch.min(q1_new, q2_new)
        
        # Policy 損失: 最小化 alpha * log_pi - min_q_new (即最大化期望價值與熵)
        policy_loss = (self.alpha * log_pi - min_q_new).mean()
        
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        # --- 3. 更新 溫度係數 Alpha ---
        if self.auto_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp().item()
            
        # --- 4. 軟更新 (Soft Update) Target Critic ---
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
            
        return critic_loss.item() + policy_loss.item()

    def save(self, path):
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'log_alpha': self.log_alpha if self.auto_entropy_tuning else None
        }, path)
        print(f"SAC 權重已儲存至: {path}")
        
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        if self.auto_entropy_tuning and checkpoint['log_alpha'] is not None:
            self.log_alpha.data.copy_(checkpoint['log_alpha'].data)
            self.alpha = self.log_alpha.exp().item()
        print(f"SAC 權重已從 {path} 載入成功")


class ReplayBuffer:
    """
    經驗回放緩衝區 (用於 SAC)
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (np.array(state, dtype=np.float32),
                np.array(action, dtype=np.float32),
                np.array(reward, dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array(done, dtype=np.float32))
                
    def __len__(self):
        return len(self.buffer)
