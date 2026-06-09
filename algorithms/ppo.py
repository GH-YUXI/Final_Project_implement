import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
import numpy as np

class ActorCritic(nn.Module):
    """
    Actor-Critic 網路，同時支援離散與連續動作空間
    """
    def __init__(self, state_dim, action_dim, continuous=False):
        super(ActorCritic, self).__init__()
        self.continuous = continuous
        
        # 共享特徵網絡
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Critic 網絡: 評估狀態價值 V(s)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Actor 網絡: 輸出動作分布
        if self.continuous:
            # 連續空間: 輸出每個動作維度的 Mean
            self.actor_mean = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Tanh()  # 限制在 [-1, 1] 間
            )
            # 動作維度的標準差 Log Std (可學習參數)
            self.actor_logstd = nn.Parameter(torch.zeros(action_dim))
        else:
            # 離散空間: 輸出各個離散動作的 Logits
            self.actor_logits = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim)
            )
            
    def forward(self, state):
        features = self.shared_net(state)
        value = self.critic(features)
        
        if self.continuous:
            mean = self.actor_mean(features)
            std = torch.exp(self.actor_logstd)
            dist = Normal(mean, std)
        else:
            logits = self.actor_logits(features)
            dist = Categorical(logits=logits)
            
        return dist, value


class PPOAgent:
    """
    Proximal Policy Optimization (PPO) 代理人
    """
    def __init__(self, state_dim, action_dim, continuous=False, lr=3e-4, 
                 gamma=0.99, gae_lambda=0.95, clip_coef=0.2, entropy_coef=0.01, 
                 value_coef=0.5, ppo_epochs=10, batch_size=64,
                 lagrangian=False, cost_limit=0.05, lr_beta=0.01):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.continuous = continuous
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        
        # Safe RL Lagrangian 參數
        self.lagrangian = lagrangian
        self.cost_limit = cost_limit
        self.lr_beta = lr_beta
        self.beta = 0.0  # 拉格朗日乘子
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 實例化 AC 網路
        self.ac = ActorCritic(state_dim, action_dim, continuous).to(self.device)
        self.optimizer = optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        
        # 暫存軌跡 Buffer
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.costs = []
        
    def select_action(self, state, evaluate=False):
        """
        給定觀測狀態，採樣動作。
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist, value = self.ac(state_t)
            if evaluate:
                if self.continuous:
                    action = dist.mean
                else:
                    action = dist.probs.argmax(dim=-1)
            else:
                action = dist.sample()
                
            logprob = dist.log_prob(action).sum(dim=-1)
            
        action_np = action.cpu().numpy()[0]
        
        # 儲存用於訓練的資訊 (非評估模式)
        if not evaluate:
            self.states.append(state)
            self.actions.append(action_np)
            self.logprobs.append(logprob.item())
            self.values.append(value.item())
            
        return action_np
        
    def store_transition(self, reward, done, cost=0.0):
        self.rewards.append(reward)
        self.dones.append(done)
        self.costs.append(cost)
        
    def update(self):
        """
        計算 GAE，並使用 PPO 剪裁損失更新網路
        """
        if len(self.states) == 0:
            return None
            
        # 1. 轉化為張量
        states_t = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions_t = torch.FloatTensor(np.array(self.actions)).to(self.device) if self.continuous else torch.LongTensor(np.array(self.actions)).to(self.device)
        old_logprobs_t = torch.FloatTensor(np.array(self.logprobs)).to(self.device)
        values_t = torch.FloatTensor(np.array(self.values)).to(self.device)
        
        # 1.5 若為 PPO-Lagrangian，則進行乘子更新與回報處罰 (Reward Shaping)
        if self.lagrangian:
            batch_costs = np.array(self.costs)
            avg_cost = np.mean(batch_costs)
            # 更新拉格朗日乘子 beta: beta = max(0, beta + lr_beta * (avg_cost - cost_limit))
            self.beta = max(0.0, self.beta + self.lr_beta * (avg_cost - self.cost_limit))
            # 調整回報： r' = r - beta * cost
            adjusted_rewards = [r - self.beta * c for r, c in zip(self.rewards, self.costs)]
        else:
            adjusted_rewards = self.rewards
            
        # 計算下一個狀態的價值估算 (GAE 使用)
        # 由於我們每次在一回合結束後更新，下一個狀態價值設為 0
        next_value = 0.0
        
        # 2. 計算優勢估算 (GAE) 與 回報 Target (Returns)
        returns = []
        advantages = []
        gae = 0
        
        for step in reversed(range(len(adjusted_rewards))):
            r = adjusted_rewards[step]
            done = self.dones[step]
            
            # 若為最後一個 step，next_val 為 0
            next_val = next_value if step == len(adjusted_rewards) - 1 else values_t[step + 1].item()
            
            delta = r + self.gamma * next_val * (1 - done) - values_t[step].item()
            gae = delta + self.gamma * self.gae_lambda * (1 - done) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values_t[step].item())
            
        returns_t = torch.FloatTensor(returns).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        
        # 優勢標準化 (避免單步軌跡或標準差為 0 導致除以 0/NaN)
        if len(advantages_t) > 1:
            std = advantages_t.std()
            if std > 1e-8:
                advantages_t = (advantages_t - advantages_t.mean()) / std
            else:
                advantages_t = advantages_t - advantages_t.mean()
        else:
            advantages_t = torch.zeros_like(advantages_t)
        
        loss_history = []
        
        # 3. 進行 PPO Epoch 梯度更新
        dataset_size = len(self.states)
        indices = np.arange(dataset_size)
        
        for epoch in range(self.ppo_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                
                b_states = states_t[batch_idx]
                b_actions = actions_t[batch_idx]
                b_old_logprobs = old_logprobs_t[batch_idx]
                b_returns = returns_t[batch_idx]
                b_advantages = advantages_t[batch_idx]
                
                # 計算新分佈下的機率與價值
                dist, value = self.ac(b_states)
                new_logprob = dist.log_prob(b_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)
                
                # 機率比 ratio = pi_theta(a|s) / pi_old(a|s)
                ratio = torch.exp(new_logprob - b_old_logprobs)
                
                # Clipped Policy 損失
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value 損失 (MSE)
                value_loss = self.value_coef * nn.MSELoss()(value.squeeze(-1), b_returns)
                
                # Entropy 損失
                entropy_loss = -self.entropy_coef * entropy.mean()
                
                # 總損失
                total_loss = policy_loss + value_loss + entropy_loss
                
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                loss_history.append(total_loss.item())
                
        # 4. 清空軌跡
        self.clear_buffer()
        
        return np.mean(loss_history)
        
    def clear_buffer(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.costs = []
        
    def save(self, path):
        torch.save(self.ac.state_dict(), path)
        print(f"PPO 權重已儲存至: {path}")
        
    def load(self, path):
        self.ac.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))
        print(f"PPO 權重已從 {path} 載入成功")
