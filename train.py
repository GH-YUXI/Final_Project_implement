import os
import argparse
import numpy as np
import json
from env.campus_env import CampusEnv
from algorithms.dqn import DQNAgent
from algorithms.ppo import PPOAgent
from algorithms.sac import SACAgent
from utils.visualization import plot_training_curves

def train(args):
    # 建立模型儲存目錄
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 根據演算法設定動作空間類型
    if args.algo == "dqn":
        action_space_type = "discrete"
    elif args.algo == "sac":
        action_space_type = "continuous"
    else: # ppo
        action_space_type = "continuous" if not args.discrete else "discrete"
        
    print(f"開始訓練 {args.algo.upper()} 演算法 | 動作空間: {action_space_type} | 動態行人數量: {args.num_obstacles}")
    
    # 建立訓練環境
    env = CampusEnv(
        action_space_type=action_space_type,
        num_dynamic_obstacles=args.num_obstacles,
        render_mode=None
    )
    
    state_dim = env.observation_space.shape[0]
    
    # 初始化代理人 (Agent)
    if args.algo == "dqn":
        action_dim = env.action_space.n
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, lr=args.lr)
    elif args.algo == "ppo":
        if action_space_type == "continuous":
            action_dim = env.action_space.shape[0]
            agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, continuous=True, lr=args.lr)
        else:
            action_dim = env.action_space.n
            agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, continuous=False, lr=args.lr)
    elif args.algo == "sac":
        action_dim = env.action_space.shape[0]
        agent = SACAgent(state_dim=state_dim, action_dim=action_dim, lr=args.lr)
        
    # 統計指標記錄器
    reward_history = []
    success_history = []
    collision_history = []
    
    # 滑動視窗記錄最近的表現
    recent_stats = {
        "rewards": [],
        "success": [],
        "collisions": []
    }
    
    for episode in range(1, args.episodes + 1):
        state, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 選擇動作
            if args.algo == "ppo":
                action = agent.select_action(state, evaluate=False)
            else:
                action = agent.select_action(state, evaluate=False)
                
            # 與環境交互
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 儲存經驗與更新代理人
            if args.algo == "dqn":
                agent.store_transition(state, action, reward, next_state, float(terminated))
                loss = agent.update()
            elif args.algo == "ppo":
                agent.store_transition(reward, float(terminated))
                # PPO 採集完一回合後更新
            elif args.algo == "sac":
                agent.store_transition(state, action, reward, next_state, float(terminated))
                loss = agent.update()
                
            state = next_state
            episode_reward += reward
            
        # PPO 演算法是在每個 Episode 結束後進行 Policy 更新
        if args.algo == "ppo":
            loss = agent.update()
            
        # 記錄統計資訊
        reached_goal = info.get("reached_goal", False)
        collided = info.get("collided", False)
        
        reward_history.append(episode_reward)
        success_history.append(1.0 if reached_goal else 0.0)
        collision_history.append(1.0 if collided else 0.0)
        
        recent_stats["rewards"].append(episode_reward)
        recent_stats["success"].append(1.0 if reached_goal else 0.0)
        recent_stats["collisions"].append(1.0 if collided else 0.0)
        
        # 限制滑動平均長度為最近 100 回合
        if len(recent_stats["rewards"]) > 100:
            for k in recent_stats:
                recent_stats[k].pop(0)
                
        # 列印訓練進度
        if episode % args.log_interval == 0:
            avg_reward = np.mean(recent_stats["rewards"])
            avg_success = np.mean(recent_stats["success"]) * 100
            avg_collision = np.mean(recent_stats["collisions"]) * 100
            
            # 獲取當前 Exploration 參數 (僅 DQN)
            eps_str = f" | Epsilon: {agent.epsilon:.2f}" if args.algo == "dqn" else ""
            # 獲取當前 Entropy Temperature 參數 (僅 SAC)
            alpha_str = f" | Temp Alpha: {agent.alpha:.3f}" if args.algo == "sac" else ""
            
            print(f"Episode {episode:4d}/{args.episodes} | 平均獎勵: {avg_reward:7.2f} | 成功率: {avg_success:5.1f}% | 碰撞率: {avg_collision:5.1f}%{eps_str}{alpha_str}")
            
        # 定期儲存模型權重
        if episode % args.save_interval == 0 or episode == args.episodes:
            model_path = os.path.join(args.save_dir, f"{args.algo}_model.pt")
            agent.save(model_path)
            
    # 訓練完成，保存獎勵紀錄 (轉換為 Python 原生 float 以避免 JSON 序列化錯誤)
    log_data = {
        "algo": args.algo,
        "rewards": [float(r) for r in reward_history],
        "success_rate": [float(s) for s in success_history],
        "collision_rate": [float(c) for c in collision_history]
    }
    log_path = os.path.join(args.save_dir, f"{args.algo}_training_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4)
        
    # 繪製單一演算法訓練曲線
    plot_training_curves({args.algo.upper(): reward_history}, window_size=50, save_path=os.path.join(args.save_dir, f"{args.algo}_curve.png"))
    print(f"訓練完成！歷史數據已存至: {log_path}")
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訓練校園送餐機器人 DRL 路徑規劃模型")
    parser.add_argument("--algo", type=str, default="ppo", choices=["dqn", "ppo", "sac"], help="選擇強化學習演算法")
    parser.add_argument("--discrete", action="store_true", help="若為 PPO，是否使用離散動作空間")
    parser.add_argument("--episodes", type=int, default=2000, help="訓練總回合數")
    parser.add_argument("--num_obstacles", type=int, default=20, help="地圖上動態行人的數量")
    parser.add_argument("--lr", type=float, default=3e-4, help="學習率")
    parser.add_argument("--save_dir", type=str, default="models", help="模型權重與日誌儲存路徑")
    parser.add_argument("--save_interval", type=int, default=200, help="模型儲存間隔回合數")
    parser.add_argument("--log_interval", type=int, default=50, help="訓練進度日誌列印間隔回合數")
    
    args = parser.parse_args()
    train(args)
