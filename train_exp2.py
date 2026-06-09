import os
import argparse
import numpy as np
import json
import torch
from env.campus_env import CampusEnv
from algorithms.dqn import DQNAgent
from algorithms.ppo import PPOAgent
from utils.visualization import plot_training_curves

def train_exp2(args):
    # 建立模型儲存目錄
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 設定動作空間類型
    if args.algo in ["dqn", "double_dqn", "ppo", "ppo_lagrangian"]:
        action_space_type = "discrete"
    else: 
        action_space_type = "continuous"
        
    print(f"開始訓練實驗組 2: {args.algo.upper()} | 動作空間: {action_space_type} | 動態行人數量: {args.num_obstacles} | 開啟 A* 全域引導")
    
    # 建立環境 (開啟 use_astar_guidance=True)
    from utils.map_generator import NCHU_LANDMARKS
    fixed_start = NCHU_LANDMARKS["興大大門"] if args.fixed_start else None
    
    env = CampusEnv(
        action_space_type=action_space_type,
        num_dynamic_obstacles=args.num_obstacles,
        render_mode=None,
        use_astar_guidance=True,
        fixed_start_node=fixed_start,
        done_on_collision=not (args.algo in ["ppo", "ppo_lagrangian"]),
        hierarchical=True
    )
    
    state_dim = env.observation_space.shape[0]
    print(f"觀測維度 (State Dimension): {state_dim} (包含 A* 引導特徵)")
    
    # 初始化代理人
    if args.algo == "dqn":
        action_dim = env.action_space.n
        # 傳統 DQN：double_dqn=False
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, lr=args.lr, double_dqn=False)
    elif args.algo == "double_dqn":
        action_dim = env.action_space.n
        # Double DQN：double_dqn=True
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, lr=args.lr, double_dqn=True)
    elif args.algo == "ppo":
        action_dim = env.action_space.n
        # 傳統 PPO：lagrangian=False, continuous=False
        agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, continuous=False, lr=args.lr, lagrangian=False)
    elif args.algo == "ppo_lagrangian":
        action_dim = env.action_space.n
        # PPO-Lagrangian：lagrangian=True, continuous=False
        agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, continuous=False, lr=args.lr, lagrangian=True, cost_limit=args.cost_limit)
        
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
            action = agent.select_action(state, evaluate=False)
                
            # 與環境交互
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 計算安全成本 (Safety Cost) 用於 PPO-Lagrangian
            collided = info.get("collided", False)
            # 引入危險接近區域懲罰 (與行人距離 < 1.0 扣 0.1)
            danger_zone = False
            for obs in env.dynamic_obstacles:
                if np.linalg.norm(env.robot_pos - obs["pos"]) < 1.0:
                    danger_zone = True
                    break
            cost = 1.0 if collided else (0.1 if danger_zone else 0.0)
            
            # 儲存經驗與更新代理人
            if args.algo in ["dqn", "double_dqn"]:
                # DQN 使用的是傳統 Transition
                agent.store_transition(state, action, reward, next_state, float(terminated))
                loss = agent.update()
            elif args.algo in ["ppo", "ppo_lagrangian"]:
                # PPO 儲存包含 cost 的 transition
                agent.store_transition(reward, float(terminated), cost)
                
            state = next_state
            episode_reward += reward
            
        # PPO 系列是在回合結束後進行 Policy 更新
        if args.algo in ["ppo", "ppo_lagrangian"]:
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
            
            # 額外指標字串
            eps_str = f" | Epsilon: {agent.epsilon:.2f}" if args.algo in ["dqn", "double_dqn"] else ""
            lag_str = f" | Beta: {agent.beta:.3f}" if args.algo == "ppo_lagrangian" else ""
            
            print(f"Episode {episode:4d}/{args.episodes} | 平均獎勵: {avg_reward:7.2f} | 成功率: {avg_success:5.1f}% | 碰撞率: {avg_collision:5.1f}%{eps_str}{lag_str}")
            
        # 定期儲存模型權重
        if episode % args.save_interval == 0 or episode == args.episodes:
            model_path = os.path.join(args.save_dir, f"{args.algo}_model.pt")
            agent.save(model_path)
            
    # 訓練完成，保存紀錄
    log_data = {
        "algo": args.algo,
        "rewards": [float(r) for r in reward_history],
        "success_rate": [float(s) for s in success_history],
        "collision_rate": [float(c) for c in collision_history]
    }
    log_path = os.path.join(args.save_dir, f"{args.algo}_training_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4)
        
    # 繪製訓練曲線
    plot_training_curves({args.algo.upper(): reward_history}, window_size=50, save_path=os.path.join(args.save_dir, f"{args.algo}_curve.png"))
    print(f"訓練完成！歷史數據已存至: {log_path}\n")
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訓練實驗組 2 (A* 全域引導) 各種演算法模型")
    parser.add_argument("--algo", type=str, default="double_dqn", choices=["dqn", "double_dqn", "ppo", "ppo_lagrangian"], help="選擇要訓練的演算法")
    parser.add_argument("--episodes", type=int, default=4000, help="訓練總回合數 (建議 4000)")
    parser.add_argument("--num_obstacles", type=int, default=20, help="地圖上動態行人的數量")
    parser.add_argument("--lr", type=float, default=3e-4, help="學習率")
    parser.add_argument("--cost_limit", type=float, default=0.05, help="PPO-Lagrangian 的安全限制限制 (預設 5% 碰撞率)")
    parser.add_argument("--save_dir", type=str, default="experiments/exp2_new", help="模型與日誌儲存路徑")
    parser.add_argument("--save_interval", type=int, default=500, help="模型儲存間隔")
    parser.add_argument("--log_interval", type=int, default=50, help="訓練進度日誌列印間隔")
    parser.add_argument("--fixed_start", action="store_true", default=False, help="是否固定起點為興大大門")
    
    args = parser.parse_args()
    train_exp2(args)
