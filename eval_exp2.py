import os
import argparse
import numpy as np
import pandas as pd
import json
import torch
import matplotlib.pyplot as plt
from PIL import Image

from env.campus_env import CampusEnv
from algorithms.dqn import DQNAgent
from algorithms.ppo import PPOAgent
from algorithms.baselines import a_star, DWA
from utils.map_generator import generate_nchu_map, NCHU_LANDMARKS, MAP_FREE, MAP_ROAD, MAP_BUILDING, MAP_LAKE

# 設定中文字型
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def run_baseline_episode(algo_name, env, start_node, goal_node, eval_seed):
    """
    執行單個傳統/混合 Baseline 演算法測試 (A*, A* + DWA)
    """
    env.reset(seed=eval_seed, options={"start_node": start_node, "goal_node": goal_node})
    
    start_pos = env.robot_pos.copy()
    goal_pos = env.goal_pos.copy()
    
    trajectory = [start_pos.copy()]
    
    # 規劃全域 A* 路徑
    static_path = a_star(env.map_grid, start_node, goal_node)
    static_path_continuous = [np.array(pt) + 0.5 for pt in static_path]
    
    if algo_name == "A* + DWA":
        dwa = DWA(env.map_grid)
        
    waypoint_idx = 0
    done = False
    step_count = 0
    collided = False
    reached_goal = False
    
    while not done and step_count < env.max_steps:
        env._update_dynamic_obstacles()
        
        if algo_name == "A*":
            if len(static_path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                target = static_path_continuous[min(waypoint_idx, len(static_path_continuous)-1)]
                dist_to_waypoint = np.linalg.norm(target - env.robot_pos)
                if dist_to_waypoint < 0.5 and waypoint_idx < len(static_path_continuous) - 1:
                    waypoint_idx += 1
                    target = static_path_continuous[waypoint_idx]
                move_vec = target - env.robot_pos
                norm = np.linalg.norm(move_vec)
                if norm > 0:
                    move_vec = (move_vec / norm) * 0.8  # 最大步長 0.8
                    
        elif algo_name == "A* + DWA":
            if len(static_path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                # 尋找最近的 waypoint，並挑選前瞻點作為 DWA 的局部目標
                closest_idx = 0
                min_d = float('inf')
                for idx, pt in enumerate(static_path_continuous):
                    d = np.linalg.norm(env.robot_pos - pt)
                    if d < min_d:
                        min_d = d
                        closest_idx = idx
                lookahead = 4
                target_idx = min(closest_idx + lookahead, len(static_path_continuous) - 1)
                local_goal = static_path_continuous[target_idx]
                
                move_vec = dwa.plan(env.robot_pos, local_goal, env.dynamic_obstacles)
                
        # 執行移動
        env.robot_pos = env.robot_pos + move_vec
        env.robot_pos[0] = np.clip(env.robot_pos[0], 0.0, float(env.width))
        env.robot_pos[1] = np.clip(env.robot_pos[1], 0.0, float(env.height))
        
        trajectory.append(env.robot_pos.copy())
        
        # 碰撞與終點判定
        collided = env._check_collision()
        reached_goal = np.linalg.norm(env.robot_pos - goal_pos) < 1.0
        
        step_count += 1
        if collided or reached_goal:
            done = True
            
    # 計算路徑長度
    path_len = 0.0
    for idx in range(len(trajectory) - 1):
        path_len += np.linalg.norm(trajectory[idx+1] - trajectory[idx])
        
    # 計算平滑度 (相鄰轉向角之變異量)
    angles = []
    for idx in range(len(trajectory) - 2):
        v1 = trajectory[idx+1] - trajectory[idx]
        v2 = trajectory[idx+2] - trajectory[idx+1]
        a1 = np.arctan2(v1[1], v1[0])
        a2 = np.arctan2(v2[1], v2[0])
        angles.append(np.abs(a2 - a1))
    avg_smoothness = np.mean(angles) if len(angles) > 0 else 0.0
    
    return reached_goal, collided, step_count, path_len, avg_smoothness, trajectory

def run_drl_episode(env, agent, start_node, goal_node, eval_seed):
    """
    執行單個 DRL 演算法測試 (狀態空間內含 A* 引導特徵)
    """
    state, info = env.reset(seed=eval_seed, options={"start_node": start_node, "goal_node": goal_node})
    start_pos = env.robot_pos.copy()
    goal_pos = env.goal_pos.copy()
    
    trajectory = [start_pos.copy()]
    
    done = False
    step_count = 0
    collided = False
    reached_goal = False
    
    while not done:
        action = agent.select_action(state, evaluate=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        state = next_state
        trajectory.append(env.robot_pos.copy())
        step_count += 1
        
    reached_goal = info.get("reached_goal", False)
    collided = info.get("collided", False)
    
    # 計算路徑長度
    path_len = 0.0
    for idx in range(len(trajectory) - 1):
        path_len += np.linalg.norm(trajectory[idx+1] - trajectory[idx])
        
    # 計算平滑度
    angles = []
    for idx in range(len(trajectory) - 2):
        v1 = trajectory[idx+1] - trajectory[idx]
        v2 = trajectory[idx+2] - trajectory[idx+1]
        a1 = np.arctan2(v1[1], v1[0])
        a2 = np.arctan2(v2[1], v2[0])
        angles.append(np.abs(a2 - a1))
    avg_smoothness = np.mean(angles) if len(angles) > 0 else 0.0
    
    return reached_goal, collided, step_count, path_len, avg_smoothness, trajectory

def run_best_seed_search(algo_name, agent, start_node, goal_node, seed_range=30):
    """
    在 1 至 seed_range 種子中搜尋該演算法最優的執行軌跡
    """
    # 建立評估專用的臨時環境
    if algo_name in ["A*", "A* + DWA"]:
        env_type = "continuous" if "DWA" in algo_name else "discrete"
        temp_env = CampusEnv(action_space_type=env_type, num_dynamic_obstacles=20, use_astar_guidance=True, hierarchical=False)
    elif algo_name in ["A* + DQN", "A* + Double DQN", "A* + PPO", "A* + PPO-Lagrangian + Safety"]:
        temp_env = CampusEnv(action_space_type="discrete", num_dynamic_obstacles=20, use_astar_guidance=True, hierarchical=True)
    else: # other potential algorithms
        temp_env = CampusEnv(action_space_type="continuous", num_dynamic_obstacles=20, use_astar_guidance=True, hierarchical=True)
        
    best_trajectory = None
    best_steps = float('inf')
    best_seed = 1
    best_success = False
    min_dist_to_goal = float('inf') # 若全失敗，記錄最接近終點的
    
    for seed in range(1, seed_range + 1):
        if algo_name in ["A*", "A* + DWA"]:
            success, collided, steps, _, _, traj = run_baseline_episode(algo_name, temp_env, start_node, goal_node, seed)
        else:
            success, collided, steps, _, _, traj = run_drl_episode(temp_env, agent, start_node, goal_node, seed)
            
        final_dist = np.linalg.norm(traj[-1] - (np.array(goal_node) + 0.5))
        
        # 挑選邏輯：優先選擇成功且步數最少的；若皆失敗則選擇距離終點最近的
        if success:
            if not best_success or steps < best_steps:
                best_success = True
                best_steps = steps
                best_trajectory = traj
                best_seed = seed
        else:
            if not best_success and final_dist < min_dist_to_goal:
                min_dist_to_goal = final_dist
                best_steps = steps
                best_trajectory = traj
                best_seed = seed
                
    temp_env.close()
    return best_success, best_steps, best_trajectory, best_seed

def record_demo_gif(env, algo_name, agent, start_node, goal_node, save_path, best_seed):
    """
    使用最佳種子錄製慢速播放的 GIF 動態圖
    """
    env.reset(seed=best_seed, options={"start_node": start_node, "goal_node": goal_node})
    env.prev_dist_to_goal = np.linalg.norm(env.robot_pos - env.goal_pos)
    
    # 初始化 A* 路徑
    static_path = a_star(env.map_grid, start_node, goal_node)
    static_path_continuous = [np.array(pt) + 0.5 for pt in static_path]
    
    if algo_name == "A* + DWA":
        dwa = DWA(env.map_grid)
        
    frames = []
    done = False
    step_count = 0
    waypoint_idx = 0
    
    # 渲染首幀
    img = env.render()
    if img is not None:
        frames.append(Image.fromarray(img))
        
    while not done and step_count < env.max_steps:
        env._update_dynamic_obstacles()
        
        # 計算下一步動作
        if algo_name == "A*":
            if len(static_path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                target = static_path_continuous[min(waypoint_idx, len(static_path_continuous)-1)]
                dist_to_waypoint = np.linalg.norm(target - env.robot_pos)
                if dist_to_waypoint < 0.5 and waypoint_idx < len(static_path_continuous) - 1:
                    waypoint_idx += 1
                    target = static_path_continuous[waypoint_idx]
                move_vec = target - env.robot_pos
                norm = np.linalg.norm(move_vec)
                if norm > 0:
                    move_vec = (move_vec / norm) * 0.8
                    
        elif algo_name == "A* + DWA":
            if len(static_path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                closest_idx = 0
                min_d = float('inf')
                for idx, pt in enumerate(static_path_continuous):
                    d = np.linalg.norm(env.robot_pos - pt)
                    if d < min_d:
                        min_d = d
                        closest_idx = idx
                lookahead = 4
                target_idx = min(closest_idx + lookahead, len(static_path_continuous) - 1)
                local_goal = static_path_continuous[target_idx]
                move_vec = dwa.plan(env.robot_pos, local_goal, env.dynamic_obstacles)
                
        else: # DRL 系列
            # 取得環境當前狀態
            state = env._get_obs()
            action = agent.select_action(state, evaluate=True)
            # 在環境內部進行真實 step，以便動態障礙物更新和渲染
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
        if algo_name in ["A*", "A* + DWA"]:
            # 傳統 Baseline 手動執行位置移動與碰撞檢測
            env.robot_pos = env.robot_pos + move_vec
            env.robot_pos[0] = np.clip(env.robot_pos[0], 0.0, float(env.width))
            env.robot_pos[1] = np.clip(env.robot_pos[1], 0.0, float(env.height))
            collided = env._check_collision()
            reached_goal = np.linalg.norm(env.robot_pos - env.goal_pos) < 1.0
            step_count += 1
            if collided or reached_goal:
                done = True
                
        # 繪製當前幀
        if algo_name not in ["A*", "A* + DWA"] and hasattr(env, 'captured_frames') and env.captured_frames:
            for f in env.captured_frames:
                frames.append(Image.fromarray(f))
            env.captured_frames = []
        else:
            img = env.render()
            if img is not None:
                frames.append(Image.fromarray(img))
            
    # 慢速保存 GIF: 120ms 每幀，結尾停留 10 幀 (1.2 秒)
    if len(frames) > 0:
        for _ in range(10):
            frames.append(frames[-1])
            
        frames[0].save(
            save_path,
            save_all=True,
            append_images=frames[1:],
            duration=120,
            loop=0
        )
        print(f"錄製 {algo_name} 測試動態圖成功: {save_path} (共 {len(frames)} 幀)")

def plot_trajectory_comparison(map_grid, trajectories, start, goal, save_path):
    """
    繪製 6 種演算法軌跡對比圖
    """
    height, width = map_grid.shape
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    
    # 建立自訂色彩映射
    map_rgb = np.zeros((height, width, 3))
    map_rgb[map_grid == MAP_FREE] = [0.85, 0.95, 0.85]      # 草地
    map_rgb[map_grid == MAP_ROAD] = [0.82, 0.82, 0.82]      # 道路
    map_rgb[map_grid == MAP_BUILDING] = [0.45, 0.45, 0.45]  # 建築物
    map_rgb[map_grid == MAP_LAKE] = [0.39, 0.58, 0.93]      # 中興湖 (CornflowerBlue)
    
    # 繪製背景地圖
    ax.imshow(map_rgb, origin='upper')
    
    # 繪製地標文字
    for name, pos in NCHU_LANDMARKS.items():
        ax.text(pos[0], pos[1], name, fontsize=9, fontweight="bold", 
                ha="center", va="center", color="#333333",
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))
                
    # 針對實驗組 2 設計色彩與線條
    colors = {
        "A*": {"color": "#E74C3C", "ls": "-"},               # 紅色
        "A* + DWA": {"color": "#8E44AD", "ls": "--"},         # 紫色 虛線
        "A* + DQN": {"color": "#2980B9", "ls": "-."},         # 藍色 點劃線
        "A* + Double DQN": {"color": "#27AE60", "ls": "-"},  # 綠色
        "A* + PPO": {"color": "#F39C12", "ls": "-"},         # 橙色
        "A* + PPO-Lagrangian + Safety": {"color": "#2C3E50", "ls": "-"} # 深灰
    }
    
    for name, path in trajectories.items():
        if len(path) == 0:
            continue
        path = np.array(path)
        style = colors.get(name, {"color": "black", "ls": "-"})
        ax.plot(path[:, 0] - 0.5, path[:, 1] - 0.5, label=name, 
                color=style["color"], linestyle=style["ls"], 
                linewidth=2.5, alpha=0.9)
                
    # 標記起點和終點
    ax.scatter(start[0] - 0.5, start[1] - 0.5, color="#1e90ff", marker="^", s=180, zorder=5, label="起點 (Start)")
    ax.scatter(goal[0] - 0.5, goal[1] - 0.5, color="#ffd700", marker="*", s=250, edgecolors="black", linewidths=1.2, zorder=5, label="終點 (Goal)")
    
    # 圖表美化
    ax.set_title("實驗組 2 配送路徑規劃軌跡對比 (NCHU Map)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xlabel("X (Width)", fontsize=11)
    ax.set_ylabel("Y (Height)", fontsize=11)
    ax.grid(True, which="both", color="#cccccc", linestyle=":", alpha=0.5)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"軌跡對比圖已保存至: {save_path}")

def evaluate_all(args):
    print("="*40 + " 開始執行實驗組 2 評估與對照測試 " + "="*40)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 1. 建立測試環境
    env_discrete = CampusEnv(action_space_type="discrete", num_dynamic_obstacles=args.num_obstacles, use_astar_guidance=True)
    env_continuous = CampusEnv(action_space_type="continuous", num_dynamic_obstacles=args.num_obstacles, use_astar_guidance=True)
    
    state_dim = env_discrete.observation_space.shape[0]
    action_dim_discrete = env_discrete.action_space.n
    action_dim_continuous = env_continuous.action_space.shape[0]
    
    # 2. 載入並初始化各 DRL 代理人
    agents = {}
    
    # A* + DQN
    dqn_path = os.path.join(args.save_dir, "dqn_model.pt")
    if os.path.exists(dqn_path):
        agent_dqn = DQNAgent(state_dim=state_dim, action_dim=action_dim_discrete, double_dqn=False)
        agent_dqn.load(dqn_path)
        agents["A* + DQN"] = agent_dqn
    else:
        print(f"⚠️ 未找到 DQN 模型檔: {dqn_path}，評估時將跳過此演算法。")
        
    # A* + Double DQN
    ddqn_path = os.path.join(args.save_dir, "double_dqn_model.pt")
    if os.path.exists(ddqn_path):
        agent_ddqn = DQNAgent(state_dim=state_dim, action_dim=action_dim_discrete, double_dqn=True)
        agent_ddqn.load(ddqn_path)
        agents["A* + Double DQN"] = agent_ddqn
    else:
        print(f"⚠️ 未找到 Double DQN 模型檔: {ddqn_path}，評估時將跳過此演算法。")
        
    # A* + PPO
    ppo_path = os.path.join(args.save_dir, "ppo_model.pt")
    if os.path.exists(ppo_path):
        agent_ppo = PPOAgent(state_dim=state_dim, action_dim=action_dim_discrete, continuous=False, lagrangian=False)
        agent_ppo.load(ppo_path)
        agents["A* + PPO"] = agent_ppo
    else:
        print(f"⚠️ 未找到 PPO 模型檔: {ppo_path}，評估時將跳過此演算法。")
        
    # A* + PPO-Lagrangian + Safety
    lag_path = os.path.join(args.save_dir, "ppo_lagrangian_model.pt")
    if os.path.exists(lag_path):
        agent_lag = PPOAgent(state_dim=state_dim, action_dim=action_dim_discrete, continuous=False, lagrangian=True)
        agent_lag.load(lag_path)
        agents["A* + PPO-Lagrangian + Safety"] = agent_lag
    else:
        print(f"⚠️ 未找到 PPO-Lagrangian 模型檔: {lag_path}，評估時將跳過此演算法。")
        
    # 3. 開始定量評估測試 (定量的 50 趟對照實驗)
    np.random.seed(args.seed)
    test_tasks = []
    target_landmarks = ["綜合教學大樓", "雲平樓", "理學大樓", "機械系館"]
    for _ in range(args.num_runs):
        goal_name = np.random.choice(target_landmarks)
        test_tasks.append({
            "start_node": NCHU_LANDMARKS["興大大門"],
            "goal_node": NCHU_LANDMARKS[goal_name]
        })

    summary_data = []
    all_methods = ["A*", "A* + DWA"] + list(agents.keys())
    
    for method in all_methods:
        success_count = 0
        total_steps = 0
        total_path_len = 0.0
        total_smoothness = 0.0
        collision_count = 0
        
        # 進行定量評估
        for run_i, task in enumerate(test_tasks):
            eval_seed = args.seed + run_i
            start_node = task["start_node"]
            goal_node = task["goal_node"]
            
            if method in ["A*", "A* + DWA"]:
                env = env_discrete if method == "A*" else env_continuous
                env.hierarchical = False
                success, collided, steps, path_len, smoothness, _ = run_baseline_episode(method, env, start_node, goal_node, eval_seed)
            else:
                agent = agents[method]
                env = env_discrete if ("DQN" in method or "PPO" in method) else env_continuous
                env.hierarchical = True
                success, collided, steps, path_len, smoothness, _ = run_drl_episode(env, agent, start_node, goal_node, eval_seed)
                
            if success:
                success_count += 1
                total_steps += steps
                total_path_len += path_len
                total_smoothness += smoothness
            if collided:
                collision_count += 1
                
        # 統計各指標平均值 (僅對成功的趟進行平均計算以反映導航路徑表現)
        avg_steps = f"{total_steps / success_count:.2f}" if success_count > 0 else "N/A"
        avg_path_len = f"{total_path_len / success_count:.2f}" if success_count > 0 else "N/A"
        avg_smoothness = f"{total_smoothness / success_count:.3f}" if success_count > 0 else "N/A"
        
        success_rate = (success_count / args.num_runs) * 100
        collision_rate = (collision_count / args.num_runs) * 100
        
        # 建議回合數
        suggested_epochs = {
            "A*": "N/A",
            "A* + DWA": "N/A",
            "A* + DQN": "4000",
            "A* + Double DQN": "4000",
            "A* + PPO": "4000",
            "A* + PPO-Lagrangian + Safety": "4000"
        }
        actual_epochs = {
            "A*": "N/A",
            "A* + DWA": "N/A",
            "A* + DQN": "4000" if "A* + DQN" in agents else "N/A",
            "A* + Double DQN": "4000" if "A* + Double DQN" in agents else "N/A",
            "A* + PPO": "10000" if "A* + PPO" in agents else "N/A",
            "A* + PPO-Lagrangian + Safety": "10000" if "A* + PPO-Lagrangian + Safety" in agents else "N/A"
        }
        
        summary_data.append({
            "演算法": method,
            "建議訓練回合數": suggested_epochs[method],
            "實際訓練回合數": actual_epochs[method],
            "評估成功率 (%)": f"{success_rate:.1f}%",
            "評估碰撞率 (%)": f"{collision_rate:.1f}%",
            "平均完成步數": avg_steps,
            "平均路徑長度 (格)": avg_path_len,
            "平滑度 (轉向角偏差)": avg_smoothness
        })
        
    df_summary = pd.DataFrame(summary_data)
    print("\n" + "="*40 + " 實驗組 2 定量對比評估數據結果 " + "="*40)
    print(df_summary.to_markdown(index=False))
    print("="*100)
    
    # 寫入定量對照報告 JSON
    eval_log_path = os.path.join(args.save_dir, "evaluation_report.json")
    with open(eval_log_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)
        
    # 4. 定性 Demo 展示與最優種子搜尋
    demo_runs_summary = []
    
    demo_landmarks = [
        ("綜合教學大樓", NCHU_LANDMARKS["興大大門"], NCHU_LANDMARKS["綜合教學大樓"], "general"),
        ("雲平樓", NCHU_LANDMARKS["興大大門"], NCHU_LANDMARKS["雲平樓"], "yunping"),
        ("理學大樓", NCHU_LANDMARKS["興大大門"], NCHU_LANDMARKS["理學大樓"], "science"),
        ("機械系館", NCHU_LANDMARKS["興大大門"], NCHU_LANDMARKS["機械系馆"] if "機械系馆" in NCHU_LANDMARKS else NCHU_LANDMARKS["機械系館"], "mech")
    ]
    
    map_grid = env_discrete.map_grid
    
    # 遍歷 4 大目標地標，進行最優種子搜尋與繪圖
    for name, start_node, goal_node, g_suffix in demo_landmarks:
        task_trajectories = {}
        
        print(f"\n[定性 Demo] 搜尋前往 [{name}] 的最優執行種子...")
        
        for method in all_methods:
            agent = agents.get(method, None)
            success, steps, traj, best_seed = run_best_seed_search(method, agent, start_node, goal_node, seed_range=30)
            
            task_trajectories[method] = traj
            
            # 錄製動態 GIF
            gif_path = os.path.join(args.save_dir, f"demo_{method.replace('*', '_star').replace(' ', '_').replace('-', '_').replace('+', '_').lower()}_to_{g_suffix}_v2.gif")
            env_render = env_discrete if ("DQN" in method or "PPO" in method or method == "A*") else env_continuous
            
            # 開啟分級控制標誌
            env_render.hierarchical = (method not in ["A*", "A* + DWA"])
            
            # 開啟渲染模式錄製
            env_render.render_mode = "rgb_array"
            record_demo_gif(env_render, method, agent, start_node, goal_node, gif_path, best_seed)
            env_render.render_mode = None
            
            demo_runs_summary.append({
                "目標大樓": name,
                "演算法": method,
                "最佳種子 (Seed)": best_seed,
                "是否成功抵達": "成功" if success else "失敗",
                "經過步數": int(steps)
            })
            
        # 視覺化該任務的軌跡對比圖
        plot_trajectory_comparison(
            map_grid,
            task_trajectories,
            np.array(start_node) + 0.5,
            np.array(goal_node) + 0.5,
            save_path=os.path.join(args.save_dir, f"trajectory_comparison_{g_suffix}_v2.png")
        )
        
    # 儲存 Demo 對比表
    demo_df = pd.DataFrame(demo_runs_summary)
    print("\n" + "="*40 + " Demo 任務最佳 Seed 執行結果對比表 " + "="*40)
    print(demo_df.to_markdown(index=False))
    print("="*100)
    
    demo_log_path = os.path.join(args.save_dir, "demo_runs_report.json")
    with open(demo_log_path, "w", encoding="utf-8") as f:
        json.dump(demo_runs_summary, f, indent=4, ensure_ascii=False)
        
    env_discrete.close()
    env_continuous.close()
    
    # 5. 自動生成該實驗組的 walkthrough.md 報告
    workspace_walkthrough_path = os.path.join(os.path.dirname(args.save_dir) if os.path.dirname(args.save_dir) else ".", "walkthrough.md")
    
    walkthrough_dir = os.path.dirname(workspace_walkthrough_path) if os.path.dirname(workspace_walkthrough_path) else "."
    rel_save_dir = os.path.relpath(args.save_dir, walkthrough_dir).replace("\\", "/")
    
    # 複製地圖預覽
    src_map_path = os.path.join("models", "nchu_map_updated_v2.png")
    dst_map_path = os.path.join(args.save_dir, "nchu_map_updated_v2.png")
    if os.path.exists(src_map_path) and not os.path.exists(dst_map_path):
        import shutil
        try:
            shutil.copy(src_map_path, dst_map_path)
        except Exception as e:
            pass
            
    md_content = []
    md_content.append("# 專案實作成果報告 (實驗組 2 — A* 全域引導對照組)")
    md_content.append(f"\n本報告由 `eval_exp2.py` 自動生成。本實驗探討以 **A* 演算法作為全域路網引導**，融合局部避障/控制演算法的效果。動態行人設定為 **{args.num_obstacles} 人**，定量評估運行了 **{args.num_runs} 趟**。")
    md_content.append("\n---")
    
    md_content.append("\n## 1. 演算法定量評估對比數據")
    md_content.append("\n以下為對齊隨機 Seed 評估的指標對比，確保所有演算法面對 100% 相同配置的行人與干擾軌跡：\n")
    
    md_content.append("| 演算法 | 建議訓練回合數 | 實際訓練回合數 | 評估成功率 (%) | 評估碰撞率 (%) | 平均完成步數 | 平均路徑長度 (格) | 平滑度 (轉向角偏差) |")
    md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for row in summary_data:
        md_content.append(f"| **{row['演算法']}** | {row['建議訓練回合數']} | {row['實際訓練回合數']} | {row['評估成功率 (%)']} | {row['評估碰撞率 (%)']} | {row['平均完成步數']} | {row['平均路徑長度 (格)']} | {row['平滑度 (轉向角偏差)']} |")
        
    md_content.append("\n---")
    md_content.append("\n## 2. Demo 任務最佳 Seed 執行結果對比表")
    md_content.append("\n系統在 1 至 30 種子中進行搜尋，挑選出最優（成功且步數最少；或最接近目標）的軌跡進行展示：\n")
    
    md_content.append("| 目標大樓 | 演算法 | 最佳種子 (Seed) | 是否成功抵達 | 經過步數 |")
    md_content.append("| :--- | :--- | :---: | :---: | :---: |")
    for row in demo_runs_summary:
        md_content.append(f"| **{row['目標大樓']}** | {row['演算法']} | {row['最佳種子 (Seed)']} | {row['是否成功抵達']} | {row['經過步數']} |")
        
    md_content.append("\n---")
    md_content.append("\n## 3. 配送任務動態圖演示 (可直接於 Markdown 預覽器查看)")
    md_content.append(f"\n所有 GIF 圖與軌跡圖已輸出至 `{args.save_dir}/` 資料夾中。\n")
    
    md_content.append("### 校園地圖預覽")
    md_content.append(f"![NCHU Map](./{rel_save_dir}/nchu_map_updated_v2.png)\n")
    
    for name, _, _, g_suffix in demo_landmarks:
        md_content.append(f"\n### 📍 {name} 配送任務軌跡對比")
        md_content.append(f"![{name} 軌跡對比](./{rel_save_dir}/trajectory_comparison_{g_suffix}_v2.png)\n")
        
        md_content.append("\n#### 各演算法動態避障過程：")
        for method in all_methods:
            m_fn = method.replace('*', '_star').replace(' ', '_').replace('-', '_').replace('+', '_').lower()
            md_content.append(f"- **{method}**:")
            md_content.append(f"  ![{method} to {name}](./{rel_save_dir}/demo_{m_fn}_to_{g_suffix}_v2.gif)")
            
    with open(workspace_walkthrough_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))
    print(f"\n工作區版 Walkthrough 報告已更新至: {workspace_walkthrough_path}")
    print("="*40 + " 實驗組 2 評估與對照測試執行完畢 " + "="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="評估與對比實驗組 2 演算法模型")
    parser.add_argument("--save_dir", type=str, default="experiments/exp2_new", help="模型與日誌存放目錄")
    parser.add_argument("--num_obstacles", type=int, default=20, help="地圖上動態行人的數量")
    parser.add_argument("--num_runs", type=int, default=50, help="定量測試評估的次數")
    parser.add_argument("--seed", type=int, default=42, help="對齊行人運動隨機數種子")
    
    args = parser.parse_args()
    evaluate_all(args)
