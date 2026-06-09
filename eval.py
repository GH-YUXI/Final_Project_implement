import os
import argparse
import numpy as np
import pandas as pd
import json
import torch
from env.campus_env import CampusEnv
from algorithms.dqn import DQNAgent
from algorithms.ppo import PPOAgent
from algorithms.sac import SACAgent
from algorithms.baselines import a_star, DStarLite, DWA
from utils.visualization import plot_trajectory_comparison
from utils.map_generator import NCHU_LANDMARKS
from PIL import Image

def get_path_smoothness(trajectory):
    """
    計算軌跡的平滑度：平均轉向角變化（弧度）
    """
    if len(trajectory) < 3:
        return 0.0
    
    angles = []
    for i in range(len(trajectory) - 2):
        p1 = np.array(trajectory[i])
        p2 = np.array(trajectory[i+1])
        p3 = np.array(trajectory[i+2])
        
        v1 = p2 - p1
        v2 = p3 - p2
        
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 < 1e-5 or norm2 < 1e-5:
            continue
            
        cos_theta = np.dot(v1, v2) / (norm1 * norm2)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angle = np.arccos(cos_theta)
        angles.append(angle)
        
    return np.mean(angles) if len(angles) > 0 else 0.0

def run_baseline_episode(env, algo_name, start_node, goal_node, seed=None):
    """
    執行一個傳統基準演算法的回合並收集指標
    """
    state, info = env.reset(seed=seed, options={"start_node": start_node, "goal_node": goal_node})
    
    start_pos = env.robot_pos.copy()
    goal_pos = env.goal_pos.copy()
    
    trajectory = [start_pos.copy()]
    
    # 針對 A* 和 D* Lite 初始化路徑
    if algo_name == "A*":
        static_path = a_star(env.map_grid, start_node, goal_node)
        # 轉化為連續坐標點
        static_path_continuous = [np.array(pt) + 0.5 for pt in static_path]
        waypoint_idx = 0
    elif algo_name == "D* Lite":
        dstar = DStarLite(env.map_grid, start_node, goal_node)
        waypoint_idx = 0
    elif algo_name == "DWA":
        dwa = DWA(env.map_grid)
        
    done = False
    step_count = 0
    collided = False
    reached_goal = False
    
    while not done and step_count < env.max_steps:
        env._update_dynamic_obstacles()
        
        # 根據演算法計算下一步移動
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
        
        elif algo_name == "D* Lite":
            # 獲取感測範圍內的動態障礙物
            local_obstacles = []
            for obs in env.dynamic_obstacles:
                if np.linalg.norm(obs["pos"] - env.robot_pos) < env.radar_max_range:
                    local_obstacles.append(obs["pos"].copy())
            
            curr_grid = (int(env.robot_pos[0]), int(env.robot_pos[1]))
            path = dstar.update_obstacles_and_replan(curr_grid, local_obstacles)
            path_continuous = [np.array(pt) + 0.5 for pt in path]
            
            if len(path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                # 追蹤當前路徑的下一個點
                target = path_continuous[min(1, len(path_continuous)-1)]
                move_vec = target - env.robot_pos
                norm = np.linalg.norm(move_vec)
                if norm > 0:
                    move_vec = (move_vec / norm) * 0.8
                    
        elif algo_name == "DWA":
            move_vec = dwa.plan(env.robot_pos, goal_pos, env.dynamic_obstacles)
            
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
            
    # 計算軌跡長度
    trajectory = np.array(trajectory)
    path_len = np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1)) if len(trajectory) > 1 else 0.0
    smoothness = get_path_smoothness(trajectory)
    
    return reached_goal, collided, step_count, path_len, smoothness, trajectory


def run_drl_episode(env, agent, start_node, goal_node, seed=None):
    """
    執行一個已訓練的 DRL 模型回合並收集指標
    """
    state, info = env.reset(seed=seed, options={"start_node": start_node, "goal_node": goal_node})
    
    start_pos = env.robot_pos.copy()
    goal_pos = env.goal_pos.copy()
    
    trajectory = [start_pos.copy()]
    done = False
    step_count = 0
    
    while not done:
        action = agent.select_action(state, evaluate=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        state = next_state
        trajectory.append(env.robot_pos.copy())
        step_count += 1
        
    reached_goal = info.get("reached_goal", False)
    collided = info.get("collided", False)
    
    trajectory = np.array(trajectory)
    path_len = np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1)) if len(trajectory) > 1 else 0.0
    smoothness = get_path_smoothness(trajectory)
    
    return reached_goal, collided, step_count, path_len, smoothness, trajectory


def find_best_demo_run(env, algo_name, agent, start_node, goal_node, num_obstacles):
    """
    測試種子 1 到 30，尋找最優（或最接近）的軌跡。
    優先選擇：成功抵達目標，且步數最少的。
    若都未成功：選擇軌跡中與目標點的最小歐氏距離最近的。
    """
    best_seed = 1
    best_success = False
    best_steps = float('inf')
    best_min_dist = float('inf')
    best_traj = None
    
    # 建立臨時不渲染環境，避免干擾主要評估
    temp_env = CampusEnv(
        action_space_type=env.action_space_type,
        num_dynamic_obstacles=num_obstacles,
        render_mode=None
    )
    
    goal_pos = np.array(goal_node, dtype=np.float32) + 0.5
    
    for seed in range(1, 31):
        state, info = temp_env.reset(seed=seed, options={"start_node": start_node, "goal_node": goal_node})
        
        # 傳統演算法初始化
        if algo_name == "A*":
            static_path = a_star(temp_env.map_grid, start_node, goal_node)
            static_path_continuous = [np.array(pt) + 0.5 for pt in static_path]
            waypoint_idx = 0
        elif algo_name == "D* Lite":
            dstar = DStarLite(temp_env.map_grid, start_node, goal_node)
            waypoint_idx = 0
        elif algo_name == "DWA":
            dwa = DWA(temp_env.map_grid)
            
        trajectory = [temp_env.robot_pos.copy()]
        done = False
        step_count = 0
        collided = False
        reached_goal = False
        min_dist_this_run = np.linalg.norm(temp_env.robot_pos - goal_pos)
        
        while not done and step_count < temp_env.max_steps:
            temp_env._update_dynamic_obstacles()
            
            if algo_name == "A*":
                if len(static_path_continuous) == 0:
                    move_vec = np.array([0.0, 0.0])
                else:
                    target = static_path_continuous[min(waypoint_idx, len(static_path_continuous)-1)]
                    dist_to_waypoint = np.linalg.norm(target - temp_env.robot_pos)
                    if dist_to_waypoint < 0.5 and waypoint_idx < len(static_path_continuous) - 1:
                        waypoint_idx += 1
                        target = static_path_continuous[waypoint_idx]
                    move_vec = target - temp_env.robot_pos
                    norm = np.linalg.norm(move_vec)
                    if norm > 0:
                        move_vec = (move_vec / norm) * 0.8
                temp_env.robot_pos = temp_env.robot_pos + move_vec
                temp_env.robot_pos[0] = np.clip(temp_env.robot_pos[0], 0.0, float(temp_env.width))
                temp_env.robot_pos[1] = np.clip(temp_env.robot_pos[1], 0.0, float(temp_env.height))
                collided = temp_env._check_collision()
                reached_goal = np.linalg.norm(temp_env.robot_pos - goal_pos) < 1.0
                done = collided or reached_goal
                
            elif algo_name == "D* Lite":
                local_obstacles = []
                for obs in temp_env.dynamic_obstacles:
                    if np.linalg.norm(obs["pos"] - temp_env.robot_pos) < temp_env.radar_max_range:
                        local_obstacles.append(obs["pos"].copy())
                curr_grid = (int(temp_env.robot_pos[0]), int(temp_env.robot_pos[1]))
                path = dstar.update_obstacles_and_replan(curr_grid, local_obstacles)
                path_continuous = [np.array(pt) + 0.5 for pt in path]
                
                if len(path_continuous) == 0:
                    move_vec = np.array([0.0, 0.0])
                else:
                    target = path_continuous[min(1, len(path_continuous)-1)]
                    move_vec = target - temp_env.robot_pos
                    norm = np.linalg.norm(move_vec)
                    if norm > 0:
                        move_vec = (move_vec / norm) * 0.8
                temp_env.robot_pos = temp_env.robot_pos + move_vec
                temp_env.robot_pos[0] = np.clip(temp_env.robot_pos[0], 0.0, float(temp_env.width))
                temp_env.robot_pos[1] = np.clip(temp_env.robot_pos[1], 0.0, float(temp_env.height))
                collided = temp_env._check_collision()
                reached_goal = np.linalg.norm(temp_env.robot_pos - goal_pos) < 1.0
                done = collided or reached_goal
                
            elif algo_name == "DWA":
                move_vec = dwa.plan(temp_env.robot_pos, goal_pos, temp_env.dynamic_obstacles)
                temp_env.robot_pos = temp_env.robot_pos + move_vec
                temp_env.robot_pos[0] = np.clip(temp_env.robot_pos[0], 0.0, float(temp_env.width))
                temp_env.robot_pos[1] = np.clip(temp_env.robot_pos[1], 0.0, float(temp_env.height))
                collided = temp_env._check_collision()
                reached_goal = np.linalg.norm(temp_env.robot_pos - goal_pos) < 1.0
                done = collided or reached_goal
                
            else:  # DRL
                obs = temp_env._get_obs()
                action = agent.select_action(obs, evaluate=True)
                _, _, term, trunc, info = temp_env.step(action)
                done = term or trunc
                reached_goal = info.get("reached_goal", False)
                collided = info.get("collided", False)
                
            trajectory.append(temp_env.robot_pos.copy())
            step_count += 1
            
            dist = np.linalg.norm(temp_env.robot_pos - goal_pos)
            if dist < min_dist_this_run:
                min_dist_this_run = dist
                
        # 挑選最佳種子邏輯
        update_best = False
        if reached_goal:
            if not best_success:
                update_best = True
            else:
                if step_count < best_steps:
                    update_best = True
        else:
            if not best_success:
                if min_dist_this_run < best_min_dist:
                    update_best = True
                    
        if update_best:
            best_seed = seed
            best_success = reached_goal
            best_steps = step_count
            best_min_dist = min_dist_this_run
            best_traj = np.array(trajectory)
            
    temp_env.close()
    return best_seed, best_success, best_steps, best_traj


def record_demo_gif(env, algo_name, agent, start_node, goal_node, save_path, best_seed):
    """
    執行一個單獨回合，並將整個避障規劃過程錄製成動態 GIF 檔案
    """
    # 建立一個擁有 rgb_array 渲染模式的臨時環境
    demo_env = CampusEnv(
        action_space_type=env.action_space_type,
        num_dynamic_obstacles=env.num_dynamic_obstacles,
        render_mode="rgb_array"
    )
    
    state, info = demo_env.reset(seed=best_seed, options={"start_node": start_node, "goal_node": goal_node})
    
    start_pos = demo_env.robot_pos.copy()
    goal_pos = demo_env.goal_pos.copy()
    
    # 初始化基準演算法
    if algo_name == "A*":
        static_path = a_star(demo_env.map_grid, start_node, goal_node)
        static_path_continuous = [np.array(pt) + 0.5 for pt in static_path]
        waypoint_idx = 0
    elif algo_name == "D* Lite":
        dstar = DStarLite(demo_env.map_grid, start_node, goal_node)
        waypoint_idx = 0
    elif algo_name == "DWA":
        dwa = DWA(demo_env.map_grid)
        
    frames = []
    done = False
    step_count = 0
    
    # 擷取初始幀
    frame = demo_env.render()
    if frame is not None:
        frames.append(Image.fromarray(frame))
        
    while not done and step_count < demo_env.max_steps:
        demo_env._update_dynamic_obstacles()
        
        # 選擇動作/移動向量
        if algo_name == "A*":
            if len(static_path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                target = static_path_continuous[min(waypoint_idx, len(static_path_continuous)-1)]
                dist_to_waypoint = np.linalg.norm(target - demo_env.robot_pos)
                if dist_to_waypoint < 0.5 and waypoint_idx < len(static_path_continuous) - 1:
                    waypoint_idx += 1
                    target = static_path_continuous[waypoint_idx]
                move_vec = target - demo_env.robot_pos
                norm = np.linalg.norm(move_vec)
                if norm > 0:
                    move_vec = (move_vec / norm) * 0.8  # 最大步長 0.8
                    
            demo_env.robot_pos = demo_env.robot_pos + move_vec
            demo_env.robot_pos[0] = np.clip(demo_env.robot_pos[0], 0.0, float(demo_env.width))
            demo_env.robot_pos[1] = np.clip(demo_env.robot_pos[1], 0.0, float(demo_env.height))
            collided = demo_env._check_collision()
            reached_goal = np.linalg.norm(demo_env.robot_pos - goal_pos) < 1.0
            done = collided or reached_goal
            
        elif algo_name == "D* Lite":
            local_obstacles = []
            for obs in demo_env.dynamic_obstacles:
                if np.linalg.norm(obs["pos"] - demo_env.robot_pos) < demo_env.radar_max_range:
                    local_obstacles.append(obs["pos"].copy())
            
            curr_grid = (int(demo_env.robot_pos[0]), int(demo_env.robot_pos[1]))
            path = dstar.update_obstacles_and_replan(curr_grid, local_obstacles)
            path_continuous = [np.array(pt) + 0.5 for pt in path]
            
            if len(path_continuous) == 0:
                move_vec = np.array([0.0, 0.0])
            else:
                target = path_continuous[min(1, len(path_continuous)-1)]
                move_vec = target - demo_env.robot_pos
                norm = np.linalg.norm(move_vec)
                if norm > 0:
                    move_vec = (move_vec / norm) * 0.8
                    
            demo_env.robot_pos = demo_env.robot_pos + move_vec
            demo_env.robot_pos[0] = np.clip(demo_env.robot_pos[0], 0.0, float(demo_env.width))
            demo_env.robot_pos[1] = np.clip(demo_env.robot_pos[1], 0.0, float(demo_env.height))
            collided = demo_env._check_collision()
            reached_goal = np.linalg.norm(demo_env.robot_pos - goal_pos) < 1.0
            done = collided or reached_goal
            
        elif algo_name == "DWA":
            move_vec = dwa.plan(demo_env.robot_pos, goal_pos, demo_env.dynamic_obstacles)
            demo_env.robot_pos = demo_env.robot_pos + move_vec
            demo_env.robot_pos[0] = np.clip(demo_env.robot_pos[0], 0.0, float(demo_env.width))
            demo_env.robot_pos[1] = np.clip(demo_env.robot_pos[1], 0.0, float(demo_env.height))
            collided = demo_env._check_collision()
            reached_goal = np.linalg.norm(demo_env.robot_pos - goal_pos) < 1.0
            done = collided or reached_goal
            
        else:  # DRL Agents
            obs = demo_env._get_obs()
            action = agent.select_action(obs, evaluate=True)
            _, _, term, trunc, info = demo_env.step(action)
            done = term or trunc
            
        # 錄製影格
        frame = demo_env.render()
        if frame is not None:
            frames.append(Image.fromarray(frame))
            
        step_count += 1
        
    demo_env.close()
    
    # 儲存為動態 GIF 檔案
    if len(frames) > 0:
        # 複製最後一幀 10 次，使最後的碰撞或抵達畫面停留定格大約 0.6 秒
        for _ in range(10):
            frames.append(frames[-1])
            
        frames[0].save(
            save_path,
            save_all=True,
            append_images=frames[1:],
            duration=120,  # 約 8.3 FPS (放慢播放速度以便觀察細節)
            loop=0
        )
        print(f"錄製 {algo_name} 測試動態圖成功: {save_path} (共 {len(frames)} 幀)")


def evaluate_all(args):
    # 建立評估環境
    print("正在建立評估環境...")
    env_discrete = CampusEnv(action_space_type="discrete", num_dynamic_obstacles=args.num_obstacles)
    env_continuous = CampusEnv(action_space_type="continuous", num_dynamic_obstacles=args.num_obstacles)
    
    state_dim = env_discrete.observation_space.shape[0]
    
    # 載入 DRL 代理人
    agents = {}
    
    # 1. DQN (離散動作)
    dqn_path = os.path.join(args.save_dir, "dqn_model.pt")
    if os.path.exists(dqn_path):
        try:
            dqn_agent = DQNAgent(state_dim=state_dim, action_dim=env_discrete.action_space.n)
            dqn_agent.load(dqn_path)
            agents["DQN"] = (dqn_agent, env_discrete)
        except Exception as e:
            print(f"警告: 無法載入 DQN 模型權重 ({e})，將跳過 DQN 評估與動畫錄製。")
        
    # 2. PPO (連續動作)
    ppo_path = os.path.join(args.save_dir, "ppo_model.pt")
    if os.path.exists(ppo_path):
        try:
            ppo_agent = PPOAgent(state_dim=state_dim, action_dim=env_continuous.action_space.shape[0], continuous=True)
            ppo_agent.load(ppo_path)
            agents["PPO"] = (ppo_agent, env_continuous)
        except Exception as e:
            print(f"警告: 無法載入 PPO 模型權重 ({e})，將跳過 PPO 評估與動畫錄製。")
        
    # 3. SAC (連續動作)
    sac_path = os.path.join(args.save_dir, "sac_model.pt")
    if os.path.exists(sac_path):
        try:
            sac_agent = SACAgent(state_dim=state_dim, action_dim=env_continuous.action_space.shape[0])
            sac_agent.load(sac_path)
            agents["SAC"] = (sac_agent, env_continuous)
        except Exception as e:
            print(f"警告: 無法載入 SAC 模型權重 ({e})，將跳過 SAC 評估與動畫錄製。")
        
    if not agents:
        print("警告: 未在指定目錄找到任何訓練好的模型。僅能進行傳統演算法評估。")
        
    # 定義評估場景列表
    # 固定起點為興大大門，終點隨機選自綜合教學大樓、雲平樓、理學大樓、機械系館
    np.random.seed(args.seed)
    test_tasks = []
    target_landmarks = ["綜合教學大樓", "雲平樓", "理學大樓", "機械系館"]
    
    for _ in range(args.num_runs):
        goal_name = np.random.choice(target_landmarks)
        test_tasks.append({
            "start_name": "興大大門",
            "start_node": NCHU_LANDMARKS["興大大門"],
            "goal_name": goal_name,
            "goal_node": NCHU_LANDMARKS[goal_name]
        })
        
    print(f"已生成 {len(test_tasks)} 個指定目標點配送場景進行評估。")
    
    # 演算法清單
    all_methods = ["A*", "D* Lite", "DWA"] + list(agents.keys())
    results = {method: {"success": 0, "collision": 0, "steps": [], "length": [], "smoothness": []} for method in all_methods}
    
    for i, task in enumerate(test_tasks):
        s_node = task["start_node"]
        g_node = task["goal_node"]
        eval_seed = int(args.seed + i)
        
        # 測試傳統基準
        for method in ["A*", "D* Lite", "DWA"]:
            # 使用離散環境作為傳統算法的運作底層
            success, collision, steps, path_len, smoothness, _ = run_baseline_episode(
                env_discrete, method, s_node, g_node, seed=eval_seed
            )
            results[method]["success"] += 1 if success else 0
            results[method]["collision"] += 1 if collision else 0
            if success:
                results[method]["steps"].append(steps)
                results[method]["length"].append(path_len)
                results[method]["smoothness"].append(smoothness)
                
        # 測試 DRL 代理人
        for method, (agent, env) in agents.items():
            success, collision, steps, path_len, smoothness, _ = run_drl_episode(
                env, agent, s_node, g_node, seed=eval_seed
            )
            results[method]["success"] += 1 if success else 0
            results[method]["collision"] += 1 if collision else 0
            if success:
                results[method]["steps"].append(steps)
                results[method]["length"].append(path_len)
                results[method]["smoothness"].append(smoothness)
                
    # 建議/實際訓練回合數資訊
    episodes_info = {
        "DQN": {"suggested": "4000", "actual": "4000"},
        "PPO": {"suggested": "4000", "actual": "4000"},
        "SAC": {"suggested": "1500", "actual": "1500"},
        "A*": {"suggested": "N/A", "actual": "N/A"},
        "D* Lite": {"suggested": "N/A", "actual": "N/A"},
        "DWA": {"suggested": "N/A", "actual": "N/A"}
    }

    # 彙整指標並列印表格
    summary_data = []
    for method in all_methods:
        stats = results[method]
        success_rate = (stats["success"] / args.num_runs) * 100
        collision_rate = (stats["collision"] / args.num_runs) * 100
        
        avg_steps = np.mean(stats["steps"]) if stats["steps"] else np.nan
        avg_length = np.mean(stats["length"]) if stats["length"] else np.nan
        avg_smooth = np.mean(stats["smoothness"]) if stats["smoothness"] else np.nan
        
        s_ep = episodes_info.get(method, {}).get("suggested", "N/A")
        a_ep = episodes_info.get(method, {}).get("actual", "N/A")
        
        summary_data.append({
            "演算法": method,
            "建議訓練回合數": s_ep,
            "實際訓練回合數": a_ep,
            "評估成功率 (%)": f"{success_rate:.1f}%",
            "評估碰撞率 (%)": f"{collision_rate:.1f}%",
            "平均完成步數": f"{avg_steps:.2f}" if not np.isnan(avg_steps) else "N/A",
            "平均路徑長度 (格)": f"{avg_length:.2f}" if not np.isnan(avg_length) else "N/A",
            "平滑度 (轉向角偏差)": f"{avg_smooth:.3f}" if not np.isnan(avg_smooth) else "N/A"
        })
        
    df = pd.DataFrame(summary_data)
    print("\n" + "="*40 + " 演算法評估對比報告 " + "="*40)
    print(df.to_markdown(index=False))
    print("="*100)
    
    # 保存對比表格至 JSON
    eval_log_path = os.path.join(args.save_dir, "evaluation_report.json")
    with open(eval_log_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)
    print(f"評估報告已存入: {eval_log_path}")
    
    # 分別為綜合教學大樓、雲平樓、理學大樓、機械系館四個任務收集軌跡並錄製動態 GIF 圖
    demo_tasks = [
        {"name": "綜合教學大樓", "suffix": "general", "node": NCHU_LANDMARKS["綜合教學大樓"]},
        {"name": "雲平樓", "suffix": "yunping", "node": NCHU_LANDMARKS["雲平樓"]},
        {"name": "理學大樓", "suffix": "science", "node": NCHU_LANDMARKS["理學大樓"]},
        {"name": "機械系館", "suffix": "mech", "node": NCHU_LANDMARKS["機械系館"]}
    ]
    
    start_node = NCHU_LANDMARKS["興大大門"]
    start_pos = np.array(start_node) + 0.5
    map_grid = env_discrete.map_grid
    
    demo_runs_summary = []
    
    for task in demo_tasks:
        g_name = task["name"]
        g_suffix = task["suffix"]
        g_node = task["node"]
        g_pos = np.array(g_node) + 0.5
        
        print(f"\n開始針對 [興大大門] -> [{g_name}] 尋找最佳 Seed 並錄製動態 GIF...")
        task_trajectories = {}
        
        # 1. 傳統演算法
        for method in ["A*", "D* Lite", "DWA"]:
            best_seed, success, steps, traj = find_best_demo_run(
                env_discrete, method, None, start_node, g_node, args.num_obstacles
            )
            task_trajectories[method] = traj
            
            gif_path = os.path.join(args.save_dir, f"demo_{method.replace('*', '_star').replace(' ', '_').lower()}_to_{g_suffix}_v2.gif")
            record_demo_gif(env_discrete, method, None, start_node, g_node, gif_path, best_seed)
            
            demo_runs_summary.append({
                "目標大樓": g_name,
                "演算法": method,
                "最佳種子 (Seed)": best_seed,
                "是否成功抵達": "成功" if success else "失敗",
                "經過步數": int(steps)
            })
            
        # 2. DRL 代理人
        for method, (agent, env) in agents.items():
            best_seed, success, steps, traj = find_best_demo_run(
                env, method, agent, start_node, g_node, args.num_obstacles
            )
            task_trajectories[method] = traj
            
            gif_path = os.path.join(args.save_dir, f"demo_{method.lower()}_to_{g_suffix}_v2.gif")
            record_demo_gif(env, method, agent, start_node, g_node, gif_path, best_seed)
            
            demo_runs_summary.append({
                "目標大樓": g_name,
                "演算法": method,
                "最佳種子 (Seed)": best_seed,
                "是否成功抵達": "成功" if success else "失敗",
                "經過步數": int(steps)
            })
            
        # 視覺化該任務的軌跡對比圖
        plot_trajectory_comparison(
            map_grid,
            task_trajectories,
            start_pos,
            g_pos,
            save_path=os.path.join(args.save_dir, f"trajectory_comparison_{g_suffix}_v2.png")
        )
        
    # 列印與儲存 Demo 執行結果對比表
    demo_df = pd.DataFrame(demo_runs_summary)
    print("\n" + "="*40 + " Demo 任務最佳 Seed 執行結果對比表 " + "="*40)
    print(demo_df.to_markdown(index=False))
    print("="*100)
    
    demo_log_path = os.path.join(args.save_dir, "demo_runs_report.json")
    with open(demo_log_path, "w", encoding="utf-8") as f:
        json.dump(demo_runs_summary, f, indent=4, ensure_ascii=False)
    print(f"Demo 報告已存入: {demo_log_path}")
    
    env_discrete.close()
    env_continuous.close()
    
    # 自動生成工作區版的 walkthrough.md 報告
    workspace_walkthrough_path = os.path.join(os.path.dirname(args.save_dir) if os.path.dirname(args.save_dir) else ".", "walkthrough.md")
    
    # 計算相對路徑以確保 Markdown 圖片連結在任何 save_dir 下均正確
    walkthrough_dir = os.path.dirname(workspace_walkthrough_path) if os.path.dirname(workspace_walkthrough_path) else "."
    rel_save_dir = os.path.relpath(args.save_dir, walkthrough_dir).replace("\\", "/")
    
    # 複製靜態地圖預覽圖到 save_dir（若不存在）
    src_map_path = os.path.join("models", "nchu_map_updated_v2.png")
    dst_map_path = os.path.join(args.save_dir, "nchu_map_updated_v2.png")
    if os.path.exists(src_map_path) and not os.path.exists(dst_map_path):
        import shutil
        try:
            shutil.copy(src_map_path, dst_map_path)
        except Exception as e:
            print(f"無法複製地圖預覽圖: {e}")
            
    # 建構 Markdown 內容
    md_content = []
    md_content.append("# 專案實作成果報告 (手動執行最新結果)")
    md_content.append(f"\n本報告由 `eval.py` 評估完成後自動生成。目前地圖動態行人設定為 **{args.num_obstacles} 人**，定量評估運行了 **{args.num_runs} 趟**。")
    md_content.append("\n---")
    
    md_content.append("\n## 1. 演算法定量評估對比數據")
    md_content.append("\n以下為對齊隨機 Seed 評估的指標對比，確保所有演算法面對 100% 相同配置的行人與干擾軌跡：\n")
    
    # 寫入評估表格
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
    
    # 地圖預覽
    md_content.append("### 校園地圖預覽")
    md_content.append(f"![NCHU Map](./{rel_save_dir}/nchu_map_updated_v2.png)\n")
    
    demo_tasks_info = [
        {"name": "綜合教學大樓", "suffix": "general"},
        {"name": "雲平樓", "suffix": "yunping"},
        {"name": "理學大樓", "suffix": "science"},
        {"name": "機械系館", "suffix": "mech"}
    ]
    
    methods_list = ["A*", "D* Lite", "DWA", "DQN", "PPO", "SAC"]
    
    for task in demo_tasks_info:
        t_name = task["name"]
        t_suffix = task["suffix"]
        
        md_content.append(f"\n### 📍 {t_name} 配送任務軌跡對比")
        md_content.append(f"![{t_name} 軌跡對比](./{rel_save_dir}/trajectory_comparison_{t_suffix}_v2.png)\n")
        
        md_content.append("\n#### 各演算法動態避障過程：")
        for method in methods_list:
            m_fn = method.replace('*', '_star').replace(' ', '_').lower()
            md_content.append(f"- **{method}**:")
            md_content.append(f"  ![{method} to {t_name}](./{rel_save_dir}/demo_{m_fn}_to_{t_suffix}_v2.gif)")
            
    # 寫入檔案
    with open(workspace_walkthrough_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))
    print(f"\n工作區版 Walkthrough 報告已更新至: {workspace_walkthrough_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="評估與對比 DRL 模型與傳統路徑規劃演算法")
    parser.add_argument("--save_dir", type=str, default="models", help="模型與日誌存放目錄")
    parser.add_argument("--num_obstacles", type=int, default=20, help="地圖上動態行人的數量")
    parser.add_argument("--num_runs", type=int, default=50, help="測試評估的回合數")
    parser.add_argument("--seed", type=int, default=42, help="隨機數種子")
    
    args = parser.parse_args()
    evaluate_all(args)
