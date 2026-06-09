import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from utils.map_generator import generate_nchu_map, MAP_FREE, MAP_ROAD, MAP_BUILDING, MAP_LAKE, NCHU_LANDMARKS

class CampusEnv(gym.Env):
    """
    自訂中興大學 (NCHU) 校園送餐機器人路徑規劃環境。
    支援離散與連續動作空間，並配有動態障礙物與雷達觀測。
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}
    
    def __init__(self, action_space_type="discrete", num_dynamic_obstacles=20, render_mode=None, use_astar_guidance=False, fixed_start_node=None, done_on_collision=True, hierarchical=True):
        super().__init__()
        
        self.action_space_type = action_space_type.lower()
        self.num_dynamic_obstacles = num_dynamic_obstacles
        self.render_mode = render_mode
        self.use_astar_guidance = use_astar_guidance
        self.fixed_start_node = fixed_start_node
        self.done_on_collision = done_on_collision
        self.hierarchical = hierarchical
        self.captured_frames = []
        self.astar_path = []
        
        # 載入 NCHU 地圖
        self.map_grid = generate_nchu_map()
        self.height, self.width = self.map_grid.shape
        
        if self.hierarchical:
            from algorithms.baselines import DWA
            self.low_level_dwa = DWA(self.map_grid)
        
        # 機器人參數
        self.robot_radius = 0.1
        self.max_steps = 300
        self.radar_max_range = 10.0  # 雷達最遠探測距離 (網格單位)
        
        # 定義動作空間
        if self.action_space_type == "discrete":
            # 4 方向移動: 0:北, 1:東, 2:南, 3:西
            self.action_space = spaces.Discrete(4)
            self.discrete_actions = [
                (0.0, -1.0),   # 0: 北
                (1.0, 0.0),    # 1: 東
                (0.0, 1.0),    # 2: 南
                (-1.0, 0.0)    # 3: 西
            ]
        elif self.action_space_type == "continuous":
            # 連接動作空間: [dx, dy] 限制在 [-1.0, 1.0]
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            raise ValueError("action_space_type 必須為 'discrete' 或 'continuous'")
            
        # 定義觀測空間 (狀態空間)
        # 我們將觀測展平為一個 1D 向量：
        # 1. 雷達觀測 (8 方向的障礙物距離, 範圍 [0, 1]) -> 8 維
        # 2. 目標點相對坐標 (dx, dy 歸一化) -> 2 維
        # 2.5 A* 局部引導相對坐標 (僅在 use_astar_guidance 為 True 時有) -> 2 維
        # 3. 局部地圖資訊 (7x7 局部網格，展平) -> 49 維 (0: 空地, 1: 道路, -1: 障礙)
        # 總共 8 + 2 + (2 if use_astar_guidance else 0) + 49 = 59 或 61 維
        self.local_map_size = 7
        extra_dim = 2 if self.use_astar_guidance else 0
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8 + 2 + extra_dim + (self.local_map_size * self.local_map_size),),
            dtype=np.float32
        )
        
        # Pygame 渲染相關
        self.cell_size = 12
        self.screen_width = self.width * self.cell_size
        self.screen_height = self.height * self.cell_size
        self.screen = None
        self.clock = None
        
        # 狀態變數
        self.robot_pos = None
        self.goal_pos = None
        self.dynamic_obstacles = []
        self.current_step = 0
        self.prev_dist_to_goal = 0.0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.prev_action = None
        self.captured_frames = []
        
        # 選擇起點與終點 (支援手動傳入起點與終點網格坐標)
        landmarks = list(NCHU_LANDMARKS.values())
        
        start_node = None
        goal_node = None
        if options is not None:
            start_node = options.get("start_node", None)
            goal_node = options.get("goal_node", None)
            
        if start_node is not None and goal_node is not None:
            self.robot_pos = np.array(start_node, dtype=np.float32) + 0.5
            self.goal_pos = np.array(goal_node, dtype=np.float32) + 0.5
        else:
            if self.fixed_start_node is not None:
                start_node = self.fixed_start_node
                remaining_landmarks = [pos for pos in NCHU_LANDMARKS.values() if not (pos[0] == start_node[0] and pos[1] == start_node[1])]
                goal_idx = self.np_random.choice(len(remaining_landmarks))
                goal_node = remaining_landmarks[goal_idx]
                self.robot_pos = np.array(start_node, dtype=np.float32) + 0.5
                self.goal_pos = np.array(goal_node, dtype=np.float32) + 0.5
            else:
                start_idx, goal_idx = self.np_random.choice(len(landmarks), size=2, replace=False)
                self.robot_pos = np.array(landmarks[start_idx], dtype=np.float32) + 0.5
                self.goal_pos = np.array(landmarks[goal_idx], dtype=np.float32) + 0.5
            
        self.prev_dist_to_goal = np.linalg.norm(self.robot_pos - self.goal_pos)
        
        # 如果使用 A* 引導，計算全域 A* 路徑
        if self.use_astar_guidance:
            from algorithms.baselines import a_star
            start_coord = (int(self.robot_pos[0]), int(self.robot_pos[1]))
            goal_coord = (int(self.goal_pos[0]), int(self.goal_pos[1]))
            self.astar_path = a_star(self.map_grid, start_coord, goal_coord)
        else:
            self.astar_path = []
        
        # 初始化動態障礙物 (行人)
        self.dynamic_obstacles = []
        # 找出所有道路網格，供行人隨機生成
        road_ys, road_xs = np.where(self.map_grid == MAP_ROAD)
        road_indices = list(zip(road_xs, road_ys))
        
        for _ in range(self.num_dynamic_obstacles):
            # 隨機在道路上生成行人，但避開起點與終點周邊
            while True:
                idx = self.np_random.choice(len(road_indices))
                obs_pos = np.array(road_indices[idx], dtype=np.float32) + 0.5
                if (np.linalg.norm(obs_pos - self.robot_pos) > 5.0 and 
                    np.linalg.norm(obs_pos - self.goal_pos) > 3.0):
                    self.dynamic_obstacles.append({
                        "pos": obs_pos,
                        "direction": self.np_random.uniform(0, 2 * np.pi)
                    })
                    break
                    
        # 獲取初始觀測
        obs = self._get_obs()
        info = self._get_info()
        
        if self.render_mode == "human":
            self._render_frame()
            
        return obs, info
        
    def step(self, action):
        self.current_step += 1
        
        if hasattr(self, 'hierarchical') and self.hierarchical:
            return self._hierarchical_step(action)
            
        # 1. 更新動態障礙物位置 (行人行走於道路或其附近)
        self._update_dynamic_obstacles()
        
        # 2. 執行機器人動作
        action = np.clip(action, self.action_space.low, self.action_space.high) if self.action_space_type == "continuous" else action
        
        # 計算動作切換/變化懲罰 (Action-Change Penalty)
        action_change_penalty = 0.0
        if self.prev_action is not None:
            if self.action_space_type == "discrete":
                if action != self.prev_action:
                    action_change_penalty = -0.15
            else: # continuous
                action_change_penalty = -0.05 * np.sum((action - self.prev_action) ** 2)
        
        if self.action_space_type == "discrete":
            dx, dy = self.discrete_actions[action]
            step_len = 1.0  # 離散每步移動步長
            move_vec = np.array([dx, dy]) * step_len
        else: # continuous
            # action: [dx, dy] 限制在 [-1, 1] 間
            move_vec = action * 0.8  # 連續每步最大步長 0.8
            
        # 嘗試移動
        prev_pos = self.robot_pos.copy()
        new_pos = self.robot_pos + move_vec
        
        # 檢查是否超出地圖邊界
        new_pos[0] = np.clip(new_pos[0], 0.0, float(self.width))
        new_pos[1] = np.clip(new_pos[1], 0.0, float(self.height))
        
        # 更新機器人位置
        self.robot_pos = new_pos
        
        # 3. 計算距離、碰撞與目標達成狀態
        dist_to_goal = np.linalg.norm(self.robot_pos - self.goal_pos)
        
        # 區分碰撞類型 (偏離道路 vs 與行人碰撞)
        out_of_road = False
        hit_pedestrian = False
        
        rx, ry = self.robot_pos
        gx, gy = int(rx), int(ry)
        
        if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
            out_of_road = True
        elif self.map_grid[gy, gx] != MAP_ROAD:
            out_of_road = True
            
        if not out_of_road:
            for obs in self.dynamic_obstacles:
                if np.linalg.norm(self.robot_pos - obs["pos"]) < 0.6:
                    hit_pedestrian = True
                    break
                    
        collided = out_of_road or hit_pedestrian
        
        # 是否到達終點 (距離小於 1.0)
        reached_goal = dist_to_goal < 1.0
        
        # 4. 計算獎勵
        reward = 0.0
        
        # (1) 基礎時間步罰分，鼓勵快速送達
        reward += -0.2
        
        # (1.5) 動作切換懲罰
        reward += action_change_penalty
        
        # (2) 距離引導獎勵 (Shaping reward)
        dist_improvement = self.prev_dist_to_goal - dist_to_goal
        reward += dist_improvement * 5.0
        self.prev_dist_to_goal = dist_to_goal
        
        # (3) 碰撞懲罰與結束 (在此設定下，任何非道路區域皆會碰撞並結束)
        if collided:
            if self.done_on_collision:
                reward += -100.0
                terminated = True
            else:
                # 訓練 PPO 時 (done_on_collision = False)
                if out_of_road:
                    reward += -10.0              # 壓到草地中等懲罰
                    terminated = True            # 直接結束 Episode，避免 On-Policy 梯度被密集巨額懲罰沖垮
                elif hit_pedestrian:
                    reward += -100.0             # 撞到行人重罰
                    terminated = True            # 撞到行人直接結束
        elif reached_goal:
            reward += 150.0
            terminated = True
        else:
            terminated = False
            
        # (5) 連續動作下的控制平滑懲罰
        if self.action_space_type == "continuous":
            reward += -0.02 * np.sum(action ** 2)
            
        # 步數超限截斷
        truncated = self.current_step >= self.max_steps
        
        obs = self._get_obs()
        info = self._get_info()
        info["collided"] = collided
        info["reached_goal"] = reached_goal
        
        if self.render_mode == "human":
            self._render_frame()
            
        # 更新前一個動作
        self.prev_action = action.copy() if self.action_space_type == "continuous" else action
            
        return obs, reward, terminated, truncated, info

    def _hierarchical_step(self, action):
        # 1. 將高層動作轉化為局部目標 local_goal (4.0 格距離)
        if self.action_space_type == "discrete":
            dx, dy = self.discrete_actions[action]
            local_goal = self.robot_pos + np.array([dx, dy]) * 4.0
        else: # continuous
            action = np.clip(action, self.action_space.low, self.action_space.high)
            local_goal = self.robot_pos + action * 4.0
            
        local_goal[0] = np.clip(local_goal[0], 0.5, float(self.width) - 0.5)
        local_goal[1] = np.clip(local_goal[1], 0.5, float(self.height) - 0.5)
        
        # 2. 微步避障循環 (最多 5 個微步)
        max_micro_steps = 5
        micro_step = 0
        
        accumulated_reward = 0.0
        terminated = False
        truncated = False
        
        collided = False
        reached_goal = False
        out_of_road = False
        hit_pedestrian = False
        
        # 暫時關閉 render_mode 以避免 render() 再次觸發 _hierarchical_step 內的遞迴或畫面錯亂
        orig_render_mode = self.render_mode
        self.render_mode = None
        
        while micro_step < max_micro_steps and not terminated:
            micro_step += 1
            
            # 呼叫低層 DWA 控制器
            move_vec = self.low_level_dwa.plan(self.robot_pos, local_goal, self.dynamic_obstacles)
            
            # 保存前一個微步位置
            prev_pos = self.robot_pos.copy()
            
            # 物理更新
            self.robot_pos = self.robot_pos + move_vec
            self.robot_pos[0] = np.clip(self.robot_pos[0], 0.0, float(self.width))
            self.robot_pos[1] = np.clip(self.robot_pos[1], 0.0, float(self.height))
            
            # 更新行人
            self._update_dynamic_obstacles()
            
            # 檢查出界/碰撞
            rx, ry = self.robot_pos
            gx, gy = int(rx), int(ry)
            
            out_of_road = False
            hit_pedestrian = False
            
            if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                out_of_road = True
            elif self.map_grid[gy, gx] != MAP_ROAD:
                out_of_road = True
                
            if not out_of_road:
                for obs in self.dynamic_obstacles:
                    if np.linalg.norm(self.robot_pos - obs["pos"]) < 0.6:
                        hit_pedestrian = True
                        break
                        
            collided = out_of_road or hit_pedestrian
            
            # 檢查目標抵達
            dist_to_goal = np.linalg.norm(self.robot_pos - self.goal_pos)
            reached_goal = dist_to_goal < 1.0
            
            # 微步計算獎勵
            step_reward = 0.0
            step_reward += -0.2 # 基礎時間步罰分
            
            # 全局目標的距離引導 (Shaping)
            dist_improvement = self.prev_dist_to_goal - dist_to_goal
            step_reward += dist_improvement * 5.0
            self.prev_dist_to_goal = dist_to_goal
            
            # 碰撞與結束處理
            if collided:
                if self.done_on_collision:
                    step_reward += -100.0
                    terminated = True
                else:
                    if out_of_road:
                        step_reward += -10.0
                        terminated = True
                    elif hit_pedestrian:
                        step_reward += -100.0
                        terminated = True
            elif reached_goal:
                step_reward += 150.0
                terminated = True
                
            accumulated_reward += step_reward
            
            # 若啟用 rgb_array 錄影，在每個微步渲染一幀
            if orig_render_mode == "rgb_array":
                self.render_mode = "rgb_array"
                img = self.render()
                self.render_mode = None
                if img is not None:
                    self.captured_frames.append(img.copy())
            
            # 抵達局部前瞻 Waypoint，提前結束微步循環
            if np.linalg.norm(self.robot_pos - local_goal) < 0.5:
                break
                
        # 還原原本的渲染模式
        self.render_mode = orig_render_mode
        
        # 檢查高層步數超限
        truncated = self.current_step >= self.max_steps
        
        obs = self._get_obs()
        info = self._get_info()
        info["collided"] = collided
        info["reached_goal"] = reached_goal
        
        self.prev_action = action.copy() if self.action_space_type == "continuous" else action
        
        if self.render_mode == "human":
            self._render_frame()
            
        return obs, accumulated_reward, terminated, truncated, info

    def _update_dynamic_obstacles(self):
        """
        更新行人位置：主要在道路網格中以隨機漫步的方式行進
        """
        speed = 0.4
        for obs in self.dynamic_obstacles:
            pos = obs["pos"]
            direction = obs["direction"]
            
            # 隨機偏轉方向 (微小擾動)
            direction += np.random.uniform(-0.5, 0.5)
            
            dx = np.cos(direction) * speed
            dy = np.sin(direction) * speed
            new_pos = pos + np.array([dx, dy])
            
            # 檢查新位置是否在路網內（行人通常只走道路）
            grid_x = int(np.clip(new_pos[0], 0, self.width - 1))
            grid_y = int(np.clip(new_pos[1], 0, self.height - 1))
            
            if self.map_grid[grid_y, grid_x] == MAP_ROAD:
                obs["pos"] = new_pos
                obs["direction"] = direction
            else:
                # 撞牆或偏離道路，則重新隨機旋轉
                obs["direction"] = np.random.uniform(0, 2 * np.pi)

    def _check_collision(self):
        """
        檢查機器人是否偏離道路 (非 MAP_ROAD) 或與動態行人發生碰撞
        """
        rx, ry = self.robot_pos
        
        # 1. 檢查偏離道路 (Gridworld 限制: 除道路外均為障礙物)
        gx = int(rx)
        gy = int(ry)
        
        # 出界檢查
        if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
            return True
            
        # 若不是道路則視為碰撞
        if self.map_grid[gy, gx] != MAP_ROAD:
            return True
                
        # 2. 檢查與動態障礙物 (行人) 的碰撞
        for obs in self.dynamic_obstacles:
            dist = np.linalg.norm(self.robot_pos - obs["pos"])
            if dist < 0.6:  # 避讓行人的安全半徑
                return True
                
        return False

    def _get_cell_type(self, pos):
        """
        獲取座標對應的網格類型
        """
        x = int(np.clip(pos[0], 0, self.width - 1))
        y = int(np.clip(pos[1], 0, self.height - 1))
        return self.map_grid[y, x]

    def _get_obs(self):
        """
        構造扁平的 1D 觀測向量
        """
        # 1. 雷達傳感器 (8 方向雷達)
        radar_distances = []
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        
        for angle in angles:
            dx = np.cos(angle)
            dy = np.sin(angle)
            dist = self.radar_max_range
            
            # 以 0.5 格為步長進行射線投射 (Raycast)
            for step_d in np.arange(0.2, self.radar_max_range, 0.4):
                px = self.robot_pos[0] + dx * step_d
                py = self.robot_pos[1] + dy * step_d
                
                # 邊界檢測
                if px < 0 or px >= self.width or py < 0 or py >= self.height:
                    dist = step_d
                    break
                    
                # 靜態與路邊邊界檢測 (非道路即為障礙)
                gx = int(px)
                gy = int(py)
                if self.map_grid[gy, gx] != MAP_ROAD:
                    dist = step_d
                    break
                    
                # 動態障礙檢測
                hit_dyn = False
                for obs in self.dynamic_obstacles:
                    if np.linalg.norm(np.array([px, py]) - obs["pos"]) < 0.5:
                        dist = step_d
                        hit_dyn = True
                        break
                if hit_dyn:
                    break
                    
            # 歸一化到 [0, 1] 之間
            radar_distances.append(dist / self.radar_max_range)
            
        radar_distances = np.array(radar_distances, dtype=np.float32)
        
        # 2. 目標點相對坐標 (dx, dy) 並進行最大距離歸一化
        max_dist = np.sqrt(self.width**2 + self.height**2)
        rel_pos = (self.goal_pos - self.robot_pos) / max_dist
        rel_pos = np.array(rel_pos, dtype=np.float32)
        
        # 2.5 A* 局部引導相對坐標 (僅在 use_astar_guidance 為 True 時有)
        if self.use_astar_guidance:
            local_goal, _ = self._get_astar_guidance()
            rel_local_goal = (local_goal - self.robot_pos) / max_dist
            rel_local_goal = np.array(rel_local_goal, dtype=np.float32)
        else:
            rel_local_goal = np.array([], dtype=np.float32)
        
        # 3. 局部 7x7 地圖網格
        half_size = self.local_map_size // 2
        local_grid = np.zeros((self.local_map_size, self.local_map_size), dtype=np.float32)
        rx, ry = int(self.robot_pos[0]), int(self.robot_pos[1])
        
        for i in range(self.local_map_size):
            for j in range(self.local_map_size):
                gx = rx - half_size + j
                gy = ry - half_size + i
                
                # 若超出地圖，視為障礙
                if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                    local_grid[i, j] = -1.0
                else:
                    cell = self.map_grid[gy, gx]
                    if cell != MAP_ROAD:
                        local_grid[i, j] = -1.0  # 非道路一律為障礙
                    else:
                        local_grid[i, j] = 1.0   # 道路
                        
        local_grid_flat = local_grid.flatten()
        
        # 拼接為 59 或 61 維向量
        return np.concatenate([radar_distances, rel_pos, rel_local_goal, local_grid_flat])

    def _get_astar_guidance(self):
        if not hasattr(self, 'astar_path') or not self.astar_path:
            return self.goal_pos, np.linalg.norm(self.robot_pos - self.goal_pos)
            
        # 找到離目前機器人位置最近的 A* 路徑點
        min_dist = float('inf')
        closest_idx = 0
        for idx, pt in enumerate(self.astar_path):
            pt_center = np.array(pt, dtype=np.float32) + 0.5
            dist = np.linalg.norm(self.robot_pos - pt_center)
            if dist < min_dist:
                min_dist = dist
                closest_idx = idx
                
        # 選擇前瞻點 (預設往前數 4 步)
        lookahead = 4
        target_idx = min(closest_idx + lookahead, len(self.astar_path) - 1)
        target_pt = np.array(self.astar_path[target_idx], dtype=np.float32) + 0.5
        
        dist_to_target = np.linalg.norm(self.robot_pos - target_pt)
        return target_pt, dist_to_target

    def _get_info(self):
        return {
            "robot_pos": self.robot_pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "dist_to_goal": self.prev_dist_to_goal,
            "step": self.current_step
        }

    def render(self):
        if self.render_mode is None:
            return
            
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
                pygame.display.set_caption("興大送餐機器人 DRL 路徑規劃模擬器")
            else:  # rgb_array
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()
            
        self._render_frame()
        
        if self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def _render_frame(self):
        # 繪製基本地圖
        # 顏色常量 (RGB)
        COLOR_GRASS = (220, 245, 220)
        COLOR_ROAD = (210, 210, 210)
        COLOR_BUILDING = (120, 120, 120)
        COLOR_LAKE = (100, 150, 237)
        COLOR_ROBOT = (220, 50, 50)
        COLOR_GOAL = (255, 200, 0)
        COLOR_PEDESTRIAN = (40, 40, 150)
        COLOR_RADAR = (255, 100, 100)
        COLOR_GRID_LINE = (240, 240, 240)
        
        self.screen.fill(COLOR_GRASS)
        
        # 畫網格和道路
        for y in range(self.height):
            for x in range(self.width):
                rect = pygame.Rect(
                    x * self.cell_size,
                    y * self.cell_size,
                    self.cell_size,
                    self.cell_size
                )
                cell = self.map_grid[y, x]
                if cell == MAP_ROAD:
                    pygame.draw.rect(self.screen, COLOR_ROAD, rect)
                elif cell == MAP_BUILDING:
                    pygame.draw.rect(self.screen, COLOR_BUILDING, rect)
                elif cell == MAP_LAKE:
                    pygame.draw.rect(self.screen, COLOR_LAKE, rect)
                    
                # 繪製輕微的網格線
                pygame.draw.rect(self.screen, COLOR_GRID_LINE, rect, 1)
                
        # 繪製地標名稱標籤 (文字)
        font = pygame.font.SysFont("microsoftjhenghei", 10)
        for name, pos in NCHU_LANDMARKS.items():
            px, py = pos[0] * self.cell_size, pos[1] * self.cell_size
            
            # 依據地名調整標籤偏移，避免重疊
            dx, dy = -10, -12  # 預設偏移
            if name == "化學館":
                dx, dy = -10, 4
            elif name == "水保館":
                dx, dy = -10, 4
            elif name == "森林館":
                dx, dy = -10, -14
            elif name == "應用科技大樓":
                dx, dy = 6, -6
            elif name == "行政大樓":
                dx, dy = -54, -6
            elif name == "電機大樓":
                dx, dy = -10, -14
            elif name == "興創基地":
                dx, dy = -15, -14
            elif name == "雲平樓":
                dx, dy = -10, -14
            elif name == "作物科學大樓":
                dx, dy = -15, -14
            elif name == "溫室區":
                dx, dy = -15, -14
                
            # 白字黑底，確保在任何背景下皆清晰可見
            text_surf = font.render(name, True, (255, 255, 255), (40, 40, 40))
            self.screen.blit(text_surf, (px + dx, py + dy))
            
        # 繪製目標點 (金黃色圓圈 + 外框)
        gx, gy = int(self.goal_pos[0] * self.cell_size), int(self.goal_pos[1] * self.cell_size)
        pygame.draw.circle(self.screen, COLOR_GOAL, (gx, gy), int(self.cell_size * 0.7))
        pygame.draw.circle(self.screen, (0, 0, 0), (gx, gy), int(self.cell_size * 0.7), 1)
        
        # 繪製雷達探測線 (視覺化雷達方向)
        rx, ry = int(self.robot_pos[0] * self.cell_size), int(self.robot_pos[1] * self.cell_size)
        obs = self._get_obs()
        radar_vals = obs[:8]
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        for val, angle in zip(radar_vals, angles):
            d = val * self.radar_max_range * self.cell_size
            tx = rx + int(np.cos(angle) * d)
            ty = ry + int(np.sin(angle) * d)
            pygame.draw.line(self.screen, COLOR_RADAR, (rx, ry), (tx, ty), 1)
            
        # 繪製機器人 (紅色圓圈)
        rr = int(self.robot_radius * self.cell_size)
        pygame.draw.circle(self.screen, COLOR_ROBOT, (rx, ry), rr)
        pygame.draw.circle(self.screen, (0, 0, 0), (rx, ry), rr, 1)
        
        # 繪製動態障礙物 (藍色圓圈)
        for ped in self.dynamic_obstacles:
            px, py = int(ped["pos"][0] * self.cell_size), int(ped["pos"][1] * self.cell_size)
            pygame.draw.circle(self.screen, COLOR_PEDESTRIAN, (px, py), int(self.cell_size * 0.35))
            pygame.draw.circle(self.screen, (255, 255, 255), (px, py), int(self.cell_size * 0.35), 1)
            
        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None

if __name__ == "__main__":
    # 測試環境是否能正常運行
    env = CampusEnv(action_space_type="discrete", num_dynamic_obstacles=5, render_mode="rgb_array")
    obs, info = env.reset()
    print("觀測維度:", obs.shape)
    print("初始觀測片段 (雷達):", obs[:8])
    print("初始觀測片段 (目標相對座標):", obs[8:10])
    
    # 走 10 步離散隨機動作
    for step_i in range(10):
        a = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(a)
        print(f"步數 {step_i+1} - 動作: {a}, 獎勵: {reward:.3f}, 終止: {term}, 截斷: {trunc}")
        if term or trunc:
            break
            
    env.close()
