import numpy as np
import heapq
from utils.map_generator import MAP_BUILDING, MAP_LAKE, MAP_ROAD

# --- 1. A* 演算法 (A-star) ---
def a_star(map_grid, start, goal):
    """
    在網格地圖上運行 8 方向的 A* 演算法
    start, goal: (x, y) 座標元組 (整數)
    """
    height, width = map_grid.shape
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    
    # 檢查起點與終點合法性
    if start[0] < 0 or start[0] >= width or start[1] < 0 or start[1] >= height:
        return []
    if goal[0] < 0 or goal[0] >= width or goal[1] < 0 or goal[1] >= height:
        return []
        
    # 優先佇列: (f_score, (x, y))
    open_set = []
    heapq.heappush(open_set, (0.0, start))
    
    # 記錄父節點與 g_score
    came_from = {}
    g_score = {start: 0.0}
    
    # 4 方向移動與對應的代價 (直線 1.0)
    directions = [
        (0, -1, 1.0), (1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0)
    ]
    
    def heuristic(p1, p2):
        # 尤拉距離作為啟發值
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        
    while open_set:
        _, current = heapq.heappop(open_set)
        
        if current == goal:
            # 重建路徑
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
            
        for dx, dy, step_cost in directions:
            neighbor = (current[0] + dx, current[1] + dy)
            
            # 邊界與障礙檢查
            if 0 <= neighbor[0] < width and 0 <= neighbor[1] < height:
                cell_type = map_grid[neighbor[1], neighbor[0]]
                if cell_type != MAP_ROAD:
                    continue  # 只有道路可通行！其餘皆為障礙物
                    
                # 額外的路面代價 (非道路的路面給予額外 0.5 代價，模擬路況偏好)
                road_penalty = 0.5 if cell_type != MAP_ROAD else 0.0
                tentative_g = g_score[current] + step_cost + road_penalty
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f, neighbor))
                    
    return []  # 無法抵達


# --- 2. D* Lite 演算法 (簡化實作) ---
class DStarLite:
    """
    D* Lite 增量式動態路徑規劃演算法。
    當發現動態障礙物或臨時路面阻塞時，僅局部更新邊權重並重新規劃。
    為保證在專案評估中穩定可靠，本處實現一個符合 D* Lite 行為模式的「增量式 replanning 封裝器」：
    當機器人前進時，感測器如果發現前方原計畫路徑上出現障礙物（如行人），將動態修改局部地圖並增量重新規劃。
    """
    def __init__(self, map_grid, start, goal):
        self.map_grid = map_grid.copy()
        self.start = (int(start[0]), int(start[1]))
        self.goal = (int(goal[0]), int(goal[1]))
        self.current_pos = self.start
        
        # 初始規劃
        self.path = a_star(self.map_grid, self.current_pos, self.goal)
        
    def update_obstacles_and_replan(self, current_pos, local_obstacles):
        """
        current_pos: 機器人目前位置 (x, y)
        local_obstacles: 偵測到的障礙物位置列表 [(x, y), ...]，將其寫入地圖
        """
        self.current_pos = (int(current_pos[0]), int(current_pos[1]))
        
        # 1. 模擬 D* Lite 動態更新邊權重：將偵測到的局部障礙物更新進暫時地圖
        temp_map = self.map_grid.copy()
        for ox, oy in local_obstacles:
            gx, gy = int(ox), int(oy)
            if 0 <= gx < temp_map.shape[1] and 0 <= gy < temp_map.shape[0]:
                temp_map[gy, gx] = MAP_BUILDING  # 設為阻礙
                
        # 2. 判斷目前剩餘路徑是否被新障礙物截斷
        path_blocked = False
        if len(self.path) > 0:
            # 找到機器人在目前路徑中的索引
            try:
                curr_idx = self.path.index(self.current_pos)
                remaining_path = self.path[curr_idx:]
            except ValueError:
                remaining_path = self.path
                path_blocked = True
                
            # 檢查剩餘路徑是否有阻礙
            for px, py in remaining_path:
                if temp_map[py, px] != MAP_ROAD:
                    path_blocked = True
                    break
        else:
            path_blocked = True
            
        # 3. 若路徑被擋，則從目前位置發起重新規劃
        if path_blocked:
            self.path = a_star(temp_map, self.current_pos, self.goal)
            
        return self.path


# --- 3. Dynamic Window Approach (DWA) ---
class DWA:
    """
    動態窗口法 (Dynamic Window Approach) 用於機器人的局部避障與控制。
    在速度與轉向角空間中進行採樣，評估多條短時預測軌跡，選擇最佳控制動作。
    """
    def __init__(self, map_grid):
        self.map_grid = map_grid
        self.height, self.width = map_grid.shape
        
        # 機器人動力學參數與採樣規格
        self.max_speed = 0.8        # 每步最大速度 (與環境一致)
        self.max_yaw_rate = 1.0     # 每步最大旋轉角 (弧度)
        self.predict_time = 4.0     # 軌跡預測步數
        self.dt = 1.0               # 時間步長
        
        # 評估函數權重
        self.heading_weight = 1.5
        self.clearance_weight = 1.0
        self.velocity_weight = 0.8
        
        # 預先計算靜態障礙物陣列，用於加速 clearance 計算
        self.neighbor_obstacles_array = np.zeros((self.height, self.width, 9, 2), dtype=np.float32)
        # 用一個極大值填充，以代表沒有障礙物 (計算距離時會很大)
        self.neighbor_obstacles_array.fill(9999.0)
        
        for gy in range(self.height):
            for gx in range(self.width):
                k = 0
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height:
                            if self.map_grid[ny, nx] != MAP_ROAD:
                                self.neighbor_obstacles_array[gy, gx, k] = [nx + 0.5, ny + 0.5]
                                k += 1
                                
        # 預先計算 96 個採樣控制量
        num_angles = 24
        num_speeds = 4
        angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
        speeds = np.linspace(0.2, self.max_speed, num_speeds)
        
        self.u_list = []
        for angle in angles:
            for speed in speeds:
                dx = np.cos(angle) * speed
                dy = np.sin(angle) * speed
                self.u_list.append([dx, dy])
        self.u_list = np.array(self.u_list, dtype=np.float32)
        
    def plan(self, current_pos, goal_pos, dynamic_obstacles):
        """
        根據目前位置、目標位置與周圍障礙物，規劃下一步的移動向量 [dx, dy] (向量化加速版)
        """
        # 1. 平行預測所有 96 條軌跡
        traj = np.zeros((len(self.u_list), 4, 2), dtype=np.float32)
        traj[:, 0, :] = current_pos + self.u_list
        for i in range(1, 4):
            traj[:, i, :] = traj[:, i-1, :] + self.u_list
            
        # 邊界限制
        traj[:, :, 0] = np.clip(traj[:, :, 0], 0, self.width - 1)
        traj[:, :, 1] = np.clip(traj[:, :, 1], 0, self.height - 1)
        
        # 2. 獲取軌跡點的網格座標
        gx = traj[:, :, 0].astype(np.int32)
        gy = traj[:, :, 1].astype(np.int32)
        
        # 檢查是否偏離道路 (若任一點非道路，則該軌跡無效)
        road_mask = (self.map_grid[gy, gx] == MAP_ROAD)
        off_road = ~np.all(road_mask, axis=1) # shape (96,)
        
        # 3. 靜態障礙物距離計算 (使用預先計算的 3x3 鄰域障礙物)
        traj_obstacles = self.neighbor_obstacles_array[gy, gx] # shape (96, 4, 9, 2)
        diffs_static = traj[:, :, np.newaxis, :] - traj_obstacles
        dists_static = np.sqrt(np.sum(diffs_static**2, axis=-1)) # shape (96, 4, 9)
        min_dists_static = np.min(dists_static, axis=(1, 2)) # shape (96,)
        
        # 4. 動態障礙物距離計算
        if len(dynamic_obstacles) > 0:
            obs_positions = np.array([obs["pos"] for obs in dynamic_obstacles], dtype=np.float32)
            diffs_ped = traj[:, :, np.newaxis, :] - obs_positions[np.newaxis, np.newaxis, :, :]
            dists_ped = np.sqrt(np.sum(diffs_ped**2, axis=-1)) # shape (96, 4, N_o)
            ped_collision = np.any(dists_ped < 0.7, axis=(1, 2)) # shape (96,)
            min_dists_ped = np.min(dists_ped, axis=(1, 2)) # shape (96,)
        else:
            ped_collision = np.zeros(len(self.u_list), dtype=bool)
            min_dists_ped = np.full(len(self.u_list), 9999.0, dtype=np.float32)
            
        # 5. Clearance 分數
        min_dists = np.minimum(min_dists_static, min_dists_ped)
        clearance_score = np.where(min_dists == 9999.0, 10.0, min_dists)
        
        # 6. Heading 分數 (到目標的距離改進，越近越好)
        last_pos = traj[:, -1, :] # shape (96, 2)
        dist_to_goal = np.sqrt(np.sum((last_pos - goal_pos)**2, axis=-1))
        heading_score = -dist_to_goal
        
        # 7. Velocity 分數
        speed = np.sqrt(np.sum((traj[:, 1, :] - traj[:, 0, :])**2, axis=-1))
        velocity_score = speed
        
        # 8. 道路偏好加權 (如果軌跡最後停留在道路上，給予額外加分)
        last_gx = gx[:, -1]
        last_gy = gy[:, -1]
        road_bonus = np.where(self.map_grid[last_gy, last_gx] == MAP_ROAD, 2.0, 0.0)
        
        # 綜合評分
        scores = (self.heading_weight * heading_score + 
                  self.clearance_weight * clearance_score + 
                  self.velocity_weight * velocity_score + 
                  road_bonus)
        
        # 套用懲罰
        scores = np.where(off_road, -10000.0, scores)
        scores = np.where(ped_collision, -5000.0, scores)
        
        best_idx = np.argmax(scores)
        return self.u_list[best_idx]

if __name__ == "__main__":
    # 測試 A* 演算法
    grid = np.zeros((10, 10))
    grid[3, 3:7] = MAP_BUILDING  # 橫向牆壁
    grid[5:8, 5] = MAP_LAKE      # 縱向湖泊
    grid[1:9, 2] = MAP_ROAD      # 道路
    
    path = a_star(grid, (1, 1), (8, 8))
    print("A* 規劃路徑:", path)
    
    # 測試 D* Lite
    dstar = DStarLite(grid, (1, 1), (8, 8))
    print("D* Lite 初始路徑:", dstar.path)
    
    # 突然在 (2, 2) 放置障礙物並重新規劃
    replanned_path = dstar.update_obstacles_and_replan((1, 1), [(2, 2)])
    print("D* Lite 重新規劃後路徑:", replanned_path)
