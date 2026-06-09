import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']  # 正常顯示中文
plt.rcParams['axes.unicode_minus'] = False               # 正常顯示負號
from utils.map_generator import MAP_FREE, MAP_ROAD, MAP_BUILDING, MAP_LAKE, NCHU_LANDMARKS

def plot_training_curves(reward_history_dict, window_size=50, save_path="training_curves.png"):
    """
    繪製並保存多個演算法的訓練累積獎勵曲線 (包含原始曲線與平滑曲線)
    """
    plt.figure(figsize=(10, 6), dpi=150)
    
    # 使用和諧的配色方案
    colors = {
        "DQN": "#1f77b4",   # 藍色
        "PPO": "#2ca02c",   # 綠色
        "SAC": "#9467bd",   # 紫色
    }
    
    for label, rewards in reward_history_dict.items():
        rewards = np.array(rewards)
        if len(rewards) == 0:
            continue
            
        color = colors.get(label.upper(), None)
        
        # 繪製原始半透明曲線
        plt.plot(rewards, alpha=0.15, color=color)
        
        # 繪製滑動平均平滑曲線
        if len(rewards) >= window_size:
            smoothed = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(np.arange(window_size - 1, len(rewards)), smoothed, label=f"{label} (Smooth)", color=color, linewidth=2)
        else:
            plt.plot(rewards, label=label, color=color, linewidth=2)
            
    plt.title("Deep Reinforcement Learning Training Progress", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Cumulative Reward", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"訓練曲線圖已保存至: {save_path}")

def plot_trajectory_comparison(map_grid, trajectories_dict, start_pos, goal_pos, save_path="trajectory_comparison.png"):
    """
    在 Matplotlib 的 NCHU 地圖投影上繪製並對比不同演算法所走出的路徑軌跡
    """
    height, width = map_grid.shape
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    
    # 建立自訂色彩映射
    # 0: 草地 -> 淡綠色, 1: 道路 -> 淡灰色, 2: 建築 -> 深灰色, 3: 湖泊 -> 軟藍色
    map_rgb = np.zeros((height, width, 3))
    map_rgb[map_grid == MAP_FREE] = [0.85, 0.95, 0.85]      # 草地
    map_rgb[map_grid == MAP_ROAD] = [0.82, 0.82, 0.82]      # 道路
    map_rgb[map_grid == MAP_BUILDING] = [0.45, 0.45, 0.45]  # 建築物
    map_rgb[map_grid == MAP_LAKE] = [0.39, 0.58, 0.93]      # 中興湖 (CornflowerBlue)
    
    # 繪製背景地圖 (注意: imshow 預設 origin='upper')
    ax.imshow(map_rgb, origin='upper')
    
    # 繪製地標文字
    for name, pos in NCHU_LANDMARKS.items():
        ax.text(pos[0], pos[1], name, fontsize=9, fontweight="bold", 
                ha="center", va="center", color="#333333",
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))
                
    # 配色與樣式對應表 (供各演算法軌跡使用)
    algo_styles = {
        "A*": {"color": "#ff7f0e", "ls": "-", "marker": None},        # 橘色 實線
        "D* Lite": {"color": "#d62728", "ls": "--", "marker": None},   # 紅色 虛線
        "DWA": {"color": "#bcbd22", "ls": "-.", "marker": None},       # 黃綠 點劃線
        "DQN": {"color": "#1f77b4", "ls": "-", "marker": None},       # 藍色 實線
        "PPO": {"color": "#2ca02c", "ls": "-", "marker": None},       # 綠色 實線
        "SAC": {"color": "#9467bd", "ls": "-", "marker": None}        # 紫色 實線
    }
    
    # 繪製各演算法軌跡
    for name, path in trajectories_dict.items():
        if len(path) == 0:
            continue
        path = np.array(path)
        style = algo_styles.get(name, {"color": "black", "ls": "-", "marker": None})
        
        # 繪製路徑線
        # X 軸對應 Grid 的行 (index 0), Y 軸對應 Grid 的列 (index 1)
        ax.plot(path[:, 0] - 0.5, path[:, 1] - 0.5, label=name, 
                color=style["color"], linestyle=style["ls"], 
                linewidth=2.5, alpha=0.9)
                
    # 標記起點和終點
    # 起點: 藍色三角形
    ax.scatter(start_pos[0] - 0.5, start_pos[1] - 0.5, color="#1e90ff", marker="^", s=180, zorder=5, label="Start")
    # 終點: 金黃色星號
    ax.scatter(goal_pos[0] - 0.5, goal_pos[1] - 0.5, color="#ffd700", marker="*", s=250, edgecolors="black", linewidths=1.2, zorder=5, label="Goal")
    
    # 圖表美化
    ax.set_title("Campus Path Planning Trajectory Comparison (NCHU Map)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5) # 保持 Y 軸倒置（符合矩陣 y 座標從上到下）
    ax.set_xlabel("X (Width)", fontsize=11)
    ax.set_ylabel("Y (Height)", fontsize=11)
    ax.grid(True, which="both", color="#cccccc", linestyle=":", alpha=0.5)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"軌跡對比圖已保存至: {save_path}")

if __name__ == "__main__":
    # 測試畫圖功能
    from utils.map_generator import generate_nchu_map
    grid = generate_nchu_map()
    
    # 假軌跡數據
    trajectories = {
        "A*": [(24, 47), (24, 40), (24, 34), (24, 25), (24, 18), (24, 15)],
        "PPO": [(24, 47), (23.8, 45), (23.9, 40), (24.1, 34), (23.9, 25), (24.2, 18), (24.0, 15)],
        "DWA": [(24, 47), (24.5, 43), (25.1, 38), (24.8, 30), (23.5, 22), (24.0, 15)]
    }
    
    plot_trajectory_comparison(grid, trajectories, start_pos=(24, 47), goal_pos=(24, 15), save_path="test_traj.png")
    
    dummy_rewards = {
        "DQN": np.random.randn(200).cumsum() * 2 - 100,
        "PPO": np.random.randn(200).cumsum() * 3 - 50,
        "SAC": np.random.randn(200).cumsum() * 2.5 - 40
    }
    plot_training_curves(dummy_rewards, window_size=20, save_path="test_curves.png")
