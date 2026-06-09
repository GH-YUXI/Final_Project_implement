import numpy as np

# 地圖單元格類型定義
MAP_FREE = 0      # 一般地面/草地 (完全不可通行，屬於障礙物)
MAP_ROAD = 1      # 道路/可行走區域 (唯一可通行區域)
MAP_BUILDING = 2  # 建築物 (完全不可通行)
MAP_LAKE = 3      # 中興湖/水域 (完全不可通行)

# 國立中興大學 (NCHU) 正確地標座標定義 (X, Y) 均在 50x50 網格中
# 校門在最上方，中興路南北貫穿
NCHU_LANDMARKS = {
    "興大大門": (22, 2),
    "理學大樓": (38, 26),        # 往東微調，留出空間給化學館
    "應用科技大樓": (24, 14),
    "行政大樓": (21, 14),
    "圖書館": (21, 38),
    "惠蓀堂": (24, 5),
    "社管大樓": (10, 26),
    "綜合教學大樓": (10, 14),
    "人文大樓": (10, 5),
    # --- 新增地標 ---
    "興創基地": (28, 26),
    "化學館": (33, 26),
    "機械系館": (36, 38),
    "創新育成中心": (40, 38),
    "萬年樓": (9, 10),
    "電機大樓": (30, 11),
    "森林館": (41, 12),          # 移到理學大樓上方
    "水保館": (41, 16),          # 移到理學大樓上方
    "雲平樓": (6, 38),
    "作物科學大樓": (28, 30),
    "溫室區": (28, 38)
}

def generate_nchu_map(width=50, height=50):
    """
    生成與實體中興大學地圖佈局高度一致的 50x50 網格地圖
    校門位於最上方，中興路縱向貫穿校園
    """
    # 初始化全地圖為一般草地
    grid = np.full((height, width), MAP_FREE, dtype=np.int32)
    
    # --- 1. 放置建築物 (MAP_BUILDING) ---
    # 人文大樓 (左上)
    grid[3:8, 3:10] = MAP_BUILDING
    # 萬年樓 (左中上)
    grid[9:11, 3:8] = MAP_BUILDING
    # 綜合教學大樓 (左中下)
    grid[12:18, 3:10] = MAP_BUILDING
    # 社管大樓 (左下)
    grid[23:30, 3:10] = MAP_BUILDING
    # 雲平樓 (左下偏下，社管大樓下方)
    grid[35:42, 3:9] = MAP_BUILDING
    
    # 行政大樓 (中上偏左，中興湖上方)
    grid[11:18, 12:20] = MAP_BUILDING
    # 圖書館 (中下偏左，中興湖下方)
    grid[35:42, 12:20] = MAP_BUILDING
    
    # 惠蓀堂 (右上偏左，校門旁)
    grid[3:8, 25:31] = MAP_BUILDING
    # 電機大樓 (右上偏右上方)
    grid[11:13, 26:30] = MAP_BUILDING
    # 應用科技大樓 (右上偏右下方)
    grid[14:18, 25:30] = MAP_BUILDING
    
    # 資訊科學大樓 (右中偏左)
    grid[11:18, 34:41] = MAP_BUILDING
    
    # 興創基地 (中中偏右)
    grid[23:25, 27:30] = MAP_BUILDING
    # 作物科學大樓 (興創基地下方)
    grid[27:30, 27:30] = MAP_BUILDING
    # 溫室區 (作物科學大樓下方，通道南側)
    grid[35:42, 27:30] = MAP_BUILDING
    
    # 森林館 (右上偏右，理學大樓上方)
    grid[11:13, 37:41] = MAP_BUILDING
    # 水保館 / 水保二館 (右上偏右，理學大樓上方)
    grid[15:18, 37:41] = MAP_BUILDING
    
    # 化學館 (右中偏右，大樓本體)
    grid[23:30, 33:36] = MAP_BUILDING
    # 理學大樓 (右中偏右，大樓本體)
    grid[23:30, 37:41] = MAP_BUILDING
    
    # 機械系館 (右下偏左，通道北側)
    grid[35:37, 34:38] = MAP_BUILDING
    # 創新育成中心 (右下偏右，通道北側)
    grid[35:37, 39:41] = MAP_BUILDING
    # 機械二館 / 生機大樓 (右下偏左，通道南側)
    grid[39:42, 34:38] = MAP_BUILDING
    # 混凝土技術中心 / 生物產業機電館 (右下偏右，通道南側)
    grid[39:42, 39:41] = MAP_BUILDING
    
    # --- 2. 放置中興湖 (MAP_LAKE) ---
    # 中興湖 (Chung Hsing Lake) - 位於中央偏左 (X=16, Y=26 周邊)
    x0, y0 = 16, 26
    a, b = 5, 4
    for y in range(height):
        for x in range(width):
            if ((x - x0) / a) ** 2 + ((y - y0) / b) ** 2 <= 1:
                grid[y, x] = MAP_LAKE
                
    # --- 3. 鋪設校園路網 (MAP_ROAD) ---
    # 3.1 縱向主要幹道
    # 中興路 (大門直下大道，寬度 2 格)
    grid[2:48, 22:24] = MAP_ROAD
    # 中興西路 (左側縱向大道)
    grid[2:48, 10:12] = MAP_ROAD
    # 中興東路 (右側縱向路，連接惠蓀堂與理學大樓西側)
    grid[2:48, 31:33] = MAP_ROAD
    # 椰林路 (最右側外環路)
    grid[2:48, 42:44] = MAP_ROAD
    
    # 3.2 橫向主要幹道
    # 大學北路 (最上方橫向路)
    grid[8:10, 2:48] = MAP_ROAD
    # 大學路 (中上方橫向路)
    grid[20:22, 2:48] = MAP_ROAD
    # 大學南路 (中下方橫向路，穿過中興湖南側)
    grid[32:34, 2:48] = MAP_ROAD
    # 大學南一路 (最下方橫向外環路)
    grid[44:46, 2:48] = MAP_ROAD
    
    # 3.3 橫向建築物聯絡道路
    # 人文大樓與惠蓀堂通道 (Y=5)
    grid[5:6, 2:44] = MAP_ROAD
    # 綜合教學大樓、行政大樓與應科大樓、資訊大樓通道 (Y=14)
    grid[14:15, 2:44] = MAP_ROAD
    # 社管大樓與中興西路通道 (Y=26, 左段)
    grid[26:27, 2:12] = MAP_ROAD
    # 中興路、興創基地與理學大樓通道 (Y=26, 右段)
    grid[26:27, 22:44] = MAP_ROAD
    # 圖書館與機械系館、育成中心通道 (Y=38)
    grid[38:39, 2:44] = MAP_ROAD
    
    # 3.4 環中興湖小徑
    for y in range(height):
        for x in range(width):
            d = ((x - x0) / (a + 1.2)) ** 2 + ((y - y0) / (b + 1.2)) ** 2
            d_inner = ((x - x0) / a) ** 2 + ((y - y0) / b) ** 2
            if d <= 1 and d_inner > 1:
                if grid[y, x] == MAP_FREE:
                    grid[y, x] = MAP_ROAD
                    
    # 確保所有地標的座標點必定是可通行的 MAP_ROAD
    for name, (x, y) in NCHU_LANDMARKS.items():
        grid[y, x] = MAP_ROAD
        
    return grid

def get_random_delivery_task():
    """
    隨機選取兩個不同的地標作為送餐的起點與終點
    """
    keys = list(NCHU_LANDMARKS.keys())
    start_idx, goal_idx = np.random.choice(len(keys), size=2, replace=False)
    start_name, goal_name = keys[start_idx], keys[goal_idx]
    return start_name, NCHU_LANDMARKS[start_name], goal_name, NCHU_LANDMARKS[goal_name]

if __name__ == "__main__":
    grid = generate_nchu_map()
    print("地圖大小:", grid.shape)
    print("草地(障礙)格數:", np.sum(grid == MAP_FREE))
    print("道路(通行)格數:", np.sum(grid == MAP_ROAD))
    print("建築格數:", np.sum(grid == MAP_BUILDING))
    print("湖泊格數:", np.sum(grid == MAP_LAKE))
    
    s_name, s_pos, g_name, g_pos = get_random_delivery_task()
    print(f"隨機任務: 從 [{s_name}]({s_pos}) 送餐到 [{g_name}]({g_pos})")
