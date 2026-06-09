# 專案實作成果報告 (Walkthrough) — 完整對照組與全域引導融合實驗

本專案已完成兩組高難度避障與路徑規劃實驗的評估，在模擬地圖中將動態行人設定為 **20 人**，並以學術級的**「完全公平對照組」**（評估時所有演算法經受的行人初始分佈與行走軌跡 100% 相同且同步對齊，並且起點與終點完全對齊一致）進行定量分析。

---

## 模擬地圖設計與繞行拓撲
- **字型與標籤修復**：Pygame 指定小寫註冊的系統字型 `'microsoftjhenghei'`，Matplotlib 設定 `'Microsoft JhengHei'` 字型，地標名稱採用「白字黑底」高對比標牌，在任何地圖背景下皆能 100% 正常顯示。
- **中興湖斷路繞行**：中央 Y=26 通道被完全截斷，機器人與演算法必須沿著中興湖的外圍環湖小徑進行繞行。
- **20人動態行人**：行人數量調整為 20 人，大幅提高了動態避障與狹窄通道交會的難度。
- **動作切換懲罰 (Action-Change Penalty)**：在環境底層加入了平滑動作機制，離散動作若前後兩步方向不同，則額外給予 `-0.15` 懲罰；連續動作則懲罰兩步動作向量的差值平方，強迫代理人減少無效抖動，使軌跡更加平滑。

![更新後的中興大學地圖](./models/nchu_map_updated_v2.png)

---

# 📊 實驗組 1：基礎演算法評估 (無全域引導)

此實驗組測試了基礎規劃演算法與在沒有全域路網引導下直接進行無約束探索的 DRL 模型。

> [!IMPORTANT]
> **對齊與修復**：在本輪評估中，實驗組 1 同步採用了全新的 Gymnasium `options` 機制對齊重置時的起點與終點，並且修正了行人生成在起點頭上的 bug，生成了最客觀公正的無全域引導 baseline 對照數據。

## 1. 演算法定量評估對比數據（50趟完全公平對照組）

| 演算法 | 建議訓練回合數 | 實際訓練回合數 | 評估成功率 (%) | 評估碰撞率 (%) | 平均完成步數 | 平均路徑長度 (格) | 平滑度 (轉向角偏差) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A\*** | N/A | N/A | **40.0%** | 60.0% | 52.30 | 41.84 | 0.230 |
| **D\* Lite** | N/A | N/A | 0.0% | 84.0% | N/A | N/A | N/A |
| **DWA** | N/A | N/A | **52.0%** | **2.0%** | 55.96 | 36.59 | 0.290 |
| **DQN** | 4000 | 4000 | **46.0%** | 34.0% | 155.57 | 155.57 | 1.964 |
| **PPO** | 4000 | 4000 | 0.0% | 100.0% | N/A | N/A | N/A |
| **SAC** | 1500 | 1500 | 0.0% | 82.0% | N/A | N/A | N/A |

## 2. Demo 任務最佳 Seed 執行結果對比表

| 目標大樓 | 演算法 | 最佳種子 (Seed) | 是否成功抵達 | 經過步數 | 軌跡狀態說明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **綜合教學大樓** | A* | 1 | **成功** | 29 | 成功繞過大門上方行人，順利直達目標點 |
| | D* Lite | 4 | 失敗 | 287 | 重新規劃不及，與行人在轉角碰撞 |
| | DWA | 2 | **成功** | 28 | 展現極快且平滑之避障路徑 |
| | DQN | 15 | **成功** | **34** | **DQN 成功完成繞行避障，展現極佳離散動作探索** |
| | PPO | 1 | 失敗 | 2 | 出發即碰撞大門外側道路邊界 |
| | SAC | 28 | 失敗 | 56 | 轉向偏離道路，於溫室區旁道路邊界碰撞 |
| **雲平樓** | A* | 1 | **成功** | 63 | 環湖下行，成功完成中長距離配送 |
| | D* Lite | 12 | 失敗 | 59 | 避讓不及，於下方路段與行人碰撞 |
| | DWA | 19 | **成功** | 61 | DWA 順利環湖繞行，完美抵達 |
| | DQN | 27 | **成功** | **108** | **DQN 成功完成長距離繞湖避障並抵達雲平樓** |
| | PPO | 1 | 失敗 | 2 | 出發即撞路邊 |
| | SAC | 3 | 失敗 | 96 | 穿過社管大樓時偏出路網碰撞 |
| **理學大樓** | A* | 3 | **成功** | 49 | 沿著理學大樓上方小路，順利直達 |
| | D* Lite | 27 | 失敗 | 106 | 在理學大樓下方窄路被多個行人碰撞 |
| | DWA | 6 | **成功** | 59 | 展現高安全性避讓，直達目標點 |
| | DQN | 23 | **成功** | **42** | **DQN 成功以 42 步快速抵達理學大樓** |
| | PPO | 1 | 失敗 | 2 | 起步隨即撞牆 |
| | SAC | 2 | 失敗 | 255 | 行進途中偏出小徑，超限截斷 |
| **機械系館** | A* | 10 | **成功** | 61 | 沿右側繞湖直下，完成中長距離配送 |
| | D* Lite | 22 | 失敗 | 300 | 機械系館路口狹窄處避讓受阻碰撞 |
| | DWA | 3 | **成功** | 58 | 保持極佳平滑度與速度，完成配送 |
| | DQN | 3 | **成功** | **58** | **DQN 成功環湖向下穿行，順利抵達目的地** |
| | PPO | 1 | 失敗 | 2 | 出發即撞路邊 |
| | SAC | 17 | 失敗 | 231 | 下行轉角時偏出路網碰撞 |

## 3. 軌跡對比與動態 GIF 演示 (實驗組 1)

### 📍 綜合教學大樓
![綜合教學大樓配送軌跡比較](./models/trajectory_comparison_general_v2.png)

````carousel
![A* to General](./models/demo_a_star_to_general_v2.gif)
<!-- slide -->
![D* Lite to General](./models/demo_d_star_lite_to_general_v2.gif)
<!-- slide -->
![DWA to General](./models/demo_dwa_to_general_v2.gif)
<!-- slide -->
![DQN to General](./models/demo_dqn_to_general_v2.gif)
<!-- slide -->
![PPO to General](./models/demo_ppo_to_general_v2.gif)
<!-- slide -->
![SAC to General](./models/demo_sac_to_general_v2.gif)
````

### 📍 雲平樓
![雲平樓配送軌跡比較](./models/trajectory_comparison_yunping_v2.png)

````carousel
![A* to Yunping](./models/demo_a_star_to_yunping_v2.gif)
<!-- slide -->
![D* Lite to Yunping](./models/demo_d_star_lite_to_yunping_v2.gif)
<!-- slide -->
![DWA to Yunping](./models/demo_dwa_to_yunping_v2.gif)
<!-- slide -->
![DQN to Yunping](./models/demo_dqn_to_yunping_v2.gif)
<!-- slide -->
![PPO to Yunping](./models/demo_ppo_to_yunping_v2.gif)
<!-- slide -->
![SAC to Yunping](./models/demo_sac_to_yunping_v2.gif)
````

---

# 🚀 實驗組 2：A* 全域引導融合局部避障與 Safe RL

本報告由 `eval_exp2.py` 自動生成。本實驗探討以 **A* 演算法作為全域路網引導**，融合局部避障/控制演算法的效果。動態行人設定為 **20 人**，定量評估運行了 **50 趟**。

---

## 1. 演算法定量評估對比數據

以下為對齊隨機 Seed 評估的指標對比，確保所有演算法面對 100% 相同配置的行人與干擾軌跡：

| 演算法 | 建議訓練回合數 | 實際訓練回合數 | 評估成功率 (%) | 評估碰撞率 (%) | 平均完成步數 | 平均路徑長度 (格) | 平滑度 (轉向角偏差) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A*** | N/A | N/A | 46.0% | 54.0% | 50.83 | 40.66 | 0.417 |
| **A* + DWA** | N/A | N/A | 100.0% | 0.0% | 53.90 | 38.00 | 0.225 |
| **A* + DQN** | 4000 | 4000 | 52.0% | 48.0% | 37.19 | 77.67 | 1.483 |
| **A* + Double DQN** | 4000 | 4000 | 60.0% | 40.0% | 22.00 | 53.58 | 1.083 |
| **A* + PPO** | 4000 | 10000 | 0.0% | 94.0% | N/A | N/A | N/A |
| **A* + PPO-Lagrangian + Safety** | 4000 | 10000 | 0.0% | 94.0% | N/A | N/A | N/A |

---

## 2. Demo 任務最佳 Seed 執行結果對比表

系統在 1 至 30 種子中進行搜尋，挑選出最優（成功且步數最少；或最接近目標）的軌跡進行展示：

| 目標大樓 | 演算法 | 最佳種子 (Seed) | 是否成功抵達 | 經過步數 |
| :--- | :--- | :---: | :---: | :---: |
| **綜合教學大樓** | A* | 1 | 成功 | 29 |
| **綜合教學大樓** | A* + DWA | 1 | 成功 | 27 |
| **綜合教學大樓** | A* + DQN | 21 | 成功 | 8 |
| **綜合教學大樓** | A* + Double DQN | 9 | 成功 | 10 |
| **綜合教學大樓** | A* + PPO | 18 | 失敗 | 13 |
| **綜合教學大樓** | A* + PPO-Lagrangian + Safety | 6 | 失敗 | 10 |
| **雲平樓** | A* | 3 | 成功 | 63 |
| **雲平樓** | A* + DWA | 15 | 成功 | 63 |
| **雲平樓** | A* + DQN | 11 | 成功 | 20 |
| **雲平樓** | A* + Double DQN | 12 | 成功 | 21 |
| **雲平樓** | A* + PPO | 6 | 失敗 | 4 |
| **雲平樓** | A* + PPO-Lagrangian + Safety | 6 | 失敗 | 133 |
| **理學大樓** | A* | 3 | 成功 | 49 |
| **理學大樓** | A* + DWA | 3 | 成功 | 49 |
| **理學大樓** | A* + DQN | 8 | 成功 | 13 |
| **理學大樓** | A* + Double DQN | 2 | 成功 | 13 |
| **理學大樓** | A* + PPO | 4 | 失敗 | 71 |
| **理學大樓** | A* + PPO-Lagrangian + Safety | 22 | 失敗 | 29 |
| **機械系館** | A* | 7 | 成功 | 61 |
| **機械系館** | A* + DWA | 24 | 成功 | 58 |
| **機械系館** | A* + DQN | 24 | 成功 | 17 |
| **機械系館** | A* + Double DQN | 1 | 成功 | 17 |
| **機械系館** | A* + PPO | 3 | 失敗 | 300 |
| **機械系館** | A* + PPO-Lagrangian + Safety | 11 | 失敗 | 148 |

---

## 3. 配送任務動態圖演示 (可直接於 Markdown 預覽器查看)

所有 GIF 圖與軌跡圖已輸出至 `experiments/exp2_new/` 資料夾中。

### 校園地圖預覽
![NCHU Map](./experiments/exp2_new/nchu_map_updated_v2.png)


### 📍 綜合教學大樓 配送任務軌跡對比
![綜合教學大樓 軌跡對比](./experiments/exp2_new/trajectory_comparison_general_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 綜合教學大樓](./experiments/exp2_new/demo_a_star_to_general_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 綜合教學大樓](./experiments/exp2_new/demo_a_star___dwa_to_general_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 綜合教學大樓](./experiments/exp2_new/demo_a_star___dqn_to_general_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 綜合教學大樓](./experiments/exp2_new/demo_a_star___double_dqn_to_general_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 綜合教學大樓](./experiments/exp2_new/demo_a_star___ppo_to_general_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 綜合教學大樓](./experiments/exp2_new/demo_a_star___ppo_lagrangian___safety_to_general_v2.gif)

### 📍 雲平樓 配送任務軌跡對比
![雲平樓 軌跡對比](./experiments/exp2_new/trajectory_comparison_yunping_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 雲平樓](./experiments/exp2_new/demo_a_star_to_yunping_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 雲平樓](./experiments/exp2_new/demo_a_star___dwa_to_yunping_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 雲平樓](./experiments/exp2_new/demo_a_star___dqn_to_yunping_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 雲平樓](./experiments/exp2_new/demo_a_star___double_dqn_to_yunping_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 雲平樓](./experiments/exp2_new/demo_a_star___ppo_to_yunping_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 雲平樓](./experiments/exp2_new/demo_a_star___ppo_lagrangian___safety_to_yunping_v2.gif)

### 📍 理學大樓 配送任務軌跡對比
![理學大樓 軌跡對比](./experiments/exp2_new/trajectory_comparison_science_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 理學大樓](./experiments/exp2_new/demo_a_star_to_science_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 理學大樓](./experiments/exp2_new/demo_a_star___dwa_to_science_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 理學大樓](./experiments/exp2_new/demo_a_star___dqn_to_science_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 理學大樓](./experiments/exp2_new/demo_a_star___double_dqn_to_science_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 理學大樓](./experiments/exp2_new/demo_a_star___ppo_to_science_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 理學大樓](./experiments/exp2_new/demo_a_star___ppo_lagrangian___safety_to_science_v2.gif)

### 📍 機械系館 配送任務軌跡對比
![機械系館 軌跡對比](./experiments/exp2_new/trajectory_comparison_mech_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 機械系館](./experiments/exp2_new/demo_a_star_to_mech_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 機械系館](./experiments/exp2_new/demo_a_star___dwa_to_mech_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 機械系館](./experiments/exp2_new/demo_a_star___dqn_to_mech_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 機械系館](./experiments/exp2_new/demo_a_star___double_dqn_to_mech_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 機械系館](./experiments/exp2_new/demo_a_star___ppo_to_mech_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 機械系館](./experiments/exp2_new/demo_a_star___ppo_lagrangian___safety_to_mech_v2.gif)