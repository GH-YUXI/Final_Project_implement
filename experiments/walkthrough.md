# 專案實作成果報告 (實驗組 2 — A* 全域引導對照組)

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
![NCHU Map](./exp2_new/nchu_map_updated_v2.png)


### 📍 綜合教學大樓 配送任務軌跡對比
![綜合教學大樓 軌跡對比](./exp2_new/trajectory_comparison_general_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 綜合教學大樓](./exp2_new/demo_a_star_to_general_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 綜合教學大樓](./exp2_new/demo_a_star___dwa_to_general_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 綜合教學大樓](./exp2_new/demo_a_star___dqn_to_general_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 綜合教學大樓](./exp2_new/demo_a_star___double_dqn_to_general_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 綜合教學大樓](./exp2_new/demo_a_star___ppo_to_general_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 綜合教學大樓](./exp2_new/demo_a_star___ppo_lagrangian___safety_to_general_v2.gif)

### 📍 雲平樓 配送任務軌跡對比
![雲平樓 軌跡對比](./exp2_new/trajectory_comparison_yunping_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 雲平樓](./exp2_new/demo_a_star_to_yunping_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 雲平樓](./exp2_new/demo_a_star___dwa_to_yunping_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 雲平樓](./exp2_new/demo_a_star___dqn_to_yunping_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 雲平樓](./exp2_new/demo_a_star___double_dqn_to_yunping_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 雲平樓](./exp2_new/demo_a_star___ppo_to_yunping_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 雲平樓](./exp2_new/demo_a_star___ppo_lagrangian___safety_to_yunping_v2.gif)

### 📍 理學大樓 配送任務軌跡對比
![理學大樓 軌跡對比](./exp2_new/trajectory_comparison_science_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 理學大樓](./exp2_new/demo_a_star_to_science_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 理學大樓](./exp2_new/demo_a_star___dwa_to_science_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 理學大樓](./exp2_new/demo_a_star___dqn_to_science_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 理學大樓](./exp2_new/demo_a_star___double_dqn_to_science_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 理學大樓](./exp2_new/demo_a_star___ppo_to_science_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 理學大樓](./exp2_new/demo_a_star___ppo_lagrangian___safety_to_science_v2.gif)

### 📍 機械系館 配送任務軌跡對比
![機械系館 軌跡對比](./exp2_new/trajectory_comparison_mech_v2.png)


#### 各演算法動態避障過程：
- **A***:
  ![A* to 機械系館](./exp2_new/demo_a_star_to_mech_v2.gif)
- **A* + DWA**:
  ![A* + DWA to 機械系館](./exp2_new/demo_a_star___dwa_to_mech_v2.gif)
- **A* + DQN**:
  ![A* + DQN to 機械系館](./exp2_new/demo_a_star___dqn_to_mech_v2.gif)
- **A* + Double DQN**:
  ![A* + Double DQN to 機械系館](./exp2_new/demo_a_star___double_dqn_to_mech_v2.gif)
- **A* + PPO**:
  ![A* + PPO to 機械系館](./exp2_new/demo_a_star___ppo_to_mech_v2.gif)
- **A* + PPO-Lagrangian + Safety**:
  ![A* + PPO-Lagrangian + Safety to 機械系館](./exp2_new/demo_a_star___ppo_lagrangian___safety_to_mech_v2.gif)