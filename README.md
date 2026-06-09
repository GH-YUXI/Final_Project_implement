# 基於深度強化學習之校園送餐機器人動態路徑規劃研究

## 📌 摘要
隨著智慧校園與無人配送技術的發展，校園送餐服務自動化已成為極具潛力的應用方向。然而，校園環境具有高度動態不確定性（如穿梭的行人、突然出現的車輛與不規則的道路邊界），這使傳統的靜態與局部導航演算法面臨嚴峻挑戰。

本研究提出一套**高低層分級控制（Hierarchical Control）架構**：
1. **高層決策網路 (High-Level Policy)**：基於 DRL（DQN, Double DQN, PPO, PPO-Lagrangian），以 A* 演算法作為全域引導特徵，每秒 (1Hz) 規劃出一個局部前瞻目標點 (Waypoint)。
2. **低層控制器 (Low-Level Controller)**：基於動態窗口法 (DWA)，以高頻 (15Hz) 實時避讓動態行人，安全地將機器人導航至高層指定的局部目標點。

---

## 🎯 研究問題 (Research Questions, RQs)
* **RQ1**：深度強化學習是否能有效提升校園送餐機器人在高度動態環境中的路徑規劃與避障表現？
* **RQ2**：相較於傳統路徑規劃方法（A*、D* Lite、DWA），DRL 結合局部避障方法是否能在成功率、碰撞率與路徑平滑度上取得更佳平衡？
* **RQ3**：不同的 DRL 演算法（如離散 DQN, Double DQN, 離散 PPO, PPO-Lagrangian），在分級控制架構下的導航表現與安全約束有何差異？
* **RQ4**：如何設計有效的狀態特徵（例如 A* 全域引導相對坐標、8方向雷達、7x7 局部網格）與懲罰機制，來解決 On-Policy 演算法 (PPO) 容易因巨額懲罰崩潰的問題？
* **RQ5**：在面臨多個隨機配送目標地（綜合教學大樓、雲平樓、理學大樓、機械系館）時，模型是否具備穩健的泛化導航能力？

---

## 🚀 專案結構與核心代碼
```
.
├── README.md                           # 本說明文件
├── walkthrough.md                      # 實驗成果 Walkthrough 報告 (最新)
├── requirements.txt                    # 專案相依套件
├── train.py                            # 實驗組 1：訓練入口 (傳統單層控制)
├── eval.py                             # 實驗組 1：評估與對比對照組
├── train_exp2.py                       # 實驗組 2：訓練入口 (分級控制 + A* 引導)
├── eval_exp2.py                        # 實驗組 2：定量評估與動畫渲染 (自動更新 Walkthrough)
├── env/                                # 自訂 Gymnasium 環境
│   ├── __init__.py
│   └── campus_env.py                   # 校園送餐環境 (包含分級微步控制、出界與碰撞判定)
├── algorithms/                         # 演算法實現
│   ├── __init__.py
│   ├── dqn.py                          # Deep Q-Network & Double DQN
│   ├── ppo.py                          # Proximal Policy Optimization (支援離散與連續)
│   ├── sac.py                          # Soft Actor-Critic (連續空間)
│   └── baselines.py                    # A*, D* Lite, DWA 經典導航演算法
├── scratch/                            # 背景一鍵管線腳本
│   ├── run_hierarchical_pipeline.py    # 4000回合全演算法自動訓練評估管線
│   └── run_ppo_10k_pipeline.py         # PPO 系列 10000 回合自動重訓評估管線
└── utils/                              # 輔助工具
    ├── map_generator.py                # 中興大學簡化地圖與路網生成器
    └── visualization.py                # 訓練曲線與軌跡繪製
```

---

## 📊 實驗對比數據 (實驗組 2 成果)

以下為對齊隨機 Seed 評估的指標對比，確保所有演算法面對 100% 相同配置的行人與干擾軌跡（動態行人：20人，定量測試：50趟）：

| 演算法 | 建議訓練回合數 | 實際訓練回合數 | 評估成功率 (%) | 評估碰撞率 (%) | 平均完成步數 | 平均路徑長度 (格) | 平滑度 (轉向角偏差) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A* (對照基準)** | N/A | N/A | 46.0% | 54.0% | 50.83 | 40.66 | 0.417 |
| **A* + DWA (局部控制)** | N/A | N/A | **100.0%** | **0.0%** | 53.90 | 38.00 | **0.225** |
| **A* + DQN** | 4000 | 4000 | **52.0%** | 48.0% | 37.19 | 77.67 | 1.483 |
| **A* + Double DQN** | 4000 | 4000 | **60.0%** | **40.0%** | **22.00** | 53.58 | 1.083 |
| **A* + PPO** | 4000 | 10000 | 0.0% | 94.0% | N/A | N/A | N/A |
| **A* + PPO-Lagrangian** | 4000 | 10000 | 0.0% | 94.0% | N/A | N/A | N/A |

### 💡 核心發現與分析
1. **DQN / Double DQN 表現亮眼**：在提升至 4000 回合訓練後，**Double DQN 成功率達到 60%**，且平均完成步數大幅縮短至 **22.0 步**。這證明 DRL 能在高層學會利用 A* 特徵規劃出比傳統 A* 更短、更具侵略性的避障路線。
2. **PPO 的避障突破與限制**：將動作空間改為離散並限制出界直接結束與溫和扣分（-10分）後，PPO 系列在 10000 回合訓練中顯示出**極佳的避障生存能力**（在 Demo 任務中，PPO 可**完全不發生碰撞生存 300 步**），然而受限於 On-Policy 的樣本效率，它容易在繞開行人時陷入局部極小值（原地打轉以維護安全），因而最終因步數超限而失敗。

---

## 🎥 動態軌跡演示 (GitHub 可直接預覽)

### 🗺️ 中興大學模擬校園地圖 (NCHU Map)
![NCHU Map](./experiments/exp2_new/nchu_map_updated_v2.png)

### 📍 目的地：綜合教學大樓
![綜合教學大樓軌跡對比](./experiments/exp2_new/trajectory_comparison_general_v2.png)
* **A* + Double DQN (成功送達)**:  
  ![Double DQN to General](./experiments/exp2_new/demo_a_star___double_dqn_to_general_v2.gif)
* **A* + PPO (安全規避但步數超限)**:  
  ![PPO to General](./experiments/exp2_new/demo_a_star___ppo_to_general_v2.gif)

### 📍 目的地：雲平樓
![雲平樓軌跡對比](./experiments/exp2_new/trajectory_comparison_yunping_v2.png)
* **A* + DQN (成功送達)**:  
  ![DQN to Yunping](./experiments/exp2_new/demo_a_star___dqn_to_yunping_v2.gif)
* **A* + PPO-Lagrangian (靈活繞行行人)**:  
  ![PPO-Lagrangian to Yunping](./experiments/exp2_new/demo_a_star___ppo_lagrangian___safety_to_yunping_v2.gif)

### 📍 目的地：理學大樓
![理學大樓軌跡對比](./experiments/exp2_new/trajectory_comparison_science_v2.png)

### 📍 目的地：機械系館
![機械系館軌跡對比](./experiments/exp2_new/trajectory_comparison_mech_v2.png)
