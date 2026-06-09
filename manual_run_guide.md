# 中興大學校園送餐機器人 - 手動訓練與評估執行指南

本指南說明如何執行本專案兩個實驗組的模型訓練、對比評估與一鍵管線。

---

## 📌 準備工作：啟動 Conda 環境

本專案使用預先配置的專用 Python 環境。在執行任何指令前，請先開啟終端機並激活環境：
```powershell
# 激活 DRL 專案專用環境
conda activate drl_final
```

---

## 🚀 實驗組 1：單層傳統控制對照組 (無 A* 引導與分級)

此實驗探討傳統局部避障與單層 DRL 模型在無全域引導下的避障與配送表現。

### 1. 手動訓練模型 (`train.py`)
訓練完成的模型權重（`.pt` 檔案）、訓練曲線與日誌預設儲存在 `models/` 目錄中：
* **訓練離散 DQN**:
  ```powershell
  python train.py --algo dqn --episodes 4000 --num_obstacles 20
  ```
* **訓練連續 PPO**:
  ```powershell
  python train.py --algo ppo --episodes 4000 --num_obstacles 20
  ```
* **訓練連續 SAC**:
  ```powershell
  python train.py --algo sac --episodes 3000 --num_obstacles 20
  ```

### 2. 執行對比評估與動態圖生成 (`eval.py`)
```powershell
python eval.py --num_runs 50 --num_obstacles 20 --seed 42
```
評估腳本會自動加載模型與傳統對照組 (A*, D* Lite, DWA)，進行 50 趟對齊 Seed 的評估，並將對照表格輸出至根目錄的 `walkthrough.md` 中。

---

## 🚀 實驗組 2：A* 全域引導融合分級避障控制組

此實驗探討以 **A* 作為高層全域路網引導特徵**，並搭配 **DWA 作為低層高頻局部避障** 的分級架構。

### 1. 手動訓練各個 DRL 模型 (`train_exp2.py`)
所有模型皆固定起點為「興大大門」，權重預設儲存在 `experiments/exp2_new/` 目錄：
* **訓練 DQN (4000回合)**:
  ```powershell
  python train_exp2.py --algo dqn --episodes 4000 --fixed_start --save_dir experiments/exp2_new
  ```
* **訓練 Double DQN (4000回合)**:
  ```powershell
  python train_exp2.py --algo double_dqn --episodes 4000 --fixed_start --save_dir experiments/exp2_new
  ```
* **訓練 PPO (10000回合)**:
  ```powershell
  python train_exp2.py --algo ppo --episodes 10000 --fixed_start --save_dir experiments/exp2_new
  ```
* **訓練 PPO-Lagrangian (10000回合)**:
  ```powershell
  python train_exp2.py --algo ppo_lagrangian --episodes 10000 --fixed_start --save_dir experiments/exp2_new
  ```

### 2. 執行定量與定性對對照評估 (`eval_exp2.py`)
```powershell
python eval_exp2.py --save_dir experiments/exp2_new --num_runs 50 --num_obstacles 20 --seed 42
```
評估腳本會：
1. 自動進行 50 趟定量 Seed 對照評估。
2. 針對四大配送點（綜合教學大樓、雲平樓、理學大樓、機械系館）自動在 1-30 種子中搜尋最優 Seed。
3. 渲染出這 16 個最優路徑的慢速動態 GIF 動畫與軌跡對比圖。
4. **自動更新** 專案工作區下的 `walkthrough.md` 報告。

---

## 🛠️ 自動化一鍵管線腳本 (Pipelines)

專案提供了快速重現結果的一鍵管線腳本，它們會自動依序訓練、評估、複製並更新報告：

### 1. 執行實驗組 2 核心管線 (DQN / Double DQN / PPO 4000回合)
```powershell
python scratch/run_hierarchical_pipeline.py
```

### 2. 執行 PPO 系列 10,000 回合重訓管線 (保留 DQN / Double DQN 成果)
```powershell
python scratch/run_ppo_10k_pipeline.py
```
*(執行此管線可將 PPO 與 PPO-Lagrangian 回合數提升至 10000 重新訓練，並自動完成評估與 walkthrough 文件的刷新)*
