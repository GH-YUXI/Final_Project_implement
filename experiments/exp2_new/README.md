# 實驗組 2 執行指南 (Experiment 2 Guide)

本目錄 `experiments/exp2_new/` 為新實驗組的獨立儲存空間。若要在此目錄下進行訓練與評估，請遵循以下步驟：

## 1. 訓練新模型
您可以指定 `--save_dir experiments/exp2_new` 將新實驗組的訓練權重、曲線與日誌儲存於此：

```powershell
# 範例 A：訓練離散 DQN 模型（新設定）
python train.py --algo dqn --save_dir experiments/exp2_new --episodes 4000 --num_obstacles 20

# 範例 B：訓練連續 PPO 模型（新設定）
python train.py --algo ppo --save_dir experiments/exp2_new --episodes 4000 --num_obstacles 20

# 範例 C：訓練連續 SAC 模型（新設定）
python train.py --algo sac --save_dir experiments/exp2_new --episodes 3000 --num_obstacles 20
```

## 2. 執行對比評估與 Demo 生成
指定 `--save_dir experiments/exp2_new` 來讀取本目錄下的模型，並自動將評估成果寫入 `experiments/walkthrough.md` 中（不會覆蓋您最外層的原始 Exp 1 報告）：

```powershell
python eval.py --save_dir experiments/exp2_new --num_runs 50 --num_obstacles 20 --seed 42
```

> [!NOTE]
> 評估完成後，系統會自動在 `experiments/` 資料夾下生成 `walkthrough.md` 報告，且該報告內的所有圖片與動態 GIF 連結均會正確指向 `./exp2_new/`，保證路徑不會失效或與 Exp 1 混淆。
