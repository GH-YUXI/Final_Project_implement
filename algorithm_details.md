# 專案路徑規劃與避障演算法學術說明文件

本專案共對比評估了 **6 種** 代表性的路徑規劃與避障演算法，涵蓋經典圖搜尋（A*）、增量式動態規劃（D* Lite）、局部動態視窗法（DWA）以及三種深度強化學習（DRL）方法（DQN、PPO、SAC），並在環境端設計了狀態觀測與多維度獎勵函數。以下為各演算法的數學公式、運作機制與學術說明。

---

## 1. A* 演算法 (A-star)

### 📌 說明
A* 是一種經典的啟發式全域路徑搜尋演算法。它在網格地圖上通過維護優先佇列，結合已走過的真實代價與預估的剩餘代價來導向搜尋，從而大幅減少搜尋空間。

### 數學公式
A* 評估每個節點 $n$ 的綜合估算函數為：
$$f(n) = g(n) + h(n)$$

其中：
- $g(n)$：自起點到當前節點 $n$ 的真實累積路徑代價。在本環境中，自鄰近節點移動的單步代價為 $1.0$。
- $h(n)$：自當前節點 $n$ 到目標點的啟發式估算代價（Heuristic）。本專案採用**尤拉距離 (Euclidean Distance)** 作為啟發函數（滿足可采性 $h(n) \le h^*(n)$ 與一致性，保證搜尋結果的最優性）：
  $$h(n) = \sqrt{(x_n - x_{\text{goal}})^2 + (y_n - y_{\text{goal}})^2}$$

---

## 2. D* Lite 演算法

### 📌 說明
D* Lite 是一種用於動態環境的增量式路徑規劃演算法。它基於 Lifelong Planning A* (LPA*)，在反向搜尋的架構下，當地圖發生局部改變（如前進路線上出現動態行人）時，不需要重新進行全域搜尋，而是通過增量更新受影響節點的代價，實現快速重新規劃。

### 數學公式
D* Lite 維護兩個核心代價估計值（從目標狀態 $s_{\text{goal}}$ 開始反向搜尋）：
- $g(s)$：自目標點 $s_{\text{goal}}$ 到狀態 $s$ 的當前最短路徑估計。
- $\text{rhs}(s)$：基於後繼節點的單步前瞻代價（One-step lookahead value）：
  $$\text{rhs}(s) = \begin{cases} 0 & \text{if } s = s_{\text{goal}} \\ \min_{s' \in \text{Succ}(s)} (c(s, s') + g(s')) & \text{otherwise} \end{cases}$$

搜尋鍵值（Key）用於維護優先佇列，由兩部分組成（$h$ 爲啟發估算函數，代表當前節點到機器人位置 $s_{\text{start}}$ 的距離）：
$$k(s) = \begin{bmatrix} k_1(s) \\ k_2(s) \end{bmatrix} = \begin{bmatrix} \min(g(s), \text{rhs}(s)) + h(s_{\text{start}}, s) + k_m \\ \min(g(s), \text{rhs}(s)) \end{bmatrix}$$

其中 $k_m$ 是當機器人移動時，用來修正啟發值偏差的累積偏移量。

> [!NOTE]
> **程式碼實作說明**：在 `baselines.py` 的實作中，為了在離散網格動態環境中保持計算穩定度與正確的避障行為，採用了符合 D* Lite 核心重規劃思想的**增量式重規劃封裝器 (Incremental Re-planning Wrapper)**。當感測器感應到前方路徑被動態行人截斷時，動態更新邊權重，並從當前位置發起 A* 重規劃，實現即時動態重新規劃。

---

## 3. 動態窗口法 (Dynamic Window Approach, DWA)

### 📌 說明
DWA 是一種局部動態避障演算法。它根據機器人的物理運動學極限與減速極限，在速度空間 $(v, \omega)$ 中限制可行的採樣窗口，預估多條短時前向軌跡，並藉由評估函數選擇一組最佳控制指令。

### 數學公式
DWA 在二維運動空間中採樣前向移動速度向量 $u = [dx, dy]^T$（在本專案中採樣 $24$ 個方向角與 $4$ 個速度值），其軌跡綜合評估函數為：
$$G(u) = \alpha \cdot \text{heading}(u) + \beta \cdot \text{clearance}(u) + \gamma \cdot \text{velocity}(u) + \text{road\_bonus}(u)$$

其中：
- $\text{heading}(u)$：預估軌跡終點與目標點的距離之負值，即 $-\|p_{\text{last}} - p_{\text{goal}}\|_2$。傾向於指引機器人朝向終點前進。
- $\text{clearance}(u)$：預測軌跡中機器人到周圍障礙物（靜態建築物與動態行人）的最小距離 $d_{\text{min}}$。若檢測到與靜態障礙物碰撞則輸出極大懲罰 $-10000.0$；與動態行人過近（距離 $<0.7$）則輸出碰撞風險懲罰 $-5000.0$。
- $\text{velocity}(u)$：傾向於選擇移動速度較快的控制輸入，即 $\|u\|_2$。
- $\text{road\_bonus}(u)$：道路偏好加權項。若預測軌跡的終點停留在可通行的道路 `MAP_ROAD` 上，則給予 $+2.0$ 的額外加分，引導機器人行駛在道路中央。

---

## 4. 雙重對決深度 Q 網路 (Double Dueling DQN)

### 📌 說明
DQN 是一種值迭代（Value-based）的無模型（Model-free）強化學習演算法。本專案將機器人配送建模為離散動作空間問題（4 方向離散移動）。為解決傳統 DQN 面臨的過度估計（Overestimation）問題與提高狀態值評估的準確性，本專案採用了 **Double DQN** 學習公式，並結合 **Dueling DQN** 的網路架構（拆分狀態價值與動作優勢）。

### 數學公式

#### 1. Dueling 網路結構
將 $Q(s, a)$ 拆分為狀態價值 $V(s)$ 與動作優勢 $A(s, a)$，為解決值函數的非唯一性（Unidentifiability），對優勢函數進行中心化處理：
$$Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left( A(s, a; \theta, \alpha) - \frac{1}{|A|} \sum_{a'} A(s, a'; \theta, \alpha) \right)$$
其中 $\theta$ 是共享特徵層參數，$\beta$ 是狀態價值分支參數，$\alpha$ 是優勢分支參數。

#### 2. Double DQN 目標計算
對於經驗回放區（Replay Buffer）中採樣的樣本 $(s, a, r, s', d)$，目標 Q 值為：
$$y = r + (1-d)\gamma Q(s', \arg\max_{a'} Q(s', a'; \theta); \theta^-)$$
其中 $\theta$ 為當前 Policy 網路參數（用於選擇動作），$\theta^-$ 為目標網路（Target Network）參數（用於計算估值），這能有效抑制最大化操作帶來的 Q值高估偏差。

#### 3. 損失函數 (MSE Loss)
神經網路優化損失函數定義為：
$$L(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \left( y - Q(s, a; \theta) \right)^2 \right]$$

---

## 5. 近端策略優化 (Proximal Policy Optimization, PPO)

### 📌 說明
PPO 是一種基於策略梯度（Policy-based）的 Actor-Critic 演算法。它藉由重要性採樣更新策略網路，並通過概率比值裁剪機制，限制新舊策略之間的更新幅度，避免政策網路在反向傳播中發生災難性的崩潰，在連續動作空間（速度與轉向向量控制）中展現出高穩定性。

### 數學公式

#### 1. 策略比例 (Probability Ratio)
$$r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$$

#### 2. 裁剪代理目標函數 (Clipped Surrogate Loss)
PPO 的 Actor 損失定義為：
$$L^{\text{CLIP}}(\theta) = - \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]$$
其中 $\epsilon$ 為裁剪超參數（專案中設為 $0.2$），$\hat{A}_t$ 為優勢函數。

#### 3. 廣義優勢估計 (Generalized Advantage Estimation, GAE)
為了平衡方差與偏差，優勢值 $\hat{A}_t$ 通過 GAE 進行計算：
$$\delta_t^V = r_t + \gamma V(s_{t+1}) (1 - d_t) - V(s_t)$$
$$\hat{A}_t^{\text{GAE}} = \delta_t^V + \gamma \lambda (1 - d_t) \hat{A}_{t+1}^{\text{GAE}}$$
其中 $\lambda$ 為 GAE 折扣因子（專案中設為 $0.95$），並於訓練時對優勢值進行標準化：
$$\hat{A}_{t,\text{norm}} = \frac{\hat{A}_t - \mu_{\hat{A}}}{\sigma_{\hat{A}} + 10^{-8}}$$

#### 4. 總目標損失函數 (Total Objective Loss)
$$\text{Loss}(\theta) = L^{\text{CLIP}}(\theta) + c_1 L^{\text{VF}}(\theta) + c_2 L^{\text{ENT}}(\theta)$$
其中：
- $L^{\text{VF}}(\theta) = \frac{1}{2} \hat{\mathbb{E}}_t \left[ (V_\theta(s_t) - V_t^{\text{target}})^2 \right]$ 為 Critic 價值函數損失 ($c_1 = 0.5$)。
- $L^{\text{ENT}}(\theta) = - \hat{\mathbb{E}}_t \left[ H(\pi_\theta(\cdot | s_t)) \right]$ 為策略熵損失，鼓勵智能體探索避免局部最優 ($c_2 = 0.01$)。

---

## 6. 軟性 Actor-Critic 演算法 (Soft Actor-Critic, SAC)

### 📌 說明
SAC 是一種基於最大熵（Maximum Entropy）的無模型、離政策（Off-policy） Actor-Critic 連續動作空間演算法。它除了最大化長期期望累積回報之外，還最大化策略輸出動作的混亂度（熵），使得代理人在探索未知區域與避免局部最優方面具備極高的高效率與穩定度。

### 數學公式

#### 1. 最大熵目標函數
$$J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \left[ r(s_t, a_t) + \alpha H(\pi(\cdot | s_t)) \right]$$
其中 $H(\pi(\cdot | s_t)) = \mathbb{E}_{a \sim \pi} [ -\log \pi(a | s_t) ]$ 為香農熵，$\alpha$ 為控制回報與熵權衡的溫度係數。

#### 2. Critic 雙 Q 網路損失 (Twin Q-Network Loss)
為了防止過度估計，SAC 採用兩個獨立的 Critic 網路 $Q_{\phi_1}, Q_{\phi_2}$，其損失函數為：
$$L(\phi_1, \phi_2) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \left( Q_{\phi_1}(s, a) - y \right)^2 + \left( Q_{\phi_2}(s, a) - y \right)^2 \right]$$
其中目標值 $y$ 利用了目標 Q 網路與當前 Policy 網路採樣來計算：
$$y = r + \gamma (1-d) \left( \min_{j=1,2} Q_{\phi_{\text{target}, j}}(s', a') - \alpha \log \pi_\theta(a' | s') \right), \quad a' \sim \pi_\theta(\cdot | s')$$

#### 3. Actor 策略網路損失 (Policy Loss)
策略網路通過最小化 KL 散度來優化，目標是使策略動作向高 Q 值與高熵的方向發展：
$$L(\theta) = \mathbb{E}_{s \sim \mathcal{D}, a' \sim \pi_\theta} \left[ \alpha \log \pi_\theta(a' | s) - \min_{j=1,2} Q_{\phi_j}(s, a') \right]$$

#### 4. 溫度參數自動調諧 (Auto Entropy Tuning)
專案中啟用了 $\alpha$ 的自動優化，其損失函數為：
$$L(\alpha) = \mathbb{E}_{s \sim \mathcal{D}, a_t \sim \pi_t} \left[ -\alpha \left( \log \pi_\theta(a_t | s_t) + \bar{H} \right) \right]$$
其中目標熵設定為 $\bar{H} = -\text{dim}(A)$（動作空間的維度之負值）。

#### 5. 連續動作 Tanh 修正 (Squashed Gaussian Correction)
由於 Actor 網路輸出均值與標準差後，透過 $\tanh$ 將動作限幅在 $[-1, 1]$ 之間。為了保證概率密度計算的正確性，對數概率必須進行 Jacobian 矩陣行列式修正：
$$\log \pi_\theta(a | s) = \log \mu_\theta(x | s) - \sum_{i=1}^D \log \left( 1 - \tanh^2(x_i) + \epsilon_{\text{safe}} \right)$$
其中 $x \sim \mathcal{N}(\text{mean}_\theta(s), \text{std}_\theta(s))$，而 $a = \tanh(x)$，修正係數 $\epsilon_{\text{safe}} = 10^{-6}$。

---

## 7. 環境狀態、動作空間與獎勵函數設計

本專案校園送餐環境的馬可夫決策過程（MDP）公式與設計參數如下：

### 1. 觀測/狀態空間 (Observation Space)
觀測向量為 $59$ 維的 1D 向量，包含：
1. **8 方向雷達距感測 (8 維)**：$s_{\text{radar}} \in [0, 1]^8$。投射 8 方向射線，測量到靜態牆壁/動態行人的距離，以雷達最大範圍 $10.0$ 格進行歸一化。
2. **目標點相對坐標 (2 維)**：$s_{\text{rel\_goal}} = \frac{p_{\text{goal}} - p_{\text{robot}}}{d_{\text{max}}} \in [-1, 1]^2$，以地圖最大對角線距離 $d_{\text{max}}$ 進行歸一化。
3. **局部地圖網格 (49 維)**：$s_{\text{local\_grid}} \in \{-1, 1\}^{49}$。擷取機器人周圍 $7 \times 7$ 網格資訊（其中道路網格設為 $1.0$，非道路/障礙物/出界網格設為 $-1.0$）。

### 2. 動作空間 (Action Space)
- **離散動作空間** (DQN)：$4$ 方向離散選擇（北、東、南、西），移動步長固定為 $1.0$。
- **連續動作空間** (SAC / PPO)：二維向量 $a_t = [dx, dy]^T \in [-1, 1]^2$，實際移動向量為 $0.8 \cdot a_t$（最大移動步長 $0.8$）。

### 3. 獎勵函數 (Reward Function)
獎勵函數 $R_t$ 整合了配送效率、路徑平滑性、相對距離改善與安全碰撞懲罰：
$$R_t = R_{\text{step}} + R_{\text{change}} + R_{\text{dist\_shaping}} + R_{\text{control}} + R_{\text{terminal}}$$

各項細節如下：
- **基礎步數罰分**：$R_{\text{step}} = -0.2$。每個時間步扣除，鼓勵最快送達。
- **動作切換懲罰 (Action-Change Penalty)**：
  - 離散空間：$R_{\text{change}} = \begin{cases} -0.15 & \text{if } a_t \neq a_{t-1} \\ 0 & \text{otherwise} \end{cases}$ (有效消除 DQN 的高頻前後/左右反覆抖動現象)
  - 連續空間：$R_{\text{change}} = -0.05 \|a_t - a_{t-1}\|_2^2$ (限制相鄰步動作變化率)
- **距離引導獎勵**：$R_{\text{dist\_shaping}} = 5.0 \times (d_{t-1} - d_t)$。其中 $d_t = \|p_{\text{robot}, t} - p_{\text{goal}}\|_2$。朝向目標前進時給予正獎勵，遠離則給予懲罰。
- **控制平滑懲罰 (僅連續動作)**：$R_{\text{control}} = -0.02 \|a_t\|_2^2$。懲罰過大的控制動作輸出。
- **終端獎勵/懲罰**：
  $$R_{\text{terminal}} = \begin{cases} -100.0 & \text{if collided with pedestrian or off-road} \\ +150.0 & \text{if reached goal } (d_t < 1.0) \\ 0 & \text{otherwise} \end{cases}$$
