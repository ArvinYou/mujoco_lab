# Wheel-Leg Robot LQR Controller

輪腿機器人 LQR 平衡控制系統 - 重構版本

## 架構概覽

```
wheel_leg_controller/
├── __init__.py           # 模組入口
├── lqr_controller.py     # 主程式：模擬與控制整合
├── dynamics_model.py     # Pinocchio 動力學模型
├── lqr_solver.py         # LQR 求解器
├── height_controller.py  # 高度控制（查找表）
└── README.md
```

## 模組說明

### 1. `dynamics_model.py` - 動力學模型

**類別：`DynamicsModel`**

封裝 Pinocchio 功能，用於計算：
- 質心位置 (COM)
- 輪軸中心位置
- 質心到輪軸距離 `l`

```python
from dynamics_model import DynamicsModel

dynamics = DynamicsModel("./urdf/crazydog_urdf.urdf")
l = dynamics.compute_l(joint_angles, verbose=True)
```

### 2. `lqr_solver.py` - LQR 求解器

**類別：`LQRSolver`**

求解 6x6 LQR 控制器，狀態向量：
- `[x, x_dot, theta, theta_dot, delta, delta_dot]`

**資料類別：**
- `RobotParams` - 機器人物理參數
- `LQRWeights` - LQR Q/R 權重

```python
from lqr_solver import LQRSolver, RobotParams, LQRWeights

# 使用預設參數
solver = LQRSolver()
K = solver.solve(l=0.2)

# 自訂參數
params = RobotParams(wheel_radius=0.08, body_mass=6.0)
weights = LQRWeights(Q_diag=(10, 200, 50, 10, 80, 10))
solver = LQRSolver(params, weights)
```

### 3. `height_controller.py` - 高度控制

**類別：`HeightController`**

使用查找表實現快速高度調整（<1ms 響應）：

```python
from height_controller import HeightController

height_ctrl = HeightController(dynamics)
height_ctrl.build_lookup_table(l_min=0.15, l_max=0.30)

# 快速插值取得關節角度
angles = height_ctrl.get_angles(l_target=0.22)
```

### 4. `lqr_controller.py` - 主控制器

整合所有模組的主程式，包含：

| 類別 | 功能 |
|------|------|
| `RobotState` | 機器人狀態管理 |
| `LegController` | 腿部 PD 控制 |
| `BalanceController` | LQR 平衡控制整合 |
| `DataLogger` | 資料記錄與繪圖 |
| `Simulation` | MuJoCo 模擬管理 |

## 使用方式

```bash
python lqr_controller.py config/crazydog.yaml
```

## 重構改進

### 原始問題
1. ❌ 全域變數 (`_pinocchio_model`, `_pinocchio_data`)
2. ❌ 函數散落，缺乏結構
3. ❌ 主程式邏輯混雜
4. ❌ 難以測試與擴展

### 重構後
1. ✅ 類別封裝，狀態管理明確
2. ✅ 模組化設計，職責分離
3. ✅ 資料類別 (`dataclass`) 管理參數
4. ✅ 易於測試與擴展
5. ✅ 清晰的文檔與型別提示

## 擴展範例

### 自訂 LQR 權重

```python
from lqr_solver import LQRWeights

# 增加 pitch 角度權重
weights = LQRWeights(
    Q_diag=(5, 200, 100, 20, 80, 10),  # 增加 theta 權重
    R_diag=(0.3, 0.8)                   # 降低控制成本
)
```

### 調整關節限制

```python
from height_controller import JointLimits

limits = JointLimits(
    hip_min=0.2,
    hip_max=1.3,
    knee_min=-2.5,
    knee_max=-0.5
)
height_ctrl = HeightController(dynamics, limits=limits)
```

## 依賴套件

- numpy
- scipy
- mujoco
- pinocchio
- pyyaml
- matplotlib
