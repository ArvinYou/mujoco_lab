"""
LQR Solver for 6-DOF Balance Control
====================================
建立並求解 6 自由度 LQR 控制器。
"""

import numpy as np
from scipy.linalg import solve_continuous_are
from dataclasses import dataclass


@dataclass
class RobotParams:
    """機器人物理參數"""
    wheel_radius: float = 0.07046      # 輪子半徑 (m)
    wheel_distance: float = 0.36       # 輪距 (m)
    wheel_mass: float = 0.2805         # 輪子質量 (kg)
    body_mass: float = 5.769           # 機身質量 (kg)
    gravity: float = 9.8               # 重力加速度 (m/s^2)
    
    @property
    def wheel_inertia(self) -> float:
        """輪子轉動慣量"""
        return 0.5 * self.wheel_mass * self.wheel_radius ** 2
    
    def pendulum_inertia(self, l: float) -> float:
        """擺錘轉動慣量"""
        return (1/3) * self.body_mass * l ** 2
    
    @property
    def yaw_inertia(self) -> float:
        """Yaw 方向轉動慣量"""
        return (1/12) * self.wheel_mass * self.wheel_distance ** 2


@dataclass
class LQRWeights:
    """LQR 權重參數"""
    # 狀態權重 [x, x_dot, theta, theta_dot, delta, delta_dot]
    Q_diag: tuple = (5, 200, 50, 10, 80, 10)
    
    # 控制輸入權重 [u_fwd, u_turn]
    R_diag: tuple = (0.5, 1.0)
    
    @property
    def Q(self) -> np.ndarray:
        return np.diag(self.Q_diag)
    
    @property
    def R(self) -> np.ndarray:
        return np.diag(self.R_diag)


class LQRSolver:
    """6x6 LQR 控制器求解器"""
    
    def __init__(self, params: RobotParams = None, weights: LQRWeights = None):
        self.params = params or RobotParams()
        self.weights = weights or LQRWeights()
        
    def solve(self, l: float) -> np.ndarray:
        """
        根據質心距離 l 求解 LQR 增益矩陣
        
        Parameters
        ----------
        l : float
            質心到輪軸的距離 (m)
            
        Returns
        -------
        np.ndarray
            LQR 增益矩陣 K (2x6)
        """
        A, B = self._build_state_space(l)
        K = self._solve_riccati(A, B)
        return K
    
    def _build_state_space(self, l: float) -> tuple:
        """建立狀態空間模型"""
        p = self.params
        
        # 計算中間變數
        Jp = p.pendulum_inertia(l)
        Iw = p.wheel_inertia
        r = p.wheel_radius
        M = p.body_mass
        m = p.wheel_mass
        g = p.gravity
        D = p.wheel_distance
        
        # 公共分母
        Qeq = Jp * M + (Jp + M * l * l) * (2 * m + 2 * Iw / r**2)
        
        # 前向動態矩陣元素
        A23 = -(M**2 * l**2 * g) / Qeq
        A43 = M * l * g * (M + 2 * m + 2 * Iw / r**2) / Qeq
        
        B21 = (Jp + M * l**2 + M * l * r) / (Qeq * r)
        B41 = -((M * l / r) + M + 2 * m + 2 * Iw / r**2) / Qeq
        
        # Yaw 動態
        J_delta = p.yaw_inertia
        denom = r * (m * D + Iw * D / r**2 + 2.0 * J_delta / D)
        B61 = 1.0 / denom
        B62 = -1.0 / denom
        
        # 建構 6x6 狀態矩陣
        A = np.zeros((6, 6))
        A[:4, :4] = np.array([
            [0, 1, 0, 0],
            [0, 0, A23, 0],
            [0, 0, 0, 1],
            [0, 0, A43, 0]
        ])
        A[4, 5] = 1.0  # delta_dot
        
        # 建構 6x2 輸入矩陣
        B = np.zeros((6, 2))
        B[:4, 0] = [0, B21, 0, B41]  # u_fwd
        B[4:, 1] = [0, B62]          # u_turn
        
        return A, B
    
    def _solve_riccati(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """求解連續時間 Riccati 方程"""
        Q = self.weights.Q
        R = self.weights.R
        
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
        
        return K
    
    def print_gain(self, K: np.ndarray):
        """輸出增益矩陣"""
        print("===== LQR 6x6 Gain K (u_fwd, u_turn) =====")
        print(f"Shape: {K.shape}")
        print(K)
        print("==========================================\n")
