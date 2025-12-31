"""
Height Controller with Lookup Table
====================================
使用查找表實現快速的高度/腿部姿態控制。
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Optional

from dynamics_model import DynamicsModel


@dataclass
class JointLimits:
    """關節角度限制"""
    hip_min: float = 0.0
    hip_max: float = 1.5
    knee_min: float = -2.61
    knee_max: float = 0.0
    wheel_min: float = -0.5
    wheel_max: float = 0.5
    
    def get_bounds(self) -> list:
        """取得優化用的邊界列表"""
        return [
            (self.hip_min, self.hip_max),    # hip_L
            (self.knee_min, self.knee_max),  # knee_L
            (self.wheel_min, self.wheel_max),# wheel_L
            (self.hip_min, self.hip_max),    # hip_R
            (self.knee_min, self.knee_max),  # knee_R
            (self.wheel_min, self.wheel_max) # wheel_R
        ]


@dataclass
class NaturalPosture:
    """自然站姿參數"""
    hip_angle: float = 1.27
    knee_angle: float = -2.127
    
    # 優化權重
    symmetry_weight: float = 0.1
    posture_weight: float = 0.0001


class HeightController:
    """高度控制器（使用查找表加速）"""
    
    def __init__(self, dynamics: DynamicsModel, 
                 limits: JointLimits = None,
                 posture: NaturalPosture = None):
        self.dynamics = dynamics
        self.limits = limits or JointLimits()
        self.posture = posture or NaturalPosture()
        
        # 查找表
        self._l_values = None
        self._angle_table = None
        
    def build_lookup_table(self, l_min: float = 0.15, 
                           l_max: float = 0.25, 
                           num_samples: int = 30):
        """
        預計算 l 值對應的關節角度查找表
        
        Parameters
        ----------
        l_min : float
            最小高度
        l_max : float
            最大高度
        num_samples : int
            樣本數量
        """
        print("\n===== 建立高度查找表 =====")
        print(f"範圍: {l_min:.3f} - {l_max:.3f} m")
        print(f"樣本數: {num_samples}")
        print("正在計算...")
        
        self._l_values = np.linspace(l_min, l_max, num_samples)
        self._angle_table = []
        
        for i, l_target in enumerate(self._l_values):
            angles = self._optimize_for_target_l(l_target)
            self._angle_table.append(angles)
            
            if (i + 1) % 5 == 0:
                progress = (i + 1) / num_samples * 100
                print(f"  進度: {i+1}/{num_samples} ({progress:.1f}%)")
        
        self._angle_table = np.array(self._angle_table)
        print("查找表建立完成！")
        print("========================\n")
        
    def get_angles(self, l_target: float) -> np.ndarray:
        """
        從查找表插值獲取關節角度
        
        Parameters
        ----------
        l_target : float
            目標高度
            
        Returns
        -------
        np.ndarray
            關節角度 (6,)
        """
        if self._l_values is None or self._angle_table is None:
            raise RuntimeError("查找表尚未建立，請先呼叫 build_lookup_table()")
            
        interpolated = np.zeros(6)
        for i in range(6):
            interpolated[i] = np.interp(
                l_target, 
                self._l_values, 
                self._angle_table[:, i]
            )
        return interpolated
    
    def _optimize_for_target_l(self, target_l: float, 
                                initial_guess: Optional[np.ndarray] = None) -> np.ndarray:
        """使用優化方法尋找達到目標 l 的關節角度"""
        if initial_guess is None:
            initial_guess = np.array([
                self.posture.hip_angle, self.posture.knee_angle, 0,
                self.posture.hip_angle, self.posture.knee_angle, 0
            ])
        
        result = minimize(
            lambda angles: self._objective(angles, target_l),
            initial_guess,
            bounds=self.limits.get_bounds(),
            method='L-BFGS-B'
        )
        
        if result.success:
            return result.x
        else:
            print(f"優化失敗 (l={target_l:.4f})，使用初始角度")
            return initial_guess
    
    def _objective(self, angles: np.ndarray, target_l: float) -> float:
        """優化目標函數"""
        try:
            l_current = self.dynamics.compute_l(angles, verbose=False)
        except:
            return 1e6
        
        hip_L, knee_L, wheel_L, hip_R, knee_R, wheel_R = angles
        p = self.posture
        
        # 主要目標：l 接近 target_l
        loss_l = (l_current - target_l) ** 2
        
        # 對稱懲罰
        symmetry_penalty = (
            (hip_L - hip_R) ** 2 +
            (knee_L - knee_R) ** 2 +
            (wheel_L - wheel_R) ** 2
        )
        
        # 自然站姿懲罰
        posture_penalty = (
            (hip_L - p.hip_angle) ** 2 +
            (knee_L - p.knee_angle) ** 2 +
            (hip_R - p.hip_angle) ** 2 +
            (knee_R - p.knee_angle) ** 2
        )
        
        return (loss_l + 
                p.symmetry_weight * symmetry_penalty + 
                p.posture_weight * posture_penalty)
    
    @property
    def is_ready(self) -> bool:
        """查找表是否已建立"""
        return self._l_values is not None and self._angle_table is not None
    
    @property
    def l_range(self) -> tuple:
        """查找表的高度範圍"""
        if not self.is_ready:
            return None
        return (self._l_values[0], self._l_values[-1])
