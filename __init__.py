"""
Wheel-Leg Robot LQR Controller
==============================
輪腿機器人 LQR 平衡控制系統。

Modules
-------
- lqr_controller : 主控制器與模擬
- dynamics_model : Pinocchio 動力學模型
- lqr_solver : LQR 求解器
- height_controller : 高度/姿態控制
"""

from .dynamics_model import DynamicsModel
from .lqr_solver import LQRSolver, RobotParams, LQRWeights
from .height_controller import HeightController, JointLimits, NaturalPosture

__all__ = [
    'DynamicsModel',
    'LQRSolver',
    'RobotParams',
    'LQRWeights', 
    'HeightController',
    'JointLimits',
    'NaturalPosture'
]

__version__ = '1.0.0'
