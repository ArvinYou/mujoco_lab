"""
LQR Balance Controller for Wheel-Leg Robot
==========================================
使用 LQR 控制器實現輪腿機器人的平衡控制。
"""

import time
import numpy as np
import mujoco
import mujoco.viewer
import yaml
import argparse
import matplotlib.pyplot as plt

from dynamics_model import DynamicsModel
from lqr_solver import LQRSolver
from height_controller import HeightController

NUM_MOTOR = 6


class RobotState:
    """機器人狀態資料容器"""
    
    def __init__(self):
        self.theta = 0.0          # pitch angle
        self.theta_dot = 0.0      # pitch angular velocity
        self.x_dot = 0.0          # forward velocity
        self.yaw_rate = 0.0       # yaw angular velocity
        self.delta_est = 0.0      # estimated yaw angle
        
    def update_from_sensors(self, sensordata, dt):
        """從感測器資料更新狀態"""
        qw, qx, qy, qz = sensordata[18:22]
        gy = sensordata[23]       # pitch rate
        gz = sensordata[24]       # yaw rate
        vx = sensordata[31]       # forward velocity
        
        self.theta = self._quat_to_pitch(qw, qx, qy, qz)
        self.theta_dot = gy
        self.x_dot = vx
        self.yaw_rate = gz
        self.delta_est += gz * dt
        
    @staticmethod
    def _quat_to_pitch(qw, qx, qy, qz):
        """四元數轉換為 pitch 角度"""
        num = 2.0 * (qw * qy + qx * qz)
        den = 1.0 - 2.0 * (qy * qy + qz * qz)
        return np.arctan2(num, den)
    
    def get_state_vector(self, v_ref=0.0, yaw_rate_ref=0.0):
        """取得 6 維狀態向量（含誤差）"""
        return np.array([
            0,                           # x position error
            self.x_dot - v_ref,          # velocity error
            self.theta,                  # pitch angle
            self.theta_dot,              # pitch rate
            self.delta_est,              # yaw angle
            self.yaw_rate - yaw_rate_ref # yaw rate error
        ])


class LegController:
    """腿部 PD 控制器"""
    
    def __init__(self, kps: np.ndarray, kds: np.ndarray):
        self.kps = kps
        self.kds = kds
        
    def compute_torque(self, target_q, current_q, current_dq):
        """計算腿部關節力矩"""
        target_dq = np.zeros_like(target_q)
        return (target_q - current_q) * self.kps + (target_dq - current_dq) * self.kds


class BalanceController:
    """整合 LQR 平衡控制器"""
    
    TORQUE_LIMIT = 15.0
    
    def __init__(self, dynamics: DynamicsModel, leg_controller: LegController):
        self.dynamics = dynamics
        self.leg_controller = leg_controller
        self.lqr_solver = LQRSolver()
        self.height_controller = HeightController(dynamics)
        
        self.state = RobotState()
        self.K = None
        self.target_dof_pos = None
        self._current_l = None
        
    def initialize(self, initial_angles: np.ndarray):
        """初始化控制器"""
        self.target_dof_pos = initial_angles.copy()
        self._current_l = self.dynamics.compute_l(initial_angles)
        self.K = self.lqr_solver.solve(self._current_l)
        self.height_controller.build_lookup_table(
            l_min=max(0.15, self._current_l - 0.10),
            l_max=min(0.35, self._current_l + 0.10)
        )
        
    def update_height(self, l_target: float):
        """更新目標高度"""
        if l_target is None or not (0.15 <= l_target <= 0.35):
            return
            
        if abs(l_target - self._current_l) > 1e-6:
            self._current_l = l_target
            self.target_dof_pos = self.height_controller.get_angles(l_target)
            self.K = self.lqr_solver.solve(l_target)
            
    def step(self, mj_data, dt, v_ref=0.0, yaw_rate_ref=0.0):
        """執行一步控制"""
        # 更新狀態
        self.state.update_from_sensors(mj_data.sensordata, dt)
        
        # 計算 LQR 控制輸入
        x_state = self.state.get_state_vector(v_ref, yaw_rate_ref)
        u_vec = -self.K @ x_state
        u_fwd, u_turn = float(u_vec[0]), float(u_vec[1])
        
        # 轉換為輪子力矩
        T_L = np.clip(0.5 * (u_fwd + u_turn), -self.TORQUE_LIMIT, self.TORQUE_LIMIT)
        T_R = np.clip(0.5 * (u_fwd - u_turn), -self.TORQUE_LIMIT, self.TORQUE_LIMIT)
        
        # 計算腿部力矩
        tau_leg = self.leg_controller.compute_torque(
            self.target_dof_pos,
            mj_data.sensordata[:6],
            mj_data.sensordata[6:12]
        )
        
        # 設定控制輸入 [hip_L, knee_L, wheel_R, hip_R, knee_R, wheel_L]
        mj_data.ctrl[0] = tau_leg[0]
        mj_data.ctrl[1] = tau_leg[1]
        mj_data.ctrl[2] = T_R
        mj_data.ctrl[3] = tau_leg[3]
        mj_data.ctrl[4] = tau_leg[4]
        mj_data.ctrl[5] = T_L
        
        return ControlOutput(
            theta=self.state.theta,
            theta_dot=self.state.theta_dot,
            u_fwd=u_fwd,
            u_turn=u_turn,
            x_dot=self.state.x_dot
        )


class ControlOutput:
    """控制輸出資料容器"""
    
    def __init__(self, theta, theta_dot, u_fwd, u_turn, x_dot):
        self.theta = theta
        self.theta_dot = theta_dot
        self.u_fwd = u_fwd
        self.u_turn = u_turn
        self.x_dot = x_dot


class DataLogger:
    """資料記錄器"""
    
    def __init__(self):
        self.theta = []
        self.theta_dot = []
        self.u_fwd = []
        self.u_turn = []
        
    def log(self, output: ControlOutput):
        self.theta.append(output.theta)
        self.theta_dot.append(output.theta_dot)
        self.u_fwd.append(output.u_fwd)
        self.u_turn.append(output.u_turn)
        
    def plot(self, dt):
        """繪製結果圖表"""
        t = np.arange(len(self.theta)) * dt
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        # Pitch Angle
        axes[0].plot(t, self.theta, color='tab:blue', linewidth=2)
        axes[0].set_ylabel("Theta (rad)")
        axes[0].set_title("Pitch Angle")
        axes[0].grid(True, linestyle='--', alpha=0.4)
        
        # Pitch Angular Velocity
        axes[1].plot(t, self.theta_dot, color='tab:green', linewidth=2)
        axes[1].set_ylabel("Theta dot (rad/s)")
        axes[1].set_title("Pitch Angular Velocity")
        axes[1].grid(True, linestyle='--', alpha=0.4)
        
        # Control Inputs
        axes[2].plot(t, self.u_fwd, color='tab:orange', linewidth=2, label='forward')
        axes[2].plot(t, self.u_turn, color='tab:purple', linewidth=2, label='turn')
        axes[2].set_ylabel("Control Input")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_title("Control Inputs")
        axes[2].legend(frameon=False)
        axes[2].grid(True, linestyle='--', alpha=0.4)
        
        plt.suptitle("LQR Balance Control Results", fontsize=14, y=0.98)
        plt.tight_layout()
        plt.show()


class Simulation:
    """MuJoCo 模擬管理器"""
    
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.model = mujoco.MjModel.from_xml_path(self.config['xml_path'])
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self.config['simulation_dt']
        
    @staticmethod
    def _load_config(path: str) -> dict:
        with open(path, 'r') as f:
            return yaml.load(f, Loader=yaml.FullLoader)
            
    @property
    def dt(self):
        return self.model.opt.timestep
        
    @property
    def duration(self):
        return self.config['simulation_duration']
        
    def get_control_params(self):
        """取得控制參數"""
        return {
            'kps': np.array(self.config['kps'], dtype=np.float32),
            'kds': np.array(self.config['kds'], dtype=np.float32),
            'initial_angles': np.array(self.config['initial_angles'], dtype=np.float32)
        }


def main():
    parser = argparse.ArgumentParser(description="Wheel-Leg Robot LQR Controller")
    parser.add_argument("config_file", type=str, help="Path to config YAML file")
    args = parser.parse_args()
    
    # 初始化模擬
    sim = Simulation(args.config_file)
    params = sim.get_control_params()
    
    # 初始化動力學模型
    dynamics = DynamicsModel("./urdf/crazydog_urdf.urdf")
    
    # 初始化控制器
    leg_controller = LegController(params['kps'], params['kds'])
    balance_controller = BalanceController(dynamics, leg_controller)
    balance_controller.initialize(params['initial_angles'])
    
    # 初始化鍵盤控制
    from keyboard_controller import KeyboardController
    kb = KeyboardController(vx_scale=2.0, yaw_scale=3.0)
    
    # 資料記錄
    logger = DataLogger()
    
    print("\n===== 控制說明 =====")
    print("使用鍵盤或遙控器控制機器人")
    print("==================\n")
    
    # 主迴圈
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        start_time = time.time()
        
        while viewer.is_running() and (time.time() - start_time < sim.duration):
            step_start = time.time()
            
            # 取得控制命令
            v_ref, yaw_rate_ref, l_target = kb.get_command()
            
            # 更新高度
            balance_controller.update_height(l_target)
            
            # 執行控制
            output = balance_controller.step(
                sim.data, sim.dt,
                v_ref=v_ref,
                yaw_rate_ref=yaw_rate_ref
            )
            
            # 記錄資料
            logger.log(output)
            
            # 模擬步進
            mujoco.mj_step(sim.model, sim.data)
            viewer.sync()
            
            # 時間同步
            elapsed = time.time() - step_start
            time.sleep(max(0, sim.dt - elapsed))
    
    # 繪製結果
    logger.plot(sim.dt)


if __name__ == "__main__":
    main()
