"""
Dynamics Model using Pinocchio
==============================
使用 Pinocchio 計算機器人動力學參數。
"""

import numpy as np
import pinocchio


class DynamicsModel:
    """Pinocchio 動力學模型封裝"""
    
    def __init__(self, urdf_path: str, wheel_links: tuple = ("L_wheel", "R_wheel")):
        self.urdf_path = urdf_path
        self.wheel_links = wheel_links
        self._model = None
        self._data = None
        self._load_model()
        
    def _load_model(self):
        """載入 URDF 模型並移除輪子質量"""
        self._model = pinocchio.buildModelFromUrdf(
            self.urdf_path, 
            pinocchio.JointModelFreeFlyer()
        )
        
        # 移除輪子質量（用於質心計算）
        for link in self.wheel_links:
            fid = self._model.getFrameId(link)
            jid = self._model.frames[fid].parentJoint
            inertia = self._model.inertias[jid]
            self._model.inertias[jid] = pinocchio.Inertia(
                0.0, inertia.lever, inertia.inertia
            )
        
        self._data = self._model.createData()
        
    def compute_l(self, joint_angles: np.ndarray, verbose: bool = False) -> float:
        """
        計算質心到輪軸的距離 l
        
        Parameters
        ----------
        joint_angles : np.ndarray
            關節角度 [hip_L, knee_L, wheel_L, hip_R, knee_R, wheel_R]
        verbose : bool
            是否輸出詳細資訊
            
        Returns
        -------
        float
            質心到輪軸的距離 (在 sagittal plane)
        """
        # 建構廣義座標
        q = self._build_configuration(joint_angles)
        
        # 前向運動學
        pinocchio.forwardKinematics(self._model, self._data, q)
        pinocchio.updateFramePlacements(self._model, self._data)
        
        # 計算質心
        com = pinocchio.centerOfMass(self._model, self._data, q)
        
        # 取輪軸中點
        p_axle = self._get_axle_center()
        
        # 計算 sagittal plane 上的距離
        delta = com - p_axle
        l = np.linalg.norm(delta[[0, 2]])  # x-z plane
        
        if verbose:
            self._print_info(joint_angles, com, p_axle, l)
            
        return l
    
    def _build_configuration(self, joint_angles: np.ndarray) -> np.ndarray:
        """建構完整的廣義座標向量"""
        nq = self._model.nq
        q = np.zeros(nq)
        
        # base: position (0,0,0) + quaternion (1,0,0,0)
        q[0:7] = np.array([0, 0, 0, 1, 0, 0, 0])
        
        # joint angles
        q[7:7 + len(joint_angles)] = joint_angles
        
        return q
    
    def _get_axle_center(self) -> np.ndarray:
        """取得左右輪軸中點"""
        pL = self._data.oMf[self._model.getFrameId(self.wheel_links[0])].translation
        pR = self._data.oMf[self._model.getFrameId(self.wheel_links[1])].translation
        return 0.5 * (pL + pR)
    
    def _print_info(self, angles, com, p_axle, l):
        """輸出詳細資訊"""
        print("\n===== Pinocchio COM / axle info =====")
        print(f"angles = {angles}")
        print(f"COM = {com}")
        print(f"Axle center = {p_axle}")
        print(f"Computed l = {l:.4f}")
        print("====================================\n")
        
    @property
    def model(self):
        return self._model
    
    @property
    def data(self):
        return self._data
