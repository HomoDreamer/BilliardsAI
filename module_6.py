import numpy as np
from typing import Tuple
# 假设导入了 Ball, Table 等实体类
from module_1 import Ball, Table

class RobustnessController:
    """
    数值稳定器。
    处理浮点数截断误差引起的微观穿透与事件死循环。
    """
    __slots__ = ['epsilon_p', 'epsilon_v', 'epsilon_t', 'max_events_per_step']

    def __init__(self):
        # 空间位置容差 (米)
        self.epsilon_p: float = 1e-6
        # 速度截断容差 (米/秒)
        self.epsilon_v: float = 1e-5
        # 最小时间推进步长 (秒)
        self.epsilon_t: float = 1e-8
        # 单次回合允许的最大物理事件数量，超出判定为 Sinkhole
        self.max_events_per_step: int = 5000 

    def truncate_velocity(self, v: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        截断极小速度。消除由于浮点误差导致的永久蠕动现象。
        """
        if np.linalg.norm(v) < self.epsilon_v:
            v.fill(0.0)
        if np.linalg.norm(w) < self.epsilon_v:
            w.fill(0.0)
        return v, w

    def resolve_penetration(self, b1: 'Ball', b2: 'Ball') -> None:
        """
        强制位置分离。
        当 CCD 预测失效，两球发生物理重叠时调用，基于质量比例平移坐标。
        分离向量 \vec{d}_{sep} = (2R - \|\vec{p}_1 - \vec{p}_2\|) \frac{\vec{p}_1 - \vec{p}_2}{\|\vec{p}_1 - \vec{p}_2\|}
        """
        delta_p = b1.p - b2.p
        dist = np.linalg.norm(delta_p)
        penetration_depth = (b1.R + b2.R) - dist
        
        if penetration_depth > self.epsilon_p:
            n = delta_p / dist if dist > self.epsilon_p else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            
            # 按质量反比分配位移补偿
            total_mass = b1.m + b2.m
            shift_b1 = (b2.m / total_mass) * penetration_depth * n
            shift_b2 = -(b1.m / total_mass) * penetration_depth * n
            
            b1.p += shift_b1
            b2.p += shift_b2

    def check_sinkhole(self, event_count: int) -> bool:
        """
        监控事件循环总数。若触发死循环阈值，外部主循环应强制清零所有活动球体动量。
        """
        return event_count > self.max_events_per_step