import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

@dataclass
class PhysicsConfig:
    """
    物理系统全局参数配置类。
    """
    mu_s: float = 0.2     # 滑动摩擦系数
    mu_r: float = 0.01    # 滚动摩擦系数
    mu_b: float = 0.05    # 球间动摩擦系数
    e_b: float = 0.95     # 球间碰撞恢复系数
    e_c: float = 0.85     # 库边碰撞恢复系数
    g: float = 9.81       # 重力加速度

    @classmethod
    def load_from_json(cls, file_path: str) -> 'PhysicsConfig':
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls(**data)

class TrajectoryLogger:
    """
    数据持久化记录器。
    用于记录每一步回合的完整物理轨迹，以供后续回放或离线强化学习 (Offline RL)。
    """
    __slots__ = ['trajectory', 'current_episode']

    def __init__(self):
        self.trajectory: List[Dict[str, Any]] = []
        self.current_episode: int = 0

    def start_episode(self, episode_idx: int):
        """
        初始化新的回合记录序列。
        """
        self.current_episode = episode_idx
        self.trajectory = []

    def log_step(self, time_stamp: float, balls: list):
        """
        记录特定时间戳下所有活动球体的状态快照。
        """
        step_data = {
            'time': float(time_stamp),
            'balls': []
        }
        for b in balls:
            if b.state != 3: # 非落袋状态
                step_data['balls'].append({
                    'id': b.id,
                    'p': [float(b.p[0]), float(b.p[1]), float(b.p[2])],
                    'v': [float(b.v[0]), float(b.v[1]), float(b.v[2])],
                    'w': [float(b.w[0]), float(b.w[1]), float(b.w[2])],
                    'state': int(b.state)
                })
        self.trajectory.append(step_data)

    def export_to_file(self, file_path: str):
        """
        将内存中的轨迹数据序列化并写入磁盘。
        """
        export_data = {
            'episode': self.current_episode,
            'frames': self.trajectory
        }
        with open(file_path, 'w') as f:
            json.dump(export_data, f, indent=2)