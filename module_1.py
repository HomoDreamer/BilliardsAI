import numpy as np
from enum import IntEnum
from typing import List, Dict, Tuple, Any

class BallState(IntEnum):
    """
    台球离散物理运动状态。
    枚举值用于事件驱动主循环(Event-Driven Loop)中的相变条件分支。
    """
    STATIONARY = 0  # 绝对静止 (v=0, w=0)
    SLIDING = 1     # 相对滑动 (||v_c|| > 0)
    ROLLING = 2     # 纯滚动 (||v_c|| == 0 且 ||v|| > 0)
    POCKETED = 3    # 已落袋 (移出物理碰撞树计算)

class Ball:
    """
    台球物理实体。
    使用 __slots__ 静态化属性分配，提升实例化速度并降低高频调用时的内存开销。
    """
    __slots__ = ['id', 'm', 'R', 'I', 'p', 'v', 'w', 'state']

    def __init__(self, ball_id: int, mass: float, radius: float, pos_x: float, pos_y: float):
        # 1. 物理参数边界防御断言
        assert mass > 0.0, f"Ball {ball_id} mass must be strictly positive."
        assert radius > 0.0, f"Ball {ball_id} radius must be strictly positive."
        
        self.id: int = ball_id
        self.m: float = float(mass)
        self.R: float = float(radius)
        
        # 2. 实心均质球体主转动惯量: I = (2/5) * m * R^2
        self.I: float = 0.4 * self.m * (self.R ** 2)
        
        # 3. 三维动力学状态张量初始化 (统一使用 np.float64 保证数值精度)
        # 位置向量 p: [x, y, z]，未落袋时 z 坐标严格等于半径 R
        self.p: np.ndarray = np.array([pos_x, pos_y, self.R], dtype=np.float64)
        # 线速度向量 v: [v_x, v_y, v_z]
        self.v: np.ndarray = np.zeros(3, dtype=np.float64)
        # 角速度向量 w: [w_x, w_y, w_z]
        self.w: np.ndarray = np.zeros(3, dtype=np.float64)
        
        self.state: BallState = BallState.STATIONARY

    def get_contact_velocity(self) -> np.ndarray:
        """
        计算球体底部与台面接触点的相对滑动速度向量 v_c。
        数学公式: \vec{v}_c = \vec{v} + \vec{\omega} \times \vec{r}_c
        其中 \vec{r}_c = (0, 0, -R)^T
        """
        r_c = np.array([0.0, 0.0, -self.R], dtype=np.float64)
        return self.v + np.cross(self.w, r_c)

    def get_kinetic_energy(self) -> float:
        """
        计算当前球体的总动能，用于在事件驱动主循环中进行全局能量守恒校验。
        数学公式: E_k = \frac{1}{2} m \|\vec{v}\|^2 + \frac{1}{2} I \|\vec{\omega}\|^2
        """
        translational_ke = 0.5 * self.m * np.dot(self.v, self.v)
        rotational_ke = 0.5 * self.I * np.dot(self.w, self.w)
        return float(translational_ke + rotational_ke)

    def to_state_vector(self) -> np.ndarray:
        """
        提取 MDP 状态空间所需的核心观测数据。
        """
        # 返回 [x, y, is_active]
        is_active = 0.0 if self.state == BallState.POCKETED else 1.0
        return np.array([self.p[0], self.p[1], is_active], dtype=np.float64)

    def load_snapshot(self, state_dict: Dict[str, Any]) -> None:
        """
        反序列化物理状态，用于强化学习 Env 的 reset() 和轨迹回放。
        """
        self.p = np.array(state_dict['p'], dtype=np.float64)
        self.v = np.array(state_dict['v'], dtype=np.float64)
        self.w = np.array(state_dict['w'], dtype=np.float64)
        self.state = BallState(state_dict['state'])

    def update_state(self, state_enum: BallState) -> None:
        """
        更新球体的离散运动状态。
        """
        self.state = state_enum

class Cushion:
    """
    平直橡胶库边实体。
    抽象为欧几里得空间中质量与惯量无穷大的直线边界。
    """
    __slots__ = ['id', 'n', 'd']

    def __init__(self, cushion_id: str, normal_x: float, normal_y: float, distance_from_origin: float):
        self.id: str = cushion_id
        # 法向量 n: [n_x, n_y, n_z]，z 分量恒为 0
        n_raw = np.array([normal_x, normal_y, 0.0], dtype=np.float64)
        norm_val = np.linalg.norm(n_raw)
        assert norm_val > 0, f"Cushion {cushion_id} normal vector cannot be zero."
        
        # 强制单位化，确保后续点到直线距离计算的代数正确性
        self.n: np.ndarray = n_raw / norm_val
        # 直线方程截距 d。方程标准形: \vec{n} \cdot \vec{p} + d = 0
        self.d: float = float(distance_from_origin)

    def signed_distance(self, p: np.ndarray) -> float:
        """
        计算空间内任意点 p 到该库边平面的有向距离。
        用于 CCD 中的穿透检测。
        """
        return float(np.dot(self.n, p) + self.d)

class Pocket:
    """
    固定袋角实体。
    抽象为欧几里得空间中质量与惯量无穷大的圆柱形检测域。
    """
    __slots__ = ['id', 'p', 'r_jaw']

    def __init__(self, pocket_id: str, pos_x: float, pos_y: float, radius: float):
        assert radius > 0.0, f"Pocket {pocket_id} radius must be positive."
        self.id: str = pocket_id
        # 袋角中心坐标
        self.p: np.ndarray = np.array([pos_x, pos_y, 0.0], dtype=np.float64)
        self.r_jaw: float = float(radius)

class Table:
    """
    物理运算工作台实体。
    负责初始化、管理和校验几何边界（库边集合与袋角集合）。
    """
    __slots__ = ['W', 'L', 'cushions', 'pockets']

    def __init__(self, width: float, length: float, pocket_radius: float):
        assert width > 0.0 and length > 0.0, "Table dimensions must be strictly positive."
        self.W: float = float(width)
        self.L: float = float(length)
        
        # 构建 4 条基础直库边。法向量严格指向台面内部 (playable area)
        self.cushions: List[Cushion] = [
            Cushion("Bottom", 0.0, 1.0, 0.0),                  # 底库: y = 0, n = (0, 1)
            Cushion("Top",    0.0, -1.0, self.L),              # 顶库: y = L, n = (0, -1), d = L
            Cushion("Left",   1.0, 0.0, 0.0),                  # 左库: x = 0, n = (1, 0)
            Cushion("Right", -1.0, 0.0, self.W)                # 右库: x = W, n = (-1, 0), d = W
        ]
        
        # 构建 6 个判定袋角 (假设分布于标准球台的顶点与长边中点)
        self.pockets: List[Pocket] = [
            Pocket("BL", 0.0, 0.0, pocket_radius),             # Bottom-Left
            Pocket("BR", self.W, 0.0, pocket_radius),          # Bottom-Right
            Pocket("ML", 0.0, self.L / 2.0, pocket_radius),    # Middle-Left
            Pocket("MR", self.W, self.L / 2.0, pocket_radius), # Middle-Right
            Pocket("TL", 0.0, self.L, pocket_radius),          # Top-Left
            Pocket("TR", self.W, self.L, pocket_radius)        # Top-Right
        ]

    def is_out_of_bounds(self, p: np.ndarray, tolerance: float = 1e-6) -> bool:
        """
        验证给定坐标是否脱离了有效物理几何边界（发生异常飞出）。
        利用极小量 tolerance 进行浮点数容差防御。
        """
        return (p[0] < -tolerance or p[0] > self.W + tolerance or
                p[1] < -tolerance or p[1] > self.L + tolerance)