import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, List

# 假设已导入前面的模块
from module_1 import Ball, Table, BallState
from module_3 import EventDrivenEngine

class BilliardEnv(gym.Env):
    """
    基于 Gymnasium 标准的连续动作空间台球强化学习环境。
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, num_balls: int = 2, max_steps: int = 50):
        super().__init__()
        
        self.num_balls = num_balls
        self.max_steps = max_steps
        self.current_step = 0
        
        # 物理常量与台面几何初始化 (标准美式九球尺寸)
        self.W = 1.12
        self.L = 2.24
        self.R = 0.0285  # 球半径 28.5mm
        self.m = 0.17    # 球质量 170g
        self.table = Table(self.W, self.L, pocket_radius=0.06)
        
        # 动作空间：5维连续向量 [-1, 1]^5 -> [yaw, pitch, force, side_spin, top_spin]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        
        # 状态空间：每颗球包含 [x, y, is_active]，映射到 [-1, 1]
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(num_balls * 3,), dtype=np.float32)
        
        self.balls: List[Ball] = []
        self.engine: EventDrivenEngine = None

    def _get_obs(self) -> np.ndarray:
        """
        提取并归一化全网状态向量。
        """
        obs = np.zeros(self.num_balls * 3, dtype=np.float32)
        for i, b in enumerate(self.balls):
            # 归一化位置到 [-1, 1]
            norm_x = (2.0 * b.p[0] / self.W) - 1.0
            norm_y = (2.0 * b.p[1] / self.L) - 1.0
            is_active = 1.0 if b.state != BallState.POCKETED else 0.0
            
            obs[i*3 : i*3+3] = [norm_x, norm_y, is_active]
        return obs

    def reset(self, seed: int = None, options: Dict[str, Any] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        回合重置：生成无重叠的初始球堆分布。
        """
        super().reset(seed=seed)
        self.current_step = 0
        self.balls = []
        
        # 母球 (ID=0) 固定或随机放置在开球线后
        cue_ball = Ball(0, self.m, self.R, self.W / 2.0, self.L / 4.0)
        self.balls.append(cue_ball)
        
        # 随机放置目标球，执行欧氏距离防重叠校验
        for i in range(1, self.num_balls):
            while True:
                px = self.np_random.uniform(self.R, self.W - self.R)
                py = self.np_random.uniform(self.L / 2.0, self.L - self.R)
                
                # 校验重叠: ||p_i - p_j|| > 2R
                overlap = False
                for existing_ball in self.balls:
                    dist = np.hypot(px - existing_ball.p[0], py - existing_ball.p[1])
                    if dist < 2.2 * self.R:  # 预留 10% 容差
                        overlap = True
                        break
                if not overlap:
                    self.balls.append(Ball(i, self.m, self.R, px, py))
                    break
                    
        # 初始化物理引擎
        self.engine = EventDrivenEngine(
            table=self.table, balls=self.balls, 
            mu_s=0.2, mu_r=0.01, mu_b=0.05, e_b=0.95, e_c=0.8
        )
        
        return self._get_obs(), {}

    def _apply_action_to_cue_ball(self, action: np.ndarray) -> None:
        """
        将网络输出的动作映射为三维物理冲量并注入母球。
        """
        yaw = action[0] * np.pi                              # 水平击球角 \alpha \in [-\pi, \pi]
        pitch = ((action[1] + 1.0) / 2.0) * (np.pi * 80/180) # 俯仰角 \theta \in [0, 80度]
        force_mag = ((action[2] + 1.0) / 2.0) * 5.0          # 冲量标量 J \in [0, 5.0] N*s
        
        # --- 核心修改：三维随体坐标系修正 ---
        # 击球点偏移 a(左右), b(上下), c(纵深)
        a = action[3] * self.R
        b = action[4] * self.R
        
        # 防滑杆物理约束: a^2 + b^2 <= (0.8R)^2
        r_sq = a**2 + b**2
        max_r_sq = (0.8 * self.R)**2
        if r_sq > max_r_sq:
            scale = np.sqrt(max_r_sq / r_sq)
            a *= scale
            b *= scale
            
        c_depth = np.sqrt(self.R**2 - a**2 - b**2)
        
        # 构建世界坐标系下的冲量方向 (遵循右手系：X向右，Y向上，Z垂直台面朝上)
        dir_vec = np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), -np.sin(pitch)])
        J_vec = force_mag * dir_vec
        
        # 随体坐标系到世界坐标系的严格映射：
        # 击球点在局部坐标系下：纵深是-X，左右是-Y (右手系中右侧对应Y轴负方向)，上下是Z
        r_hit_local = np.array([-c_depth, -a, b])
        r_hit_world = np.array([
            r_hit_local[0]*np.cos(yaw) - r_hit_local[1]*np.sin(yaw),
            r_hit_local[0]*np.sin(yaw) + r_hit_local[1]*np.cos(yaw),
            r_hit_local[2]
        ])
        
        # 注入初始状态：平动动量与定点转动角动量
        cue_ball = self.balls[0]
        cue_ball.v = J_vec / cue_ball.m
        cue_ball.w = np.cross(r_hit_world, J_vec) / cue_ball.I
        # ----------------------------------------
        
        if np.linalg.norm(cue_ball.v) > 1e-6:
            cue_ball.state = BallState.SLIDING

    def _calculate_reward(self, pre_state: np.ndarray, post_state: np.ndarray) -> Tuple[float, bool]:
        """
        计算单步奖励并判断回合是否结束。
        直接基于实体状态判断，支持动态球数。
        """
        reward = 0.0
        terminated = False
        
        cue_ball = self.balls[0]
        # 假设索引 1 的球为当前目标球 (可扩展为基于规则的目标球检测)
        target_ball = self.balls[1] 
        
        # 1. 目标球落袋检测
        if target_ball.state == BallState.POCKETED:
            reward += 10.0
            terminated = True
        else:
            # 距离塑形奖励
            dist = np.linalg.norm(cue_ball.p[:2] - target_ball.p[:2])
            reward += np.exp(-5.0 * dist) * 0.1
            
        # 2. 母球洗袋检测
        if cue_ball.state == BallState.POCKETED:
            reward -= 5.0
            terminated = True
            
        return float(reward), terminated

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        pre_obs = self._get_obs()
        
        # 1. 注入动作
        self._apply_action_to_cue_ball(action)
        
        # 2. 阻塞执行物理主循环
        self.engine.simulate_turn()
        
        # (已删除此处的 3. 处理落袋逻辑)
        
        # 3. 结算
        post_obs = self._get_obs()
        reward, terminated = self._calculate_reward(pre_obs, post_obs)
        
        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        
        return post_obs, reward, terminated, truncated, {}