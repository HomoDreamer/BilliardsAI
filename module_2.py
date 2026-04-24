import numpy as np
from typing import Tuple
from module_1 import Ball, Cushion, BallState

class PhysicsSolver:
    g: float = 9.81
    EPSILON: float = 1e-7 

    @staticmethod
    def resolve_ball_collision(b1: 'Ball', b2: 'Ball', e: float, mu_b: float) -> None:
        delta_p = b2.p - b1.p
        dist = np.linalg.norm(delta_p)
        if dist < PhysicsSolver.EPSILON: return
            
        n = delta_p / dist
        r1 = b1.R * n
        r2 = -b2.R * n
        
        vp1 = b1.v + np.cross(b1.w, r1)
        vp2 = b2.v + np.cross(b2.w, r2)
        
        v_rel = vp1 - vp2
        v_rn = np.dot(v_rel, n)
        
        if v_rn <= 0: return

        m_eff = 0.5 * b1.m
        j_n_mag = -m_eff * (1.0 + e) * v_rn
        J_n = j_n_mag * n
        
        v_rt = v_rel - v_rn * n
        v_rt[2] = 0.0  
        v_rt_norm = np.linalg.norm(v_rt)
        
        J_t = np.zeros(3, dtype=np.float64)
        if v_rt_norm > PhysicsSolver.EPSILON:
            m_t = b1.m / 7.0
            j_t_req_mag = m_t * v_rt_norm
            j_t_max = mu_b * abs(j_n_mag)
            if j_t_req_mag <= j_t_max: J_t = -m_t * v_rt
            else: J_t = -j_t_max * (v_rt / v_rt_norm)
                
        J = J_n + J_t
        b1.v += J / b1.m
        b1.w += np.cross(r1, J) / b1.I
        b2.v -= J / b2.m
        b2.w += np.cross(r2, -J) / b2.I 

    @staticmethod
    def resolve_cushion_collision(b: 'Ball', c: 'Cushion', e: float, mu_c: float) -> None:
        n = c.n
        r_c = -b.R * n  
        
        v_rn = np.dot(b.v, n)
        if v_rn >= 0: return
            
        j_n_mag = -b.m * (1.0 + e) * v_rn
        J_n = j_n_mag * n
        
        v_rel = b.v + np.cross(b.w, r_c)
        v_rt = v_rel - np.dot(v_rel, n) * n
        v_rt[2] = 0.0  
        v_rt_norm = np.linalg.norm(v_rt)
        
        J_t = np.zeros(3, dtype=np.float64)
        if v_rt_norm > PhysicsSolver.EPSILON:
            m_t = (2.0 * b.m) / 7.0
            j_t_req_mag = m_t * v_rt_norm
            j_t_max = mu_c * abs(j_n_mag)
            
            if j_t_req_mag <= j_t_max: J_t = -m_t * v_rt
            else: J_t = -j_t_max * (v_rt / v_rt_norm)
                
        J = J_n + J_t
        b.v += J / b.m
        b.w += np.cross(r_c, J) / b.I

    @staticmethod
    def calculate_sliding_time(b: 'Ball', mu_s: float) -> float:
        return 0.0 # 废弃，由微步长自适应接管

    @staticmethod
    def apply_free_motion(b: 'Ball', delta_t: float, mu_s: float, mu_r: float) -> None:
        if b.state == BallState.STATIONARY or b.state == BallState.POCKETED: return

        mu_sp = 0.015 # 侧旋钻地摩擦系数
        
        # [革命核心 1：滑动阶段微步长逼近，彻底消灭抖动与击穿误差]
        if b.state == BallState.SLIDING:
            dt_step = 0.002 # 2毫秒极小步长
            t_rem = delta_t
            while t_rem > 0:
                dt = min(dt_step, t_rem)
                
                # 衰减垂直侧旋
                if abs(b.w[2]) > 1e-4:
                    dw_z = -(5.0 * mu_sp * PhysicsSolver.g) / (2.0 * b.R) * np.sign(b.w[2]) * dt
                    if abs(dw_z) > abs(b.w[2]): b.w[2] = 0.0
                    else: b.w[2] += dw_z

                v_c = b.get_contact_velocity()
                v_c_norm = np.linalg.norm(v_c)
                
                # 平滑自然过渡到纯滚动
                if v_c_norm < 1e-3: 
                    b.update_state(BallState.ROLLING)
                    break 
                    
                u_c = v_c / v_c_norm
                acc_v = -mu_s * PhysicsSolver.g * u_c
                b.p += b.v * dt + 0.5 * acc_v * (dt ** 2)
                b.v += acc_v * dt
                
                z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                acc_w = (5.0 * mu_s * PhysicsSolver.g) / (2.0 * b.R) * np.cross(z_axis, u_c)
                b.w[:2] += (acc_w * dt)[:2]
                
                t_rem -= dt
                
            delta_t = t_rem 

        if b.state == BallState.ROLLING and delta_t > 0:
            if abs(b.w[2]) > 1e-4:
                dw_z = -(5.0 * mu_sp * PhysicsSolver.g) / (2.0 * b.R) * np.sign(b.w[2]) * delta_t
                if abs(dw_z) > abs(b.w[2]): b.w[2] = 0.0
                else: b.w[2] += dw_z

            v_norm = np.linalg.norm(b.v)
            if v_norm > PhysicsSolver.EPSILON:
                u_v = b.v / v_norm
                acc_r = -mu_r * PhysicsSolver.g * u_v
                v_future = v_norm - mu_r * PhysicsSolver.g * delta_t
                
                if v_future <= 0:
                    t_stop = v_norm / (mu_r * PhysicsSolver.g)
                    b.p += b.v * t_stop + 0.5 * acc_r * (t_stop ** 2)
                    b.v.fill(0.0)
                    b.w[:2] = 0.0 
                    b.update_state(BallState.STATIONARY)
                else:
                    b.p += b.v * delta_t + 0.5 * acc_r * (delta_t ** 2)
                    b.v += acc_r * delta_t
                    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    w_xy = np.cross(z_axis, b.v) / b.R
                    # [革命核心 2：绝对禁止覆盖 Z 轴侧旋]
                    b.w[0] = w_xy[0]
                    b.w[1] = w_xy[1]