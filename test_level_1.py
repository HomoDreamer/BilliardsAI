import numpy as np
import copy

# 导入底层物理数据结构与解析求解器
from module_1 import Ball, BallState
from module_2 import PhysicsSolver

def test_momentum_conservation():
    print("--- 测试 1: 单次碰撞的线动量守恒 ---")
    # 初始化两颗球
    b1 = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    b2 = Ball(2, mass=0.17, radius=0.0285, pos_x=0.53, pos_y=0.52) # 故意设置偏心非对心碰撞
    
    # 赋予 b1 初始线速度，b2 静止
    b1.v = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    b2.v = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    
    # 记录系统初始总动量: P_init = m1*v1 + m2*v2
    P_init = b1.m * b1.v + b2.m * b2.v
    print(f"  碰撞前总动量: {P_init}")
    
    # 执行碰撞算子 (弹性系数 e=1.0, 摩擦系数 mu_b=0.0 排除切向干扰)
    PhysicsSolver.resolve_ball_collision(b1, b2, e=1.0, mu_b=0.0)
    
    # 计算碰撞后总动量: P_final = m1*v1' + m2*v2'
    P_final = b1.m * b1.v + b2.m * b2.v
    print(f"  碰撞后总动量: {P_final}")
    
    # 断言：动量向量差的 L2 范数必须小于浮点误差极限
    diff_norm = np.linalg.norm(P_final - P_init)
    assert diff_norm < 1e-7, f"动量守恒被打破！偏差: {diff_norm}"
    print(f"  [通过] 动量守恒断言成功 (误差: {diff_norm:.2e})\n")


def test_kinetic_energy_conservation():
    print("--- 测试 2: 理想状态下的动能守恒 ---")
    b1 = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    b2 = Ball(2, mass=0.17, radius=0.0285, pos_x=0.54, pos_y=0.51)
    
    # 赋予初始速度与强烈的初始角速度（自旋）
    b1.v = np.array([2.0, 1.0, 0.0], dtype=np.float64)
    b1.w = np.array([0.0, 0.0, 50.0], dtype=np.float64)
    b2.v = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    
    # 记录初始系统总动能: E_k = 0.5 * m * ||v||^2 + 0.5 * I * ||w||^2
    Ek_init = b1.get_kinetic_energy() + b2.get_kinetic_energy()
    print(f"  碰撞前总动能: {Ek_init:.6f} J")
    
    # 理想弹性碰撞 (e=1.0)，且带有极其轻微的球间摩擦 (mu_b=0.01) 触发齿轮效应
    PhysicsSolver.resolve_ball_collision(b1, b2, e=1.0, mu_b=0.01)
    
    Ek_final = b1.get_kinetic_energy() + b2.get_kinetic_energy()
    print(f"  碰撞后总动能: {Ek_final:.6f} J")
    
    # 由于存在球间摩擦 mu_b，切向滑动摩擦力会做负功，系统总动能必然衰减
    # 但如果设 e=1.0 且 mu_b=0.0，则应该严格相等
    diff = Ek_init - Ek_final
    assert diff >= -1e-7, f"动能异常增加！产生了虚假能量: {-diff:.2e} J"
    print(f"  [通过] 动能无异常跃升，耗散断言成功 (摩擦力耗散动能: {diff:.2e} J)\n")


def test_kinematic_continuity():
    print("--- 测试 3: 常微分方程积分相变点连续性 ---")
    # 创建一个具有强烈高低杆（大 w_x，小 v_y）的滑动球
    b_pristine = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    b_pristine.v = np.array([0.0, 0.1, 0.0], dtype=np.float64)
    b_pristine.w = np.array([100.0, 0.0, 0.0], dtype=np.float64)
    b_pristine.state = BallState.SLIDING
    
    # 计算滑动相变点时间 (t_roll)
    mu_s = 0.2
    t_roll = PhysicsSolver.calculate_sliding_time(b_pristine, mu_s)
    print(f"  理论滑动终止相变时间: t_roll = {t_roll:.6f} 秒")
    
    # 模拟在相变点前 1 微秒的演化状态
    b_before = copy.deepcopy(b_pristine)
    t_before = t_roll - 1e-6
    PhysicsSolver.apply_free_motion(b_before, t_before, mu_s, mu_r=0.01)
    
    # 模拟在相变点后 1 微秒的演化状态 (跨越了 SLIDING 到 ROLLING 的常微分方程边界)
    b_after = copy.deepcopy(b_pristine)
    t_after = t_roll + 1e-6
    PhysicsSolver.apply_free_motion(b_after, t_after, mu_s, mu_r=0.01)
    
    v_diff = np.linalg.norm(b_after.v - b_before.v)
    w_diff = np.linalg.norm(b_after.w - b_before.w)
    print(f"  跨越相变点前后线速度跳变幅度: {v_diff:.2e} m/s")
    print(f"  跨越相变点前后角速度跳变幅度: {w_diff:.2e} rad/s")
    
    # 断言：由于速度曲线是绝对连续的（只是导数/加速度 a 在相变点发生阶跃），
    # 经过极小时间 \Delta t = 2e-6，速度的变化量必须极小。
    assert v_diff < 1e-3, f"解析积分在相变点发生断层！线速度突变: {v_diff}"
    assert w_diff < 1e-3, f"解析积分在相变点发生断层！角速度突变: {w_diff}"
    print(f"  [通过] 常微分方程分段解析积分在相变点 C0 连续性测试成功\n")

if __name__ == "__main__":
    print("==================================================")
    print(" 开始执行第一阶物理核心算子断言 (Level 1 Assertions)")
    print("==================================================\n")
    
    test_momentum_conservation()
    test_kinetic_energy_conservation()
    test_kinematic_continuity()
    
    print("==================================================")
    print(" [全部通过] 底层物理代数映射严密，无拓扑或符号错误！")
    print("==================================================")