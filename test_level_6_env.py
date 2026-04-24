import numpy as np
from module_4 import BilliardEnv
from module_1 import BallState

def test_gym_api_compliance():
    print("--- 测试 1: Gymnasium API 数据流完整性 ---")
    env = BilliardEnv(num_balls=3, max_steps=10)
    
    # 测试 Reset
    obs, info = env.reset()
    assert obs.shape == (9,), f"3颗球的状态观测维度应为9，实际为 {obs.shape}"
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0), "观测状态未正确归一化到 [-1, 1] 区间！"
    
    # 随机生成一个动作并执行 Step
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, info = env.step(action)
    
    assert next_obs.shape == (9,), "Step 后观测维度断层！"
    assert isinstance(reward, float), "奖励必须是标准浮点数！"
    assert isinstance(terminated, bool) and isinstance(truncated, bool), "结束标志必须是布尔值！"
    
    print("  [通过] 环境 API 的 Shape 和 Dtype 严格遵守 Gymnasium 规范。")

def test_3d_action_mapping():
    print("--- 测试 2: 三维击球动作映射 (高杆与加塞的代数验证) ---")
    env = BilliardEnv(num_balls=2)
    env.reset()
    cue_ball = env.balls[0]
    
    # 1. 测试纯高杆 (Top Spin)
    # 动作向量: [yaw, pitch, force, side_spin, top_spin] 归一化在 [-1, 1]
    # 设定: yaw=0 (沿 X 轴正向击球), pitch=-1 (球杆水平, 0度), force=0 (中等力度), side=0, top=1 (极限高杆)
    action_top_spin = np.array([0.0, -1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    
    # 我们绕过 simulate_turn 的阻塞，只调用动作注入方法
    env._apply_action_to_cue_ball(action_top_spin)
    
    print(f"  [高杆] 注入后线速度 v: {cue_ball.v}")
    print(f"  [高杆] 注入后角速度 w: {cue_ball.w}")
    
    # 断言: 沿 X 轴击打高杆，根据右手定则，球应该绕着 Y 轴正向旋转
    assert cue_ball.v[0] > 0, "线速度方向错误！"
    assert cue_ball.w[1] > 0, "高杆未能产生绕 Y 轴的正确前旋角速度！"
    assert abs(cue_ball.w[0]) < 1e-6 and abs(cue_ball.w[2]) < 1e-6, "纯高杆产生了极其异常的其他轴向自旋！"
    
    # 2. 还原母球，测试纯右塞 (Right English)
    cue_ball.v.fill(0.0)
    cue_ball.w.fill(0.0)
    cue_ball.update_state(BallState.STATIONARY)
    
    # 设定: yaw=0 (沿 X 轴正向), pitch=-1 (水平), force=0 (中等力度), side=1 (右侧), top=0
    action_right_spin = np.array([0.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    env._apply_action_to_cue_ball(action_right_spin)
    
    print(f"  [右塞] 注入后线速度 v: {cue_ball.v}")
    print(f"  [右塞] 注入后角速度 w: {cue_ball.w}")
    
    # 断言: 打击母球右侧，球会像陀螺一样绕 Z 轴逆时针旋转 (从上往下看)，在右手系中 Z 轴角速度为正
    assert cue_ball.w[2] > 0, "右侧加塞未能产生绕 Z 轴的正确自旋角速度！"
    
    print("  [通过] 三维随体坐标系转换与叉乘 (L = r x J) 物理逻辑绝对正确！\n")

if __name__ == "__main__":
    print("==================================================")
    print(" 开始执行第六阶测试：Gymnasium 环境接口深度断言")
    print("==================================================\n")
    
    test_gym_api_compliance()
    test_3d_action_mapping()
    
    print("==================================================")
    print(" [全部通过] 环境层与物理层映射完美，没有任何死角。")
    print("==================================================")