import os
import json
import numpy as np
from module_1 import Ball, BallState
from module_6 import RobustnessController
from module_8 import TrajectoryLogger

def test_robustness_controller():
    print("--- 测试 1: 数值稳定器 (速度截断与重叠分离) ---")
    rc = RobustnessController()
    
    # 1.1 速度截断测试
    b_creep = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    # 赋予一个极小速度 (低于默认的 epsilon_v = 1e-5)
    b_creep.v = np.array([1e-6, -5e-7, 0.0], dtype=np.float64) 
    
    v_trunc, w_trunc = rc.truncate_velocity(b_creep.v, b_creep.w)
    
    assert np.linalg.norm(v_trunc) == 0.0, "极小速度未能成功截断，会引发无穷蠕动！"
    print("  [通过] 速度截断防御机制正常。")

    # 1.2 初始重叠穿透分离测试
    # b1 和 b2 都是 0.17kg，半径 0.0285 (直径 0.057)
    b1 = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    # 故意放置在 0.53，此时两球圆心距仅为 0.03，发生了严重的物理重叠 (0.03 < 0.057)
    b2 = Ball(2, mass=0.17, radius=0.0285, pos_x=0.53, pos_y=0.5)
    
    rc.resolve_penetration(b1, b2)
    
    dist_after = np.linalg.norm(b1.p - b2.p)
    expected_dist = b1.R + b2.R
    
    print(f"  分离后圆心距: {dist_after:.6f} m (理论安全距离: {expected_dist:.6f} m)")
    
    # 因为质量相同，b1 应该向左移动 0.0135，b2 向右移动 0.0135
    assert abs(b1.p[0] - (0.5 - 0.0135)) < 1e-6, f"b1 分离位移错误: {b1.p[0]}"
    assert abs(b2.p[0] - (0.53 + 0.0135)) < 1e-6, f"b2 分离位移错误: {b2.p[0]}"
    assert dist_after >= expected_dist - 1e-6, "穿透分离不彻底！"
    print("  [通过] 穿透强制分离机制正常，位移补偿按质量分配正确。\n")

def test_trajectory_logger():
    print("--- 测试 2: 轨迹记录器与离线数据流 (JSON 序列化) ---")
    logger = TrajectoryLogger()
    logger.start_episode(episode_idx=101)
    
    # 构造一个测试球体快照
    b1 = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    b1.v = np.array([1.5, -0.5, 0.0], dtype=np.float64)
    b1.w = np.array([0.0, 0.0, 10.0], dtype=np.float64)
    b1.update_state(BallState.SLIDING)
    
    # 记录一帧
    logger.log_step(time_stamp=0.15, balls=[b1])
    
    test_file_path = "test_trajectory.json"
    logger.export_to_file(test_file_path)
    
    # 断言文件生成并校验内容解析
    assert os.path.exists(test_file_path), "JSON 文件未成功生成！"
    
    with open(test_file_path, 'r') as f:
        data = json.load(f)
        
    print(f"  序列化 JSON 结构片段: {str(data)[:100]}...")
        
    assert data['episode'] == 101, "回合 ID 记录错误！"
    assert len(data['frames']) == 1, "帧数记录错误！"
    
    frame = data['frames'][0]
    assert abs(frame['time'] - 0.15) < 1e-6, "时间戳精度丢失！"
    
    ball_data = frame['balls'][0]
    assert ball_data['state'] == 1, "枚举状态转化整型错误！"
    assert isinstance(ball_data['v'], list) and len(ball_data['v']) == 3, "Numpy 数组序列化结构错误！"
    assert abs(ball_data['v'][0] - 1.5) < 1e-6, "速度向量数据篡改！"
    
    print("  [通过] Numpy 内存状态完整映射到 JSON，离线数据流就绪。\n")
    
    # 清理测试产生的临时文件
    if os.path.exists(test_file_path):
        os.remove(test_file_path)

if __name__ == "__main__":
    print("==================================================")
    print(" 开始执行第四阶测试：数值容错与外围数据流 (Level 4)")
    print("==================================================\n")
    
    test_robustness_controller()
    test_trajectory_logger()
    
    print("==================================================")
    print(" [全部通过] 外围生态模块质检完成！")
    print("==================================================")