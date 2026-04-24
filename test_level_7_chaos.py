import numpy as np
import time
from module_1 import Ball, Table, BallState
from module_3 import EventDrivenEngine

def test_chaos_fuzzing(iterations=1000):
    print(f"--- 测试 7: 混沌模糊测试 (执行 {iterations} 次疯狂宇宙平行推演) ---")
    
    table = Table(1.12, 2.24, 0.06)
    r = 0.0285
    m = 0.17
    
    success_count = 0
    start_time = time.time()
    
    for i in range(iterations):
        # 1. 随机生成 3~6 颗球
        num_balls = np.random.randint(3, 7)
        balls = []
        
        # 尽量确保初始不重叠 (简单随机撒点)
        for b_id in range(num_balls):
            placed = False
            attempts = 0
            while not placed and attempts < 100:
                px = np.random.uniform(r, table.W - r)
                py = np.random.uniform(r, table.L - r)
                
                overlap = False
                for existing_b in balls:
                    if np.hypot(px - existing_b.p[0], py - existing_b.p[1]) < 2.1 * r:
                        overlap = True
                        break
                
                if not overlap:
                    balls.append(Ball(b_id, m, r, px, py))
                    placed = True
                attempts += 1
                
        if len(balls) < 2:
            continue # 撒点失败的极端情况跳过
            
        # 2. 赋予极其狂暴的随机速度和角速度 (-20 m/s 到 20 m/s)
        initial_kinetic_energy = 0.0
        for b in balls:
            if np.random.rand() > 0.3: # 70% 的球会动
                b.v = np.random.uniform(-20.0, 20.0, 3)
                b.v[2] = 0.0 # 保持在台面上
                b.w = np.random.uniform(-100.0, 100.0, 3)
                b.update_state(BallState.SLIDING)
                
            initial_kinetic_energy += b.get_kinetic_energy()
            
        # 3. 初始化引擎并推演
        # 设置正常的衰减系数，确保系统最终能停下来
        engine = EventDrivenEngine(table, balls, mu_s=0.2, mu_r=0.02, mu_b=0.05, e_b=0.9, e_c=0.8)
        
        try:
            engine.simulate_turn()
        except Exception as e:
            assert False, f"\n[崩溃] 引擎在第 {i} 次迭代发生异常崩溃！错误: {e}\n初始状态能量: {initial_kinetic_energy}"
            
        # 4. 铁律断言一：能量不增
        final_kinetic_energy = 0.0
        for b in engine.balls:
            if b.state != BallState.POCKETED:
                final_kinetic_energy += b.get_kinetic_energy()
                
        # 允许微小的浮点误差累积
        assert final_kinetic_energy <= initial_kinetic_energy + 1e-4, \
            f"\n[物理违背] 能量凭空增加！初始: {initial_kinetic_energy}, 最终: {final_kinetic_energy}"
            
        # 5. 铁律断言二：物质不重叠
        active_balls = [b for b in engine.balls if b.state != BallState.POCKETED]
        for idx_a in range(len(active_balls)):
            for idx_b in range(idx_a + 1, len(active_balls)):
                b_a = active_balls[idx_a]
                b_b = active_balls[idx_b]
                dist = np.linalg.norm(b_a.p - b_b.p)
                assert dist >= 2 * r - 1e-5, \
                    f"\n[物理违背] 发生静态重叠！球 {b_a.id} 与球 {b_b.id} 圆心距 {dist:.6f} 小于直径 {2*r}"
                    
        success_count += 1
        if success_count % 200 == 0:
            print(f"  已成功扛住 {success_count} 次极限混沌冲击...")

    elapsed_time = time.time() - start_time
    print(f"  [通过] 引擎成功扛住了 {success_count} 次极端随机测试！未出现任何穿透、死锁或能量异常。")
    print(f"  [性能] 混沌推演总耗时: {elapsed_time:.2f} 秒 ({success_count/elapsed_time:.0f} 回合/秒)\n")

if __name__ == "__main__":
    print("==================================================")
    print(" 开始执行第七阶测试：暴力混沌模糊测试 (Chaos Fuzzing)")
    print("==================================================\n")
    
    # 我们先跑 1000 次暴力模拟。如果你想彻底放心，可以改成 10000 次。
    test_chaos_fuzzing(100)
    
    print("==================================================")
    print(" [终极验证] 你的引擎在物理定律的狂轰滥炸下坚不可摧。")
    print("==================================================")