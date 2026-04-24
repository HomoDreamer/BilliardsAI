import time
import heapq
import numpy as np

from module_1 import BallState
from module_2 import PhysicsSolver
from module_3 import EventType
from module_4 import BilliardEnv
from module_7 import Renderer

def simulate_and_render(env: BilliardEnv, renderer: Renderer, playback_speed: float = 0.25):
    engine = env.engine
    engine.current_time = 0.0
    engine.event_queue.clear()
    for b in engine.balls: engine._predict_events_for_ball(b)

    render_time = 0.0
    render_dt_phys = (1.0 / renderer.fps) * playback_speed
    event_count = 0

    while engine.event_queue:
        event_count += 1
        if event_count > 8000: break

        event = heapq.heappop(engine.event_queue)
        if engine.update_counts[event.b1.id] != event.v1: continue
        if event.b2 and engine.update_counts[event.b2.id] != event.v2: continue
        if event.t - engine.current_time < 0: continue

        while render_time < event.t:
            delta_t_render = render_time - engine.current_time
            if delta_t_render > 0:
                saved_states = {b.id: (b.p.copy(), b.v.copy(), b.w.copy(), b.state) for b in engine.balls}
                for b in engine.balls: PhysicsSolver.apply_free_motion(b, delta_t_render, engine.mu_s, engine.mu_r)
                renderer.render_frame(engine.balls)
                for b in engine.balls:
                    p, v, w, state = saved_states[b.id]
                    b.p = p; b.v = v; b.w = w; b.state = state
            else:
                renderer.render_frame(engine.balls)
            render_time += render_dt_phys

        delta_t_phys = event.t - engine.current_time
        if delta_t_phys > 1e-9:
            for b in engine.balls: PhysicsSolver.apply_free_motion(b, delta_t_phys, engine.mu_s, engine.mu_r)
            engine.current_time = event.t

        for b in [event.b1, event.b2]:
            if b is not None and b.state not in (BallState.STATIONARY, BallState.POCKETED):
                if np.linalg.norm(b.v) < 1e-4: b.v.fill(0.0)
                if np.linalg.norm(b.w) < 1e-4: b.w.fill(0.0)

        if event.event_type in (EventType.BALL_BALL, EventType.BALL_CUSHION, EventType.BALL_POCKET):
            renderer.render_frame(engine.balls)

        if event.event_type == EventType.BALL_BALL and event.b2 is not None:
            dist = np.linalg.norm(event.b1.p - event.b2.p)
            if dist > event.b1.R + event.b2.R + 2e-3: 
                engine.update_counts[event.b1.id] += 1; engine.update_counts[event.b2.id] += 1
                engine._predict_events_for_ball(event.b1); engine._predict_events_for_ball(event.b2); continue

            PhysicsSolver.resolve_ball_collision(event.b1, event.b2, engine.e_b, engine.mu_b)
            for b in (event.b1, event.b2):
                if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
            engine.update_counts[event.b1.id] += 1; engine.update_counts[event.b2.id] += 1
            engine._predict_events_for_ball(event.b1); engine._predict_events_for_ball(event.b2)

        elif event.event_type == EventType.BALL_CUSHION and event.cushion is not None:
            dist = np.dot(event.b1.p, event.cushion.n) + event.cushion.d
            if dist > event.b1.R + 2e-3: 
                engine.update_counts[event.b1.id] += 1; engine._predict_events_for_ball(event.b1); continue

            PhysicsSolver.resolve_cushion_collision(event.b1, event.cushion, engine.e_c, engine.mu_s)
            if np.linalg.norm(event.b1.v) > 1e-6 or np.linalg.norm(event.b1.w) > 1e-6: event.b1.update_state(BallState.SLIDING)
            else: event.b1.update_state(BallState.STATIONARY); event.b1.v.fill(0.0); event.b1.w.fill(0.0)
            engine.update_counts[event.b1.id] += 1; engine._predict_events_for_ball(event.b1)

        elif event.event_type == EventType.BALL_POCKET and event.pocket is not None:
            dist = np.hypot(event.b1.p[0] - event.pocket.p[0], event.b1.p[1] - event.pocket.p[1])
            if dist > event.pocket.r_jaw + 2e-3: 
                engine.update_counts[event.b1.id] += 1; engine._predict_events_for_ball(event.b1); continue

            event.b1.update_state(BallState.POCKETED); event.b1.v.fill(0.0); event.b1.w.fill(0.0)
            event.b1.p = np.array([-10.0, -10.0, -10.0], dtype=np.float64)
            engine.update_counts[event.b1.id] += 1

        elif event.event_type == EventType.STATE_TRANSITION:
            engine.update_counts[event.b1.id] += 1; engine._predict_events_for_ball(event.b1)

        active_balls = [b for b in engine.balls if b.state != BallState.POCKETED]
        for b in active_balls:
            for c in engine.table.cushions:
                in_pocket = False
                for pocket in engine.table.pockets:
                    if np.hypot(b.p[0] - pocket.p[0], b.p[1] - pocket.p[1]) < pocket.r_jaw: in_pocket = True; break
                if in_pocket: continue
                dist = np.dot(b.p, c.n) + c.d
                if b.R - dist > 1e-5:
                    b.p += c.n * (b.R - dist)
                    if np.dot(b.v, c.n) < 0:
                        PhysicsSolver.resolve_cushion_collision(b, c, engine.e_c, engine.mu_s)
                        if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                        else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
                        engine.update_counts[b.id] += 1; engine._predict_events_for_ball(b)
                        
        for i in range(len(active_balls)):
            for j in range(i + 1, len(active_balls)):
                b1, b2 = active_balls[i], active_balls[j]
                dist = np.linalg.norm(b1.p - b2.p)
                if b1.R + b2.R - dist > 1e-5:
                    n = (b1.p - b2.p) / dist if dist > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    b1.p += n * ((b1.R + b2.R - dist) * 0.501)
                    b2.p -= n * ((b1.R + b2.R - dist) * 0.501)
                    if np.dot(b1.v - b2.v, n) < 0:
                        PhysicsSolver.resolve_ball_collision(b1, b2, engine.e_b, engine.mu_b)
                        for b in (b1, b2):
                            if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                            else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
                        engine.update_counts[b1.id] += 1; engine.update_counts[b2.id] += 1
                        engine._predict_events_for_ball(b1); engine._predict_events_for_ball(b2)

    for b in engine.balls:
        if b.state not in (BallState.STATIONARY, BallState.POCKETED):
            b.v.fill(0.0); b.w.fill(0.0); b.update_state(BallState.STATIONARY)
    renderer.render_frame(engine.balls)

def run_eyeball_test():
    print("初始化物理环境与渲染器...")

    env = BilliardEnv(num_balls=3, max_steps=10)
    renderer = Renderer(env.table, pixels_per_meter=300, fps=60)

    # # 第一局：低杆缩球（无碰撞重获线速度！）
    # print("\n========== 局 1: 强力低杆缩球 (Draw Shot) ==========")
    # env.reset()
    # env.balls[0].p = np.array([0.56, 0.5, 0.0285])  
    # env.balls[1].p = np.array([0.56, 1.2, 0.0285])  
    # env.balls[2].state = BallState.POCKETED
    # env._apply_action_to_cue_ball(np.array([0.5, -1.0, 0.6, 0.0, -1.0])) 
    # simulate_and_render(env, renderer, playback_speed=0.25)
    # time.sleep(1.0)

    # 第二局：极限侧旋反弹（违背镜面反射）
    print("\n========== 局 2: 极限右塞吃库 (Side Spin Kick) ==========")
    env.reset()
    env.balls[0].p = np.array([0.56, 0.5, 0.0285])
    env.balls[1].state = BallState.POCKETED; env.balls[2].state = BallState.POCKETED
    env._apply_action_to_cue_ball(np.array([0.25, -1.0, 0.8, 1.0, 0.0])) 
    simulate_and_render(env, renderer, playback_speed=0.25)
    time.sleep(1.0)

    # 第三局：极限扎杆弧线（优美的抛物线）
    print("\n========== 局 3: 极限扎杆弧线球 (Massé Shot) ==========")
    env.reset()
    env.balls[0].p = np.array([0.56, 0.5, 0.0285])
    env.balls[1].state = BallState.POCKETED; env.balls[2].state = BallState.POCKETED
    env._apply_action_to_cue_ball(np.array([0.55, 0.8, 0.9, -0.8, 0.0])) 
    simulate_and_render(env, renderer, playback_speed=0.25)
    time.sleep(2.0)

    renderer.close()

if __name__ == "__main__":
    run_eyeball_test()