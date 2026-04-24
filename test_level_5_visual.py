import numpy as np
import pygame
import time

from module_1 import Table, Ball, BallState
from module_2 import PhysicsSolver
from module_7 import Renderer, BallColor

def run_visual_test():
    print("--- 测试: 启动高保真 2D 物理渲染器 ---")
    
    # 1. 初始化台面和渲染器
    table = Table(1.12, 2.24, 0.06)
    try:
        renderer = Renderer(table, pixels_per_meter=400, fps=60)
    except Exception as e:
        print(f"渲染器初始化失败，请确认是否安装了 pygame (pip install pygame)。\n错误信息: {e}")
        return

    # 2. 创建三颗测试球：展示不同颜色的渲染效果
    cue_ball = Ball(0, mass=0.17, radius=0.0285, pos_x=0.56, pos_y=0.5)
    solid_ball = Ball(3, mass=0.17, radius=0.0285, pos_x=0.4, pos_y=1.5)
    stripe_ball = Ball(10, mass=0.17, radius=0.0285, pos_x=0.7, pos_y=1.5)

    # 给球赋予初始速度和强烈的旋转，以便观察伪 3D 旋转指示线
    cue_ball.v = np.array([0.5, 2.0, 0.0], dtype=np.float64)
    cue_ball.w = np.array([0.0, 0.0, 50.0], dtype=np.float64)
    cue_ball.update_state(BallState.SLIDING)

    solid_ball.v = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    solid_ball.update_state(BallState.ROLLING)

    stripe_ball.v = np.array([1.0, -0.5, 0.0], dtype=np.float64)
    stripe_ball.w = np.array([0.0, 0.0, -30.0], dtype=np.float64)
    stripe_ball.update_state(BallState.SLIDING)

    balls = [cue_ball, solid_ball, stripe_ball]

    print("  [提示] 正在打开 Pygame 窗口... 请观察球体运动与光照效果。")
    print("  [提示] 动画将播放 5 秒钟后自动关闭。")

    # 3. 模拟 60 FPS 渲染主循环 (不包含碰撞，仅测试自由运动插值与渲染)
    dt = 1.0 / renderer.fps
    start_time = time.time()
    
    running = True
    while running:
        # 处理窗口关闭事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 以 60Hz 步长更新物理状态 (仅用于视觉测试)
        for b in balls:
            PhysicsSolver.apply_free_motion(b, dt, mu_s=0.2, mu_r=0.05)
            
            # 简单的墙壁反弹(视觉测试用，非严谨 CCD)
            if b.p[0] < b.R or b.p[0] > table.W - b.R:
                b.v[0] *= -1
            if b.p[1] < b.R or b.p[1] > table.L - b.R:
                b.v[1] *= -1

        # 渲染当前帧
        renderer.render_frame(balls)

        # 5 秒后自动退出
        if time.time() - start_time > 5.0:
            running = False

    renderer.close()
    print("  [通过] 渲染器测试结束，窗口已关闭。\n")

if __name__ == "__main__":
    run_visual_test()