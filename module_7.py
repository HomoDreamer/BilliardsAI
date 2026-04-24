import numpy as np
try:
    import pygame
except ImportError:
    pygame = None
from enum import IntEnum
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from module_4 import BilliardEnv

from module_1 import Table, Ball, BallState

class BallColor(IntEnum):
    CUE = 0         
    SOLID = 1       
    STRIPE = 2      

class LightParams:
    AMBIENT = 0.4        
    DIFFUSE = 0.6        
    LIGHT_DIR = np.array([1.0, 1.0, 1.0], dtype=np.float64) 
    LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

class Renderer:
    __slots__ = ['table', 'scale', 'width', 'height', 'screen', 'clock', 'fps', 
                 'colors', 'light', 'texture_cache']

    def __init__(self, table: 'Table', pixels_per_meter: int = 400, fps: int = 60):
        if pygame is None: raise ImportError("Pygame is required.")
            
        pygame.init()
        self.table = table
        self.scale = pixels_per_meter
        self.fps = fps
        self.light = LightParams()
        
        padding = 0.1  
        self.width = int((table.W + 2 * padding) * self.scale)
        self.height = int((table.L + 2 * padding) * self.scale)
        
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Billiard RL Environment - Physics Debugger")
        self.clock = pygame.time.Clock()
        
        self.colors = {
            'background': (25, 25, 25), 'cloth': (30, 100, 50),
            'cushion': (15, 60, 30), 'pocket': (5, 5, 5),
            'line': (200, 200, 200), 'cue': (240, 240, 240),
            'solid_red': (180, 40, 40), 'solid_blue': (40, 40, 180),
        }
        self.texture_cache: Dict[BallColor, Any] = {}

    def _phys_to_screen(self, p: np.ndarray) -> tuple:
        padding_px = int(0.1 * self.scale)
        x_px = padding_px + int(p[0] * self.scale)
        y_px = padding_px + int((self.table.L - p[1]) * self.scale)
        return (x_px, y_px)

    def _create_ball_texture(self, base_color: Tuple[int, int, int], ball_type: BallColor, radius_px: int) -> Any:
        size = 2 * radius_px
        texture = pygame.Surface((size, size), pygame.SRCALPHA).convert_alpha()
        for y in range(size):
            for x in range(size):
                dx = x - radius_px + 0.5
                dy = y - radius_px + 0.5
                dist_sq = dx**2 + dy**2
                if dist_sq <= radius_px**2:
                    dz = np.sqrt(radius_px**2 - dist_sq)
                    normal_phys = np.array([dx, dy, dz]) / radius_px
                    dot_product = np.dot(normal_phys, self.light.LIGHT_DIR)
                    diffuse = max(0.0, dot_product) * self.light.DIFFUSE
                    total_intensity = self.light.AMBIENT + diffuse
                    final_color = [int(min(255, c * total_intensity)) for c in base_color]
                    if ball_type == BallColor.STRIPE:
                        if dist_sq >= (0.6 * radius_px)**2:
                            final_color = [int(min(255, 250 * total_intensity)) for _ in range(3)]
                    dist = np.sqrt(dist_sq)
                    alpha = 255 if dist <= radius_px - 1 else int(255 * (radius_px - dist))
                    texture.set_at((x, y), (*final_color, alpha))
        return texture

    def _draw_table(self):
        self.screen.fill(self.colors['background'])
        top_left = self._phys_to_screen(np.array([0.0, self.table.L]))
        bottom_right = self._phys_to_screen(np.array([self.table.W, 0.0]))
        rect_width = bottom_right[0] - top_left[0]
        rect_height = bottom_right[1] - top_left[1]
        cloth_rect = pygame.Rect(top_left[0], top_left[1], rect_width, rect_height)
        pygame.draw.rect(self.screen, self.colors['cloth'], cloth_rect)
        
        for pocket in self.table.pockets:
            center_px = self._phys_to_screen(pocket.p)
            radius_px = int(pocket.r_jaw * self.scale)
            self._draw_shaded_circle(self.screen, self.colors['pocket'], center_px, radius_px, invert=True)

    def _draw_shaded_circle(self, surface, color, center_px, radius_px, invert=False):
        size = 2 * radius_px
        shaded_surf = pygame.Surface((size, size), pygame.SRCALPHA).convert_alpha()
        for y in range(size):
            for x in range(size):
                dx = x - radius_px + 0.5
                dy = y - radius_px + 0.5
                dist_sq = dx**2 + dy**2
                if dist_sq <= radius_px**2:
                    dot_product = np.dot(np.array([dx, dy]) / radius_px, self.light.LIGHT_DIR[:2])
                    if invert: intensity = 0.5 - 0.4 * dot_product
                    else:
                        dz = np.sqrt(radius_px**2 - dist_sq)
                        normal_phys = np.array([dx, dy, dz]) / radius_px
                        intensity = self.light.AMBIENT + self.light.DIFFUSE * max(0, np.dot(normal_phys, self.light.LIGHT_DIR))
                    final_color = [int(min(255, c * intensity)) for c in color]
                    shaded_surf.set_at((x, y), (*final_color, 255))
        surface.blit(shaded_surf, (center_px[0] - radius_px, center_px[1] - radius_px))

    def _draw_balls(self, balls: list):
        for b in balls:
            if b.state == 3: continue
                
            center_px = self._phys_to_screen(b.p)
            radius_px = int(b.R * self.scale)
            
            ball_type = BallColor.SOLID
            base_color = self.colors['solid_red']
            if b.id == 0: ball_type = BallColor.CUE; base_color = self.colors['cue']
            elif b.id % 2 == 1: ball_type = BallColor.SOLID; base_color = self.colors['solid_blue']
            else: ball_type = BallColor.STRIPE; base_color = self.colors['solid_red']

            if ball_type not in self.texture_cache:
                self.texture_cache[ball_type] = self._create_ball_texture(base_color, ball_type, radius_px)
            self.screen.blit(self.texture_cache[ball_type], (center_px[0] - radius_px, center_px[1] - radius_px))
            
            # [新增] 绘制物理矢量可视化
            # 1. 绘制平面线速度 v (黄色线)
            v_xy = b.v[:2]
            if np.linalg.norm(v_xy) > 1e-2:
                scale_v = 10.0 # 视觉放大系数
                end_px = (center_px[0] + int(v_xy[0] * scale_v), center_px[1] - int(v_xy[1] * scale_v))
                pygame.draw.line(self.screen, (255, 255, 50), center_px, end_px, 2)
                
            # 2. 绘制平面角速度 w_xy (蓝色线：反映高杆/低杆等转动)
            w_xy = b.w[:2]
            if np.linalg.norm(w_xy) > 1e-1:
                scale_w = 2.0 
                end_px = (center_px[0] + int(w_xy[0] * scale_w), center_px[1] - int(w_xy[1] * scale_w))
                pygame.draw.line(self.screen, (50, 150, 255), center_px, end_px, 3)
                
            # 3. 绘制垂直角速度 w_z (外围红/绿圆圈：反映侧旋，红=逆时针，绿=顺时针)
            w_z = b.w[2]
            if abs(w_z) > 1e-1:
                radius_z = int(b.R * self.scale * 1.3)
                thickness = max(1, min(6, int(abs(w_z) / 10.0)))
                color_z = (255, 50, 50) if w_z > 0 else (50, 255, 50)
                pygame.draw.circle(self.screen, color_z, center_px, radius_z, thickness)

    def render_frame(self, balls: list):
        pygame.event.pump()
        self._draw_table()
        self._draw_balls(balls)
        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        pygame.quit()