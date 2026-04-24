import numpy as np
import heapq
from enum import IntEnum
from typing import List, Tuple, Optional, Any

from module_1 import Ball, Cushion, Pocket, Table, BallState
from module_2 import PhysicsSolver

class EventType(IntEnum):
    BALL_BALL = 0
    BALL_CUSHION = 1
    BALL_POCKET = 2
    STATE_TRANSITION = 3  

class PhysicsEvent:
    __slots__ = ['t', 'event_type', 'b1', 'b2', 'cushion', 'pocket', 'v1', 'v2', 'is_valid']

    def __init__(self, t: float, event_type: EventType, b1: 'Ball', b2: Optional['Ball'] = None, cushion: Optional['Cushion'] = None, pocket: Optional['Pocket'] = None, v1: int = 0, v2: int = 0):
        self.t = t; self.event_type = event_type; self.b1 = b1; self.b2 = b2
        self.cushion = cushion; self.pocket = pocket; self.v1 = v1; self.v2 = v2; self.is_valid = True

    def __lt__(self, other: 'PhysicsEvent') -> bool:
        return self.t < other.t

class EventDrivenEngine:
    def __init__(self, table: 'Table', balls: List['Ball'], mu_s: float, mu_r: float, mu_b: float, e_b: float, e_c: float):
        self.table = table; self.balls = balls
        self.mu_s = mu_s; self.mu_r = mu_r; self.mu_b = mu_b; self.e_b = e_b; self.e_c = e_c
        self.current_time = 0.0; self.event_queue = []; self.update_counts = {b.id: 0 for b in balls}

    def _get_toi_ball_ball(self, b1: 'Ball', b2: 'Ball') -> float:
        dp = b1.p - b2.p; dv = b1.v - b2.v; dp[2] = 0.0; dv[2] = 0.0
        A = np.dot(dv, dv)
        if A < 1e-12: return float('inf')
        B = 2.0 * np.dot(dp, dv)
        if B >= 0: return float('inf')
        C = np.dot(dp, dp) - (b1.R + b2.R)**2
        if C <= 0: return 0.0
        discriminant = B**2 - 4.0 * A * C
        if discriminant < 0: return float('inf')
        t = (-B - np.sqrt(discriminant)) / (2.0 * A)
        return t if t >= -1e-9 else float('inf')

    def _get_toi_ball_cushion(self, b: 'Ball', c: 'Cushion') -> float:
        v_n = np.dot(b.v, c.n)
        if v_n >= -1e-9: return float('inf')  
        distance_to_plane = np.dot(b.p, c.n) + c.d
        distance_to_travel = distance_to_plane - b.R
        if distance_to_travel <= 0: t = 0.0
        else: t = -distance_to_travel / v_n
        collision_p = b.p + b.v * t
        for pocket in self.table.pockets:
            if np.hypot(collision_p[0] - pocket.p[0], collision_p[1] - pocket.p[1]) < pocket.r_jaw:
                return float('inf')
        return t
    
    def _get_toi_ball_pocket(self, b: 'Ball', p: 'Pocket') -> float:
        dp = b.p - p.p; dv = b.v; dp[2] = 0.0; dv[2] = 0.0
        A = np.dot(dv, dv)
        if A < 1e-12: return float('inf')
        B = 2.0 * np.dot(dp, dv)
        C = np.dot(dp, dp) - p.r_jaw**2
        if C <= 0: return 0.0
        discriminant = B**2 - 4.0 * A * C
        if discriminant < 0: return float('inf')
        t = (-B - np.sqrt(discriminant)) / (2.0 * A)
        return t if t >= 0 else float('inf')

    def _predict_events_for_ball(self, b: 'Ball') -> None:
        if b.state == BallState.STATIONARY or b.state == BallState.POCKETED: return
        v1_count = self.update_counts[b.id]

        if b.state == BallState.SLIDING:
            # 放弃错误曲线解析，纯靠 0.05s 心跳修正
            heapq.heappush(self.event_queue, PhysicsEvent(self.current_time + 0.05, EventType.STATE_TRANSITION, b, v1=v1_count))

        if b.state == BallState.ROLLING:
            v_norm = np.linalg.norm(b.v)
            if v_norm > 1e-9:
                t_stop = v_norm / (self.mu_r * PhysicsSolver.g)
                heapq.heappush(self.event_queue, PhysicsEvent(self.current_time + t_stop, EventType.STATE_TRANSITION, b, v1=v1_count))

        for other in self.balls:
            if other.id == b.id or other.state == BallState.POCKETED: continue
            t_col = self._get_toi_ball_ball(b, other)
            if t_col != float('inf'):
                heapq.heappush(self.event_queue, PhysicsEvent(self.current_time + t_col, EventType.BALL_BALL, b, b2=other, v1=v1_count, v2=self.update_counts[other.id]))

        for cushion in self.table.cushions:
            t_col = self._get_toi_ball_cushion(b, cushion)
            if t_col != float('inf'):
                heapq.heappush(self.event_queue, PhysicsEvent(self.current_time + t_col, EventType.BALL_CUSHION, b, cushion=cushion, v1=v1_count))
                
        for pocket in self.table.pockets:
            t_col = self._get_toi_ball_pocket(b, pocket)
            if t_col != float('inf'):
                heapq.heappush(self.event_queue, PhysicsEvent(self.current_time + t_col, EventType.BALL_POCKET, b, pocket=pocket, v1=v1_count))

    def simulate_turn(self) -> Tuple[Optional[int], bool]:
        self.current_time = 0.0; self.event_queue.clear()
        first_hit_id = None; contact_occurred = False; cushion_hit_after_contact = False
        
        for b in self.balls: self._predict_events_for_ball(b)

        event_count = 0
        while self.event_queue:
            event_count += 1
            if event_count > 3000: break

            event = heapq.heappop(self.event_queue)
            if self.update_counts[event.b1.id] != event.v1: continue
            if event.b2 and self.update_counts[event.b2.id] != event.v2: continue
            delta_t = event.t - self.current_time
            if delta_t < 0: continue 

            if delta_t > 1e-9:
                for b in self.balls: PhysicsSolver.apply_free_motion(b, delta_t, self.mu_s, self.mu_r)
                self.current_time = event.t

            for b in [event.b1, event.b2]:
                if b is not None and b.state not in (BallState.STATIONARY, BallState.POCKETED):
                    if np.linalg.norm(b.v) < 1e-4: b.v.fill(0.0)
                    if np.linalg.norm(b.w) < 1e-4: b.w.fill(0.0)

            if event.event_type == EventType.BALL_BALL and event.b2 is not None:
                dist = np.linalg.norm(event.b1.p - event.b2.p)
                if dist > event.b1.R + event.b2.R + 2e-3: 
                    self.update_counts[event.b1.id] += 1; self.update_counts[event.b2.id] += 1
                    self._predict_events_for_ball(event.b1); self._predict_events_for_ball(event.b2); continue

                if not contact_occurred:
                    if event.b1.id == 0: first_hit_id = event.b2.id; contact_occurred = True
                    elif event.b2.id == 0: first_hit_id = event.b1.id; contact_occurred = True

                PhysicsSolver.resolve_ball_collision(event.b1, event.b2, self.e_b, self.mu_b)
                for b in (event.b1, event.b2):
                    if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                    else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
                self.update_counts[event.b1.id] += 1; self.update_counts[event.b2.id] += 1
                self._predict_events_for_ball(event.b1); self._predict_events_for_ball(event.b2)

            elif event.event_type == EventType.BALL_CUSHION and event.cushion is not None:
                dist = np.dot(event.b1.p, event.cushion.n) + event.cushion.d
                if dist > event.b1.R + 2e-3:
                    self.update_counts[event.b1.id] += 1
                    self._predict_events_for_ball(event.b1); continue

                if contact_occurred: cushion_hit_after_contact = True
                PhysicsSolver.resolve_cushion_collision(event.b1, event.cushion, self.e_c, self.mu_s)
                if np.linalg.norm(event.b1.v) > 1e-6 or np.linalg.norm(event.b1.w) > 1e-6: event.b1.update_state(BallState.SLIDING)
                else: event.b1.update_state(BallState.STATIONARY); event.b1.v.fill(0.0); event.b1.w.fill(0.0)
                self.update_counts[event.b1.id] += 1
                self._predict_events_for_ball(event.b1)
                
            elif event.event_type == EventType.BALL_POCKET and event.pocket is not None:
                dist = np.hypot(event.b1.p[0] - event.pocket.p[0], event.b1.p[1] - event.pocket.p[1])
                if dist > event.pocket.r_jaw + 2e-3:
                    self.update_counts[event.b1.id] += 1
                    self._predict_events_for_ball(event.b1); continue

                if contact_occurred: cushion_hit_after_contact = True
                event.b1.update_state(BallState.POCKETED)
                event.b1.v.fill(0.0); event.b1.w.fill(0.0)
                event.b1.p = np.array([-10.0, -10.0, -10.0], dtype=np.float64)
                self.update_counts[event.b1.id] += 1

            elif event.event_type == EventType.STATE_TRANSITION:
                self.update_counts[event.b1.id] += 1
                self._predict_events_for_ball(event.b1)

            active_balls = [b for b in self.balls if b.state != BallState.POCKETED]
            for b in active_balls:
                for c in self.table.cushions:
                    in_pocket = False
                    for pocket in self.table.pockets:
                        if np.hypot(b.p[0] - pocket.p[0], b.p[1] - pocket.p[1]) < pocket.r_jaw: in_pocket = True; break
                    if in_pocket: continue
                    dist = np.dot(b.p, c.n) + c.d
                    penetration = b.R - dist
                    if penetration > 1e-5:
                        b.p += c.n * penetration
                        if np.dot(b.v, c.n) < 0:
                            if contact_occurred: cushion_hit_after_contact = True
                            PhysicsSolver.resolve_cushion_collision(b, c, self.e_c, self.mu_s)
                            if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                            else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
                            self.update_counts[b.id] += 1; self._predict_events_for_ball(b)
                            
            for b in active_balls:
                if b.state == BallState.POCKETED: continue
                for pocket in self.table.pockets:
                    if np.hypot(b.p[0] - pocket.p[0], b.p[1] - pocket.p[1]) < pocket.r_jaw:
                        if contact_occurred: cushion_hit_after_contact = True
                        b.update_state(BallState.POCKETED); b.v.fill(0.0); b.w.fill(0.0); b.p = np.array([-10.0, -10.0, -10.0], dtype=np.float64)
                        self.update_counts[b.id] += 1; break

            active_balls = [b for b in self.balls if b.state != BallState.POCKETED]
            for i in range(len(active_balls)):
                for j in range(i + 1, len(active_balls)):
                    b1, b2 = active_balls[i], active_balls[j]
                    delta_p = b1.p - b2.p
                    dist = np.linalg.norm(delta_p)
                    penetration = (b1.R + b2.R) - dist
                    if penetration > 1e-5:
                        n = delta_p / dist if dist > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        shift = penetration * 0.501 
                        b1.p += n * shift; b2.p -= n * shift
                        if np.dot(b1.v - b2.v, n) < 0:
                            if not contact_occurred:
                                if b1.id == 0: first_hit_id = b2.id; contact_occurred = True
                                elif b2.id == 0: first_hit_id = b1.id; contact_occurred = True
                            PhysicsSolver.resolve_ball_collision(b1, b2, self.e_b, self.mu_b)
                            for b in (b1, b2):
                                if np.linalg.norm(b.v) > 1e-6 or np.linalg.norm(b.w) > 1e-6: b.update_state(BallState.SLIDING)
                                else: b.update_state(BallState.STATIONARY); b.v.fill(0.0); b.w.fill(0.0)
                            self.update_counts[b1.id] += 1; self.update_counts[b2.id] += 1
                            self._predict_events_for_ball(b1); self._predict_events_for_ball(b2)

        for b in self.balls:
            if b.state not in (BallState.STATIONARY, BallState.POCKETED):
                b.v.fill(0.0); b.w.fill(0.0); b.update_state(BallState.STATIONARY)
                
        return first_hit_id, cushion_hit_after_contact