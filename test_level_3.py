import numpy as np
from module_1 import Ball, Table, BallState
from module_3 import EventDrivenEngine
from module_5 import RuleEngine, TurnState, PlayerGroup

def test_foul_no_cushion():
    print("--- 测试 1: 犯规判定 (碰球后无球吃库) ---")
    table = Table(1.12, 2.24, 0.06)
    
    # 构建场景：母球轻触目标球，力度极小，碰完后两球都停下，未能碰到任何库边
    cue_ball = Ball(0, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.5)
    target_ball = Ball(1, mass=0.17, radius=0.0285, pos_x=0.5, pos_y=0.6)
    
    engine = EventDrivenEngine(table, [cue_ball, target_ball], mu_s=0.2, mu_r=0.05, mu_b=0.0, e_b=0.95, e_c=0.8)
    rule_engine = RuleEngine()
    rule_engine.is_break_shot = False # 非开球阶段
    
    # 极轻的力度
    cue_ball.v = np.array([0.0, 0.3, 0.0], dtype=np.float64)
    cue_ball.update_state(BallState.SLIDING)
    
    # 物理推演并获取统计
    first_hit_id, cushion_hit = engine.simulate_turn()
    print(f"  物理结算 -> 首触球: {first_hit_id}, 碰库: {cushion_hit}")
    
    # 规则结算
    pocketed = set()
    is_foul, continue_turn = rule_engine.evaluate_turn(first_hit_id, pocketed, cushion_hit)
    print(f"  规则结算 -> 犯规: {is_foul}, 继续击球: {continue_turn}, 当前玩家: {rule_engine.current_player.name}")
    
    assert is_foul is True, "未识别出'碰球无吃库'的犯规！"
    assert rule_engine.current_player == TurnState.PLAYER_2, "犯规后未正确切换球权！"
    print("  [通过] 规则机精准捕捉战术犯规！\n")

def test_legal_pocket_and_group_assignment():
    print("--- 测试 2: 合法进球与花色分配 ---")
    # 中左袋(ML)坐标: (0.0, 1.12)，袋口半径 0.06
    table = Table(1.12, 2.24, 0.06) 
    
    # 构建场景：母球(0)与全色球(3)在同一水平线上，直指中左袋
    cue_ball = Ball(0, mass=0.17, radius=0.0285, pos_x=0.50, pos_y=1.12)
    solid_ball = Ball(3, mass=0.17, radius=0.0285, pos_x=0.15, pos_y=1.12)
    
    engine = EventDrivenEngine(table, [cue_ball, solid_ball], mu_s=0.2, mu_r=0.05, mu_b=0.0, e_b=0.95, e_c=0.8)
    rule_engine = RuleEngine()
    rule_engine.is_break_shot = False
    
    # 母球水平向左大力击打
    cue_ball.v = np.array([-5.0, 0.0, 0.0], dtype=np.float64)
    cue_ball.update_state(BallState.SLIDING)
    
    first_hit_id, cushion_hit = engine.simulate_turn()
    
    # 统计落袋情况
    pocketed = {b.id for b in engine.balls if b.state == BallState.POCKETED}
    print(f"  物理结算 -> 首触球: {first_hit_id}, 落袋集合: {pocketed}")
    
    is_foul, continue_turn = rule_engine.evaluate_turn(first_hit_id, pocketed, cushion_hit)
    
    print(f"  规则结算 -> 犯规: {is_foul}, 继续击球: {continue_turn}")
    print(f"  P1 阵营: {rule_engine.p1_group.name}, P2 阵营: {rule_engine.p2_group.name}")
    
    assert is_foul is False, "合法击球被误判为犯规！"
    assert 3 in pocketed, "目标球未能落袋，物理碰撞轨迹偏离！"
    assert rule_engine.p1_group == PlayerGroup.SOLIDS, "P1 未能成功分配到全色球(SOLIDS)阵营！"
    assert continue_turn is True, "合法进球后未能连击！"
    print("  [通过] 分球逻辑与连续击球权状态转移完美！\n")

if __name__ == "__main__":
    print("==================================================")
    print(" 开始执行第三阶测试：物理机与规则状态机闭环 (Level 3)")
    print("==================================================\n")
    
    test_foul_no_cushion()
    test_legal_pocket_and_group_assignment()
    
    print("==================================================")
    print(" [全部通过] 环境核心业务逻辑闭环，可以接入 RL！")
    print("==================================================")