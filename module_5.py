from enum import IntEnum
from typing import List, Set, Tuple, Optional

class PlayerGroup(IntEnum):
    UNASSIGNED = 0
    SOLIDS = 1   # 全色 (1-7)
    STRIPES = 2  # 花色 (9-15)

class TurnState(IntEnum):
    PLAYER_1 = 1
    PLAYER_2 = 2
    GAME_OVER = 3

class RuleEngine:
    """
    台球比赛规则有限状态机。
    处理发球权交替、合法击球校验与犯规状态转移。
    """
    __slots__ = ['current_player', 'p1_group', 'p2_group', 'is_break_shot', 'winner']

    def __init__(self):
        self.current_player: TurnState = TurnState.PLAYER_1
        self.p1_group: PlayerGroup = PlayerGroup.UNASSIGNED
        self.p2_group: PlayerGroup = PlayerGroup.UNASSIGNED
        self.is_break_shot: bool = True
        self.winner: Optional[TurnState] = None

    def _get_target_group(self) -> PlayerGroup:
        if self.current_player == TurnState.PLAYER_1:
            return self.p1_group
        return self.p2_group

    def _is_legal_first_hit(self, first_hit_id: Optional[int]) -> bool:
        """
        验证首触球是否合法。
        """
        if first_hit_id is None:
            return False
        
        target_group = self._get_target_group()
        if target_group == PlayerGroup.UNASSIGNED:
            return first_hit_id != 8  # 开球后未分球前，黑8不能作为首触球
            
        if target_group == PlayerGroup.SOLIDS:
            return 1 <= first_hit_id <= 7 or (first_hit_id == 8 and self._is_on_black_ball())
        elif target_group == PlayerGroup.STRIPES:
            return 9 <= first_hit_id <= 15 or (first_hit_id == 8 and self._is_on_black_ball())
        return False

    def _is_on_black_ball(self) -> bool:
        """
        判定当前玩家是否已经击打完所有己方目标球，开始击打黑8。
        （此处暂时硬编码为 False，后续可通过传入剩余球的 ID 集合动态判定）
        """
        return False

    def evaluate_turn(self, first_hit_id: Optional[int], pocketed_ids: Set[int], cushion_hit_after_contact: bool) -> Tuple[bool, bool]:
        """
        评估回合结果，触发状态机转移。
        返回 (is_foul, continue_turn)
        """
        is_foul = False
        continue_turn = False

        # 1. 犯规判定：母球洗袋、未击中合法球、碰球后无球吃库（且无进球）
        if 0 in pocketed_ids:
            is_foul = True
        elif not self._is_legal_first_hit(first_hit_id):
            is_foul = True
        elif not cushion_hit_after_contact and len(pocketed_ids) == 0:
            is_foul = True

        # 2. 胜负判定：黑8落袋
        if 8 in pocketed_ids:
            if is_foul or not self._is_on_black_ball():
                self.winner = TurnState.PLAYER_2 if self.current_player == TurnState.PLAYER_1 else TurnState.PLAYER_1
            else:
                self.winner = self.current_player
            self.current_player = TurnState.GAME_OVER
            return is_foul, False

        # 3. 状态转移与球权交替
        if is_foul:
            self._switch_turn()
            continue_turn = False
        else:
            # 校验是否打进己方合法目标球
            target_group = self._get_target_group()
            valid_pocketed = False
            
            if self.is_break_shot and len(pocketed_ids) > 0:
                valid_pocketed = True # 开球进球继续击打
                
            elif target_group == PlayerGroup.UNASSIGNED:
                # 分球逻辑
                solids_pocketed = any(1 <= bid <= 7 for bid in pocketed_ids)
                stripes_pocketed = any(9 <= bid <= 15 for bid in pocketed_ids)
                if solids_pocketed:
                    self._assign_groups(PlayerGroup.SOLIDS)
                    valid_pocketed = True
                elif stripes_pocketed:
                    self._assign_groups(PlayerGroup.STRIPES)
                    valid_pocketed = True
                    
            elif target_group == PlayerGroup.SOLIDS:
                valid_pocketed = any(1 <= bid <= 7 for bid in pocketed_ids)
            elif target_group == PlayerGroup.STRIPES:
                valid_pocketed = any(9 <= bid <= 15 for bid in pocketed_ids)

            if valid_pocketed:
                continue_turn = True
            else:
                self._switch_turn()

        self.is_break_shot = False
        return is_foul, continue_turn

    def _switch_turn(self) -> None:
        if self.current_player == TurnState.PLAYER_1:
            self.current_player = TurnState.PLAYER_2
        elif self.current_player == TurnState.PLAYER_2:
            self.current_player = TurnState.PLAYER_1

    def _assign_groups(self, p1_hit_group: PlayerGroup) -> None:
        if self.current_player == TurnState.PLAYER_1:
            self.p1_group = p1_hit_group
            self.p2_group = PlayerGroup.STRIPES if p1_hit_group == PlayerGroup.SOLIDS else PlayerGroup.SOLIDS
        else:
            self.p2_group = p1_hit_group
            self.p1_group = PlayerGroup.STRIPES if p1_hit_group == PlayerGroup.SOLIDS else PlayerGroup.SOLIDS