import random
import itertools
from agents.agent import Agent
from gym_env import PokerEnv

action_types = PokerEnv.ActionType
int_to_card = PokerEnv.int_to_card
DECK_SIZE = 27

class PlayerAgent(Agent):
    def __name__(self):
        return "PlayerAgent_Bitwise_v1"

    def __init__(self, stream: bool = True):
        super().__init__(stream)
        self.evaluator = PokerEnv().evaluator
        # 彻底抛弃字典和字符串映射，不再需要 self.rank_score！

    def _analyze_board_danger(self, community_cards):
        """完全使用位运算解析底层卡牌整数，零报错！"""
        if len(community_cards) < 3: return 0.0
        
        # int_to_card 转换后得到的是 32位的引擎整数
        cards = [int_to_card(c) for c in community_cards if c != -1]
        
        # 核心修复：通过位运算提取底层点数和花色 (treys/deuces 协议)
        # 提取点数 (0=2, ..., 4=6, 5=7, ..., 12=Ace)
        ranks = sorted([(c >> 8) & 0xF for c in cards])
        # 提取花色 (1, 2, 4, 8)
        suits = [(c >> 12) & 0xF for c in cards]
        
        danger = 0.0
        # 1. 同花风险
        for s in set(suits):
            if suits.count(s) >= 3: danger += 0.15
            
        # 2. 顺子风险
        gap_count = 0
        for i in range(len(ranks)-1):
            if 0 < ranks[i+1] - ranks[i] <= 2: gap_count += 1
        
        # 针对短牌规则: 6=4, 7=5, 8=6, 9=7, A=12
        # 如果公牌有 7,8,9 (即 5,6,7)，且没出 A(12)，提防 6789A 顺子
        if all(r in ranks for r in [5, 6, 7]) and 12 not in ranks:
            danger += 0.2
            
        if gap_count >= 3: danger += 0.2
        return min(danger, 0.4)

    def _compute_equity(self, my_cards, community_cards, opp_discarded, num_sims=100):
        shown = set(my_cards) | set(c for c in community_cards if c != -1) | set(c for c in opp_discarded if c != -1)
        non_shown = [i for i in range(DECK_SIZE) if i not in shown]
        
        opp_draw = 5 
        board_needed = 5 - len(community_cards)
        wins = 0.0; valid = 0

        my_pairs = list(itertools.combinations(my_cards, 2)) if len(my_cards) > 2 else [my_cards]

        for _ in range(num_sims):
            if len(non_shown) < (opp_draw + board_needed): break
            sample = random.sample(non_shown, opp_draw + board_needed)
            opp_pool = sample[:opp_draw]
            board = list(map(int_to_card, list(community_cards) + sample[opp_draw:]))
            
            best_opp = min([self.evaluator.evaluate(list(map(int_to_card, p)), board) 
                            for p in itertools.combinations(opp_pool, 2)])
            
            best_my = min([self.evaluator.evaluate(list(map(int_to_card, p)), board) for p in my_pairs])
            
            if best_my < best_opp: wins += 1.0
            elif best_my == best_opp: wins += 0.5
            valid += 1
        return wins / valid if valid > 0 else 0.5

    def act(self, observation, reward, terminated, truncated, info):
        my_cards = [c for c in observation["my_cards"] if c != -1]
        community_cards = [c for c in observation["community_cards"] if c != -1]
        opp_discarded = observation.get("opp_discarded_cards", [-1, -1, -1])
        valid_actions = observation["valid_actions"]
        stack = observation.get("my_stack", observation.get("stack", 1000))

        if valid_actions[action_types.DISCARD.value]:
            best_keep = (0, 1); max_eq = -1.0
            for i, j in itertools.combinations(range(len(my_cards)), 2):
                eq = self._compute_equity([my_cards[i], my_cards[j]], community_cards, opp_discarded, 40)
                if eq > max_eq: max_eq = eq; best_keep = (i, j)
            return (action_types.DISCARD.value, 0, best_keep[0], best_keep[1])

        equity = self._compute_equity(my_cards, community_cards, opp_discarded, 100)
        danger = self._analyze_board_danger(community_cards)
        
        cost = observation["opp_bet"] - observation["my_bet"]
        pot = observation["my_bet"] + observation["opp_bet"]
        pot_odds = cost / (cost + pot) if cost > 0 else 0

        adj_eq = equity - danger
        if adj_eq > 0.75: 
            if valid_actions[action_types.RAISE.value]:
                amt = min(observation["max_raise"], max(observation["min_raise"], int(pot * 0.75)))
                return (action_types.RAISE.value, amt, 0, 0)
            return (action_types.CALL.value, 0, 0, 0)
        
        if equity >= pot_odds: 
            if danger > 0.2 and cost > stack * 0.2: pass 
            elif valid_actions[action_types.CALL.value]: return (action_types.CALL.value, 0, 0, 0)

        if valid_actions[action_types.CHECK.value]: return (action_types.CHECK.value, 0, 0, 0)
        return (action_types.FOLD.value, 0, 0, 0)

    def observe(self, observation, reward, terminated, truncated, info):
        pass