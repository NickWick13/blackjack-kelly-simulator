"""Table rule configuration.

Defaults reflect a common Vegas/Atlantic City 6-deck shoe game:
S17, DAS, no resplitting aces, 3:2 blackjack, dealer peeks for blackjack
(standard US hole-card game).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    num_decks: int = 6
    penetration: float = 0.75          # fraction of shoe dealt before reshuffle
    dealer_hits_soft_17: bool = False  # S17 (False) vs H17 (True)
    blackjack_payout: float = 1.5      # 3:2
    double_after_split: bool = True
    max_splits: int = 3                # up to 4 hands
    resplit_aces: bool = False
    dealer_peeks: bool = True          # US hole-card rule: dealer checks for BJ before play

    @property
    def max_hands(self) -> int:
        return self.max_splits + 1
