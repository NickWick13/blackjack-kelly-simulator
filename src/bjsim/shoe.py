"""Shoe representation and Hi-Lo counting.

Cards are stored as their blackjack point value: 2-9 as-is, all ten-value
ranks (10/J/Q/K) collapsed to 10 (16 per deck), and Ace stored as 11 (soft
value; hand logic downgrades to 1 when it would bust).

Hi-Lo tags: 2-6 -> +1, 7-9 -> 0, 10/A -> -1.
"""

import numpy as np

from .rules import Rules

_SINGLE_DECK = np.array(
    [v for v in range(2, 10) for _ in range(4)]  # 2..9, 4 each
    + [10] * 16                                   # T/J/Q/K
    + [11] * 4,                                    # Ace
    dtype=np.int8,
)

_HI_LO = {**{v: 1 for v in range(2, 7)}, **{v: 0 for v in range(7, 10)}, 10: -1, 11: -1}
HI_LO_TABLE = np.array([_HI_LO.get(v, 0) for v in range(12)], dtype=np.int8)


class Shoe:
    def __init__(self, rules: Rules, rng: np.random.Generator):
        self.rules = rules
        self.rng = rng
        self._deck_master = np.tile(_SINGLE_DECK, rules.num_decks)
        self._cutoff = int(len(self._deck_master) * rules.penetration)
        self.cards: np.ndarray = np.empty(0, dtype=np.int8)
        self.pointer = 0
        self.running_count = 0
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = self.rng.permutation(self._deck_master)
        self.pointer = 0
        self.running_count = 0

    @property
    def cards_remaining(self) -> int:
        return len(self.cards) - self.pointer

    @property
    def decks_remaining(self) -> float:
        # Floor at 0.5 decks: standard convention to avoid true-count blowups
        # off tiny end-of-shoe samples.
        return max(self.cards_remaining / 52.0, 0.5)

    @property
    def true_count(self) -> float:
        return self.running_count / self.decks_remaining

    @property
    def needs_shuffle(self) -> bool:
        return self.pointer >= self._cutoff

    def draw(self) -> int:
        card = int(self.cards[self.pointer])
        self.pointer += 1
        self.running_count += int(HI_LO_TABLE[card])
        return card
