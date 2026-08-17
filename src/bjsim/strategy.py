"""Basic strategy tables: 4-8 deck, dealer stands on soft 17, DAS allowed,
no surrender. Matches the standard published chart (e.g. Wizard of Odds).

Columns are dealer upcards in order [2,3,4,5,6,7,8,9,10,A].
Actions: H=hit, S=stand, D=double if allowed else hit,
         Ds=double if allowed else stand, P=split.
"""

from .hand import hand_total

_COLS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

HARD: dict[int, tuple[str, ...]] = {
    4: ("H",) * 10,
    5: ("H",) * 10,
    6: ("H",) * 10,
    7: ("H",) * 10,
    8: ("H",) * 10,
    9: ("H", "D", "D", "D", "D", "H", "H", "H", "H", "H"),
    10: ("D", "D", "D", "D", "D", "D", "D", "D", "H", "H"),
    11: ("D", "D", "D", "D", "D", "D", "D", "D", "D", "D"),
    12: ("H", "H", "S", "S", "S", "H", "H", "H", "H", "H"),
    13: ("S", "S", "S", "S", "S", "H", "H", "H", "H", "H"),
    14: ("S", "S", "S", "S", "S", "H", "H", "H", "H", "H"),
    15: ("S", "S", "S", "S", "S", "H", "H", "H", "H", "H"),
    16: ("S", "S", "S", "S", "S", "H", "H", "H", "H", "H"),
    17: ("S",) * 10,
}
for _t in range(18, 22):
    HARD[_t] = ("S",) * 10

SOFT: dict[int, tuple[str, ...]] = {
    12: ("H",) * 10,  # unreached under basic strategy (A,A is always split)
    13: ("H", "H", "D", "D", "D", "H", "H", "H", "H", "H"),   # A,2
    14: ("H", "H", "D", "D", "D", "H", "H", "H", "H", "H"),   # A,3
    15: ("H", "D", "D", "D", "D", "H", "H", "H", "H", "H"),   # A,4
    16: ("H", "D", "D", "D", "D", "H", "H", "H", "H", "H"),   # A,5
    17: ("D", "D", "D", "D", "D", "H", "H", "H", "H", "H"),   # A,6
    18: ("Ds", "Ds", "Ds", "Ds", "Ds", "S", "S", "H", "H", "H"),  # A,7
    19: ("S", "S", "S", "S", "Ds", "S", "S", "S", "S", "S"),  # A,8
    20: ("S",) * 10,  # A,9
    21: ("S",) * 10,
}

# Pair value 2..10, 11=Ace. Non-'P' entries are the correct fallback action
# for pairs that basic strategy never splits (5,5 and 10,10).
PAIRS: dict[int, tuple[str, ...]] = {
    2: ("P", "P", "P", "P", "P", "P", "H", "H", "H", "H"),
    3: ("P", "P", "P", "P", "P", "P", "H", "H", "H", "H"),
    4: ("H", "H", "H", "P", "P", "H", "H", "H", "H", "H"),
    5: ("D", "D", "D", "D", "D", "D", "D", "D", "H", "H"),
    6: ("P", "P", "P", "P", "P", "H", "H", "H", "H", "H"),
    7: ("P", "P", "P", "P", "P", "P", "H", "H", "H", "H"),
    8: ("P",) * 10,
    9: ("P", "P", "P", "P", "P", "S", "P", "P", "S", "S"),
    10: ("S",) * 10,
    11: ("P",) * 10,  # Ace pair
}

_COL_INDEX = {v: i for i, v in enumerate(_COLS)}


def decide_action(cards: list[int], dealer_up: int, can_double: bool, can_split: bool) -> str:
    """Return one of 'H', 'S', 'D', 'P' for the given hand."""
    col = _COL_INDEX[dealer_up]

    if can_split and len(cards) == 2 and cards[0] == cards[1]:
        pair_action = PAIRS[cards[0]][col]
        if pair_action == "P":
            return "P"
        base = pair_action
    else:
        total, soft = hand_total(cards)
        table = SOFT if soft else HARD
        base = table[total][col]

    if base == "D":
        return "D" if can_double else "H"
    if base == "Ds":
        return "D" if can_double else "S"
    return base
