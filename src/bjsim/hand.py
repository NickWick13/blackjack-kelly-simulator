"""Hand-value arithmetic. Cards use the Shoe convention: 2-10 as-is, Ace=11."""


def hand_total(cards: list[int]) -> tuple[int, bool]:
    """Return (total, is_soft). is_soft means an Ace is still counted as 11."""
    total = sum(cards)
    soft_aces = cards.count(11)
    while total > 21 and soft_aces > 0:
        total -= 10
        soft_aces -= 1
    return total, soft_aces > 0


def is_blackjack(cards: list[int]) -> bool:
    return len(cards) == 2 and sum(cards) == 21 and 11 in cards


def is_bust(cards: list[int]) -> bool:
    return hand_total(cards)[0] > 21
