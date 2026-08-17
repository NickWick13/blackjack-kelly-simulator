import numpy as np

from bjsim.rules import Rules
from bjsim.shoe import Shoe


def test_shoe_has_correct_size():
    rules = Rules(num_decks=6)
    shoe = Shoe(rules, np.random.default_rng(0))
    assert shoe.cards_remaining == 52 * 6


def test_full_deck_hi_lo_count_is_balanced():
    rules = Rules(num_decks=1, penetration=1.0)
    shoe = Shoe(rules, np.random.default_rng(1))
    for _ in range(52):
        shoe.draw()
    assert shoe.running_count == 0


def test_needs_shuffle_triggers_at_penetration():
    rules = Rules(num_decks=1, penetration=0.5)
    shoe = Shoe(rules, np.random.default_rng(2))
    for _ in range(26):
        assert not shoe.needs_shuffle
        shoe.draw()
    assert shoe.needs_shuffle


def test_true_count_matches_running_count_over_decks_remaining():
    rules = Rules(num_decks=2, penetration=1.0)
    shoe = Shoe(rules, np.random.default_rng(3))
    for _ in range(52):  # burn exactly one full deck's worth
        shoe.draw()
    expected = shoe.running_count / shoe.decks_remaining
    assert shoe.true_count == expected
