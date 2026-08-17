from bjsim.strategy import decide_action


def test_hard_16_vs_10_hits():
    assert decide_action([10, 6], 10, can_double=False, can_split=False) == "H"


def test_hard_12_vs_4_stands():
    assert decide_action([10, 2], 4, can_double=False, can_split=False) == "S"


def test_hard_12_vs_2_hits():
    assert decide_action([10, 2], 2, can_double=False, can_split=False) == "H"


def test_hard_11_vs_ace_doubles_when_allowed():
    assert decide_action([6, 5], 11, can_double=True, can_split=False) == "D"


def test_hard_11_vs_ace_hits_when_double_unavailable():
    assert decide_action([6, 5], 11, can_double=False, can_split=False) == "H"


def test_pair_aces_always_splits():
    for dealer_up in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        assert decide_action([11, 11], dealer_up, can_double=True, can_split=True) == "P"


def test_pair_eights_always_splits():
    for dealer_up in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        assert decide_action([8, 8], dealer_up, can_double=True, can_split=True) == "P"


def test_pair_tens_never_splits_stands():
    for dealer_up in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        assert decide_action([10, 10], dealer_up, can_double=True, can_split=True) == "S"


def test_pair_fives_never_split_plays_as_hard_ten():
    # 5,5 vs 6 should double, matching hard-10 strategy, not split.
    assert decide_action([5, 5], 6, can_double=True, can_split=True) == "D"


def test_split_unavailable_falls_back_to_hard_total():
    # 8,8 (hard 16) with splitting unavailable should hit vs a strong upcard.
    assert decide_action([8, 8], 10, can_double=False, can_split=False) == "H"


def test_soft_18_vs_9_hits():
    assert decide_action([11, 7], 9, can_double=True, can_split=False) == "H"


def test_soft_18_vs_2_doubles_when_allowed():
    assert decide_action([11, 7], 2, can_double=True, can_split=False) == "D"


def test_soft_18_vs_2_stands_when_double_unavailable():
    assert decide_action([11, 7], 2, can_double=False, can_split=False) == "S"


def test_soft_19_stands_except_double_vs_6():
    assert decide_action([11, 8], 6, can_double=True, can_split=False) == "D"
    assert decide_action([11, 8], 9, can_double=True, can_split=False) == "S"
