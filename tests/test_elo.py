import math

import pandas as pd
import pytest

from src.elo import EloEngine, STARTING_ELO, build_ratings, k_factor


def test_unknown_team_starts_at_baseline():
    engine = EloEngine()
    assert engine.get("Atlantis") == STARTING_ELO


def test_win_probability_is_50_50_between_equal_teams():
    engine = EloEngine()
    assert engine.win_probability("A", "B", neutral=True) == pytest.approx(0.5)


def test_stronger_team_favored():
    engine = EloEngine()
    engine.ratings["Strong"] = 1800
    engine.ratings["Weak"] = 1400
    p = engine.win_probability("Strong", "Weak", neutral=True)
    assert p > 0.9


def test_winner_gains_elo_and_loser_loses_elo():
    engine = EloEngine()
    engine.process_match("A", "B", home_score=2, away_score=0, tournament="Friendly", neutral=True)
    assert engine.get("A") > STARTING_ELO
    assert engine.get("B") < STARTING_ELO


def test_ratings_are_zero_sum():
    engine = EloEngine()
    a_before, b_before = engine.get("A"), engine.get("B")
    engine.process_match("A", "B", home_score=3, away_score=1, tournament="Friendly", neutral=True)
    a_after, b_after = engine.get("A"), engine.get("B")
    assert (a_after - a_before) == pytest.approx(-(b_after - b_before))


def test_unplayed_match_does_not_change_ratings():
    engine = EloEngine()
    engine.process_match("A", "B", home_score=float("nan"), away_score=float("nan"),
                          tournament="FIFA World Cup", neutral=True)
    assert engine.get("A") == STARTING_ELO
    assert engine.get("B") == STARTING_ELO


def test_world_cup_moves_rating_more_than_friendly():
    e1, e2 = EloEngine(), EloEngine()
    e1.process_match("A", "B", 2, 0, tournament="FIFA World Cup", neutral=True)
    e2.process_match("A", "B", 2, 0, tournament="Friendly", neutral=True)
    assert abs(e1.get("A") - STARTING_ELO) > abs(e2.get("A") - STARTING_ELO)


def test_bigger_margin_moves_rating_more():
    e1, e2 = EloEngine(), EloEngine()
    e1.process_match("A", "B", 4, 0, tournament="Friendly", neutral=True)
    e2.process_match("A", "B", 1, 0, tournament="Friendly", neutral=True)
    assert (e1.get("A") - STARTING_ELO) > (e2.get("A") - STARTING_ELO)


def test_home_advantage_favors_non_neutral_home_team():
    engine = EloEngine()
    engine.ratings["Home"] = 1600
    engine.ratings["Away"] = 1600
    p_neutral = engine.win_probability("Home", "Away", neutral=True)
    p_home = engine.win_probability("Home", "Away", neutral=False, home_team="Home")
    assert p_home > p_neutral


def test_k_factor_tiers():
    assert k_factor("FIFA World Cup") == 60
    assert k_factor("FIFA World Cup qualification") == 40
    assert k_factor("UEFA Euro") == 50
    assert k_factor("UEFA Euro qualification") == 40
    assert k_factor("Friendly") == 20


def test_build_ratings_respects_cutoff_date():
    df = pd.DataFrame([
        {"date": "2020-01-01", "home_team": "A", "away_team": "B", "home_score": 3,
         "away_score": 0, "tournament": "Friendly", "neutral": True},
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 3,
         "away_score": 0, "tournament": "Friendly", "neutral": True},
    ])
    engine_full = build_ratings(df)
    engine_cutoff = build_ratings(df, cutoff_date="2021-01-01")
    # Two wins should move the rating further than one win
    assert (engine_full.get("A") - STARTING_ELO) > (engine_cutoff.get("A") - STARTING_ELO)
