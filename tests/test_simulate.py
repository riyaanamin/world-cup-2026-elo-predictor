import pytest

from src.elo import EloEngine
from src.simulate import CONFIRMED_SEMIFINAL_1, REMAINING_QUARTERFINALS, run_simulation, simulate_once


def _engine_with_ratings(**ratings):
    engine = EloEngine()
    engine.ratings.update(ratings)
    return engine


def test_champion_is_always_one_of_the_six_live_teams():
    engine = _engine_with_ratings(France=2200, Spain=2200, Norway=2000, England=2100,
                                   Argentina=2200, Switzerland=2000)
    live_teams = {*CONFIRMED_SEMIFINAL_1, *[t for pair in REMAINING_QUARTERFINALS for t in pair]}
    results = run_simulation(engine, n_simulations=200, seed=1)
    assert set(results["champion_probability"]) <= live_teams


def test_probabilities_sum_to_one():
    engine = _engine_with_ratings(France=2200, Spain=2200, Norway=2000, England=2100,
                                   Argentina=2200, Switzerland=2000)
    results = run_simulation(engine, n_simulations=500, seed=2)
    assert sum(results["champion_probability"].values()) == pytest.approx(1.0)


def test_france_and_spain_always_reach_semis():
    # They're already through — this isn't simulated, it's a given.
    engine = _engine_with_ratings(France=2200, Spain=2200, Norway=2000, England=2100,
                                   Argentina=2200, Switzerland=2000)
    results = run_simulation(engine, n_simulations=300, seed=3)
    assert results["semifinal_appearance_rate"]["France"] == 1.0
    assert results["semifinal_appearance_rate"]["Spain"] == 1.0


def test_much_stronger_team_wins_far_more_often():
    engine = _engine_with_ratings(France=2400, Spain=1400, Norway=2000, England=2000,
                                   Argentina=2000, Switzerland=2000)
    results = run_simulation(engine, n_simulations=2000, seed=4)
    assert results["champion_probability"].get("France", 0) > results["champion_probability"].get("Spain", 0)


def test_seed_gives_reproducible_results():
    engine = _engine_with_ratings(France=2200, Spain=2200, Norway=2000, England=2100,
                                   Argentina=2200, Switzerland=2000)
    r1 = run_simulation(engine, n_simulations=500, seed=99)
    r2 = run_simulation(engine, n_simulations=500, seed=99)
    assert r1 == r2


def test_reasonable_matchup_produces_reasonable_split():
    # Two evenly matched teams should each win a meaningful share, not a
    # near-100/0 split, across many simulations of a single match.
    engine = _engine_with_ratings(A=1500, B=1500)
    import random
    rng = random.Random(0)
    wins_a = sum(1 for _ in range(2000) if engine.win_probability("A", "B") > rng.random())
    assert 800 < wins_a < 1200
