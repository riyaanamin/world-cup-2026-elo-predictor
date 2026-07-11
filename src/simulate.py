"""
simulate.py
Monte Carlo simulation of what's actually left of the 2026 World Cup.

As of this dataset's last completed match (2026-07-10), the bracket is:
  - France and Spain have already won their quarterfinals and are through
    to the semifinal (Semifinal 1: France vs Spain).
  - Quarterfinal 3 (Norway vs England) and Quarterfinal 4 (Argentina vs
    Switzerland) haven't been played yet — those are simulated too, and
    their winners meet in Semifinal 2.

This deliberately does NOT re-simulate anything that already happened
(the group stage, Round of 32, Round of 16, or QF1/QF2) — those are
historical fact, not something a model should be "predicting." Only the
genuinely undecided matches are simulated.

Every knockout match is treated as decisive (extra time + penalties mean
draws aren't a possible final outcome), so each match is simulated as a
single Bernoulli draw from the Elo win probability.
"""

from __future__ import annotations

import random
from collections import Counter

from src.elo import EloEngine

# Confirmed as of 2026-07-10 (see data/results.csv)
CONFIRMED_SEMIFINAL_1 = ("France", "Spain")
REMAINING_QUARTERFINALS = [
    ("Norway", "England"),
    ("Argentina", "Switzerland"),
]


def _play(engine: EloEngine, team_a: str, team_b: str, rng: random.Random) -> str:
    p_a = engine.win_probability(team_a, team_b, neutral=True)
    return team_a if rng.random() < p_a else team_b


def simulate_once(engine: EloEngine, rng: random.Random) -> dict[str, str]:
    qf3_winner = _play(engine, *REMAINING_QUARTERFINALS[0], rng)
    qf4_winner = _play(engine, *REMAINING_QUARTERFINALS[1], rng)

    sf1_winner = _play(engine, *CONFIRMED_SEMIFINAL_1, rng)
    sf2_winner = _play(engine, qf3_winner, qf4_winner, rng)

    champion = _play(engine, sf1_winner, sf2_winner, rng)

    return {
        "qf3_winner": qf3_winner,
        "qf4_winner": qf4_winner,
        "sf1_winner": sf1_winner,
        "sf2_winner": sf2_winner,
        "champion": champion,
    }


def run_simulation(engine: EloEngine, n_simulations: int = 10_000, seed: int | None = None) -> dict:
    rng = random.Random(seed)
    champion_counts: Counter[str] = Counter()
    finalist_counts: Counter[str] = Counter()
    semifinalist_counts: Counter[str] = Counter()

    for _ in range(n_simulations):
        result = simulate_once(engine, rng)
        champion_counts[result["champion"]] += 1
        finalist_counts[result["sf1_winner"]] += 1
        finalist_counts[result["sf2_winner"]] += 1
        for team in (*CONFIRMED_SEMIFINAL_1, result["qf3_winner"], result["qf4_winner"]):
            semifinalist_counts[team] += 1

    def to_probs(counter: Counter) -> dict[str, float]:
        return {team: count / n_simulations for team, count in counter.most_common()}

    return {
        "n_simulations": n_simulations,
        "champion_probability": to_probs(champion_counts),
        "finalist_probability": to_probs(finalist_counts),
        # every one of these 6 teams is a "semifinalist" by construction; this
        # is really P(reaching the final via that specific semifinal slot)
        "semifinal_appearance_rate": to_probs(semifinalist_counts),
    }


if __name__ == "__main__":
    import json
    import pandas as pd
    from src.elo import build_ratings

    df = pd.read_csv("data/results.csv")
    engine = build_ratings(df, cutoff_date="2026-07-10")

    for team in ["France", "Spain", "Norway", "England", "Argentina", "Switzerland"]:
        print(f"{team}: Elo {engine.get(team):.0f}")

    results = run_simulation(engine, n_simulations=10_000, seed=42)
    print(json.dumps(results, indent=2))
