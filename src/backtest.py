"""
backtest.py
Validates the Elo model honestly: ratings are built only on matches BEFORE
a cutoff date, then evaluated against matches AFTER that cutoff, so the
model never gets to see the answer before being scored on it.

Evaluation window: 2022-01-01 through 2025-12-31. That covers the 2022
World Cup, Euro 2024, Copa America 2024, and two years of qualifiers —
a genuinely out-of-sample stretch of high-stakes matches, cut off before
the 2026 World Cup itself so none of this tournament's own data leaks in.
"""

from __future__ import annotations

import math

import pandas as pd

from src.elo import build_ratings

TRAIN_CUTOFF = "2021-12-31"
EVAL_END = "2025-12-31"


def evaluate(matches: pd.DataFrame) -> dict:
    engine = build_ratings(matches, cutoff_date=TRAIN_CUTOFF)

    eval_df = matches[
        (matches["date"] > TRAIN_CUTOFF) & (matches["date"] <= EVAL_END)
    ].sort_values("date")
    eval_df = eval_df.dropna(subset=["home_score", "away_score"])

    n_total = 0
    n_decisive = 0
    n_correct = 0
    n_home_baseline_correct = 0
    log_loss_sum = 0.0
    draw_count = 0

    for row in eval_df.itertuples(index=False):
        home_elo = engine.get(row.home_team)
        away_elo = engine.get(row.away_team)
        neutral = bool(row.neutral)
        home_adj = 0.0 if neutral else 60.0
        p_home = engine.expected_score(home_elo + home_adj, away_elo)

        if row.home_score > row.away_score:
            outcome = "home"
        elif row.home_score < row.away_score:
            outcome = "away"
        else:
            outcome = "draw"
            draw_count += 1

        n_total += 1

        if outcome != "draw":
            n_decisive += 1
            favorite_correct = (p_home > 0.5 and outcome == "home") or (p_home < 0.5 and outcome == "away")
            n_correct += int(favorite_correct)
            n_home_baseline_correct += int(outcome == "home")  # "home team always wins" baseline

            p_actual = p_home if outcome == "home" else (1 - p_home)
            p_actual = min(max(p_actual, 1e-6), 1 - 1e-6)
            log_loss_sum += -math.log(p_actual)

        # advance the engine with this match's real result so ratings keep
        # updating chronologically through the eval window too
        engine.process_match(
            home=row.home_team, away=row.away_team,
            home_score=row.home_score, away_score=row.away_score,
            tournament=row.tournament, neutral=neutral,
        )

    return {
        "n_matches_evaluated": n_total,
        "n_decisive_matches": n_decisive,
        "draw_rate": draw_count / n_total if n_total else None,
        "elo_favorite_accuracy": n_correct / n_decisive if n_decisive else None,
        "home_always_wins_baseline_accuracy": n_home_baseline_correct / n_decisive if n_decisive else None,
        "avg_log_loss": log_loss_sum / n_decisive if n_decisive else None,
        "train_cutoff": TRAIN_CUTOFF,
        "eval_window": f"{TRAIN_CUTOFF} to {EVAL_END}",
    }


if __name__ == "__main__":
    df = pd.read_csv("data/results.csv")
    metrics = evaluate(df)
    for k, v in metrics.items():
        print(f"{k}: {v}")
