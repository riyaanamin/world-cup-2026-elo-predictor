"""
elo.py
A standard international-football Elo rating system, in the tradition of
eloratings.net: K-factor scaled by match importance, a goal-difference
multiplier so a 4-0 counts for more than a 1-0, and a home-advantage bump
for non-neutral matches.

Because ratings update sequentially match-by-match in chronological order,
recent form is automatically weighted more heavily than old form: a team's
rating today already reflects everything that's happened since, there's no
separate "recency weight" needed on top of that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

STARTING_ELO = 1500.0
HOME_ADVANTAGE = 60.0  # Elo points added to the home side when not on neutral ground

# K-factor by competition weight (heavier = moves ratings more).
# Values are the standard eloratings.net tiers, collapsed onto this dataset's
# tournament names.
K_WORLD_CUP_FINALS = 60
K_CONTINENTAL_FINALS = 50   # Euro, Copa America, AFCON, Asian Cup finals
K_MAJOR_QUALIFIERS = 40     # World Cup / continental qualifiers, Nations League
K_FRIENDLY = 20


def k_factor(tournament: str) -> int:
    t = tournament.lower()
    if "world cup" in t and "qualif" not in t:
        return K_WORLD_CUP_FINALS
    if any(name in t for name in ["euro", "copa am", "cup of nations", "asian cup", "gold cup"]) and "qualif" not in t:
        return K_CONTINENTAL_FINALS
    if "qualif" in t or "nations league" in t:
        return K_MAJOR_QUALIFIERS
    return K_FRIENDLY


def _goal_diff_multiplier(goal_diff: int) -> float:
    """Standard eloratings.net-style multiplier: a 1-goal win counts as 1x,
    a 2-goal win ~1.5x, 3-goal ~1.75x, and it grows slowly (logarithmically)
    from there, so blowouts matter more but not linearly-without-bound."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


@dataclass
class EloEngine:
    ratings: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)  # per-match snapshots, for backtesting

    def get(self, team: str) -> float:
        return self.ratings.get(team, STARTING_ELO)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** (-(rating_a - rating_b) / 400.0))

    def process_match(
        self,
        home: str,
        away: str,
        home_score: float,
        away_score: float,
        tournament: str,
        neutral: bool,
    ) -> None:
        """Update ratings for one played match. Skips matches with no score
        (future/unplayed fixtures)."""
        if pd.isna(home_score) or pd.isna(away_score):
            return

        ra, rb = self.get(home), self.get(away)
        home_adj = 0.0 if neutral else HOME_ADVANTAGE
        expected_home = self.expected_score(ra + home_adj, rb)

        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5

        k = k_factor(tournament) * _goal_diff_multiplier(int(home_score - away_score))
        delta = k * (actual_home - expected_home)

        self.ratings[home] = ra + delta
        self.ratings[away] = rb - delta

        self.history.append({
            "date": None,  # filled in by caller if needed
            "home": home, "away": away,
            "pre_home_elo": ra, "pre_away_elo": rb,
            "expected_home": expected_home,
            "actual_home": actual_home,
        })

    def win_probability(self, team_a: str, team_b: str, neutral: bool = True, home_team: str | None = None) -> float:
        """P(team_a beats team_b), treating a draw as impossible — i.e. for
        a knockout tie that must produce a winner (extra time / penalties)."""
        ra, rb = self.get(team_a), self.get(team_b)
        if not neutral and home_team == team_a:
            ra += HOME_ADVANTAGE
        elif not neutral and home_team == team_b:
            rb += HOME_ADVANTAGE
        return self.expected_score(ra, rb)


def build_ratings(matches: pd.DataFrame, cutoff_date: str | None = None) -> EloEngine:
    """Run the Elo engine chronologically over every played match in
    `matches`, up to and including `cutoff_date` (inclusive) if given."""
    df = matches.sort_values("date").copy()
    if cutoff_date is not None:
        df = df[df["date"] <= cutoff_date]

    engine = EloEngine()
    for row in df.itertuples(index=False):
        engine.process_match(
            home=row.home_team,
            away=row.away_team,
            home_score=row.home_score,
            away_score=row.away_score,
            tournament=row.tournament,
            neutral=bool(row.neutral),
        )
    return engine
