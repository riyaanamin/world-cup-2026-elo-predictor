# World Cup 2026 Title Probability Model

An Elo rating system trained on 49,500+ international football matches from 1872 to today, backtested honestly on held-out data, then used to Monte Carlo simulate the part of the 2026 World Cup that's actually still undecided.

## Why this isn't "simulate the whole tournament"

This project was built on July 11, 2026 — the World Cup is already down to its last 6 games. France and Spain have already won their quarterfinals and are through to the semifinal. Group stage, Round of 32, Round of 16, two of the four quarterfinals: all already happened, all real results, not something a model should pretend to "predict." So this doesn't simulate a hypothetical 48-team bracket from kickoff. It takes the actual current bracket state and Monte Carlo simulates forward from there: the two remaining quarterfinals (Norway-England, Argentina-Switzerland), both semifinals, and the final.

```
Confirmed: Semifinal 1 = France vs Spain
Simulated: QF3 Norway vs England, QF4 Argentina vs Switzerland
           → Semifinal 2 = winner(QF3) vs winner(QF4)
           → Final = winner(SF1) vs winner(SF2)
```

## The Elo model

Standard international-football Elo, in the tradition of [eloratings.net](https://www.eloratings.net/):

- **K-factor scaled by competition weight**: World Cup finals matches move ratings the most (K=60), continental championships next (K=50, Euro/Copa América/AFCON/Asian Cup), qualifiers and Nations League less (K=40), friendlies least (K=20).
- **Goal-difference multiplier**: a 4-0 win moves a rating more than a 1-0 win, on a log-ish curve so blowouts matter but don't dominate.
- **Home advantage**: +60 Elo for the home side in non-neutral matches (the dataset flags which matches were played at a neutral site — nearly everything in this World Cup, since it's neutral-site knockout football).
- **Recency**: there's no separate "recency weight" bolted on. Because ratings update sequentially in chronological order, a team's current rating already reflects its recent run of form — Norway's Elo today is high specifically because it just beat Brazil, not because of a decayed average over years of history.

Full implementation in `src/elo.py`.

## Does it actually work? (backtest)

Ratings are built only on matches through 2021-12-31, then evaluated against every decisive match from 2022-01-01 through 2025-12-31 (the 2022 World Cup, Euro 2024, Copa América 2024, two years of qualifiers — 3,287 decisive matches) — a genuine out-of-sample test, cut off before the 2026 tournament so nothing from this World Cup leaks into its own evaluation.

| Metric | Value |
|---|---|
| Elo-favorite accuracy (decisive matches) | **77.8%** |
| "Home team always wins" baseline | 61.7% |
| Average log loss | 0.465 |
| Draw rate in the eval window | 22.8% |

Reproduce it: `python -m src.backtest`

The 77.8% is picking the correct winner of matches that had no draw available (accuracy on 3-way outcomes including draws is a different, harder number — see Limitations). It clears the "home team always wins" baseline by 16 points, which is the bar an Elo model actually needs to clear to be worth using over just watching FIFA rankings.

## Current title probabilities

Ratings as of the last completed match (2026-07-10), 10,000 Monte Carlo simulations of the remaining bracket:

| Team | Championship probability |
|---|---|
| Spain | 33.1% |
| France | 28.1% |
| Argentina | 23.8% |
| England | 10.3% |
| Norway | 2.9% |
| Switzerland | 1.8% |

![Championship probabilities](results/champion_probabilities.png)

Spain and France are favored as the two highest-Elo teams left, with Argentina close behind. Norway's low number isn't a knock on their run so far, reaching a first-ever World Cup quarterfinal is already a huge result, it's just that beating England, then likely France or Spain, then likely Argentina, is a lot of upsets in a row to stack together.

Reproduce it: `python -m src.simulate`

## Running it

```bash
pip install -r requirements.txt
python -m src.backtest      # validates the model on 2022-2025 data
python -m src.simulate       # current Elo ratings + 10k-sim bracket forecast
pytest tests/                 # 17 tests covering the Elo engine and the simulator
```

## What this deliberately doesn't do

- **No scoreline prediction.** A classifier or Dixon-Coles model that predicts exact scores adds a lot of moving parts (attack/defense strength per team, a goals distribution assumption) for a payoff that's hard to validate reliably at this sample size per team. Win probability is the thing Elo is actually good at; scorelines would be a separate, shakier project.
- **No draw modeling for knockout matches.** Extra time and penalties mean every knockout match produces a winner, so each simulated match is a single win-probability draw, not a 3-way win/draw/loss model. That 3-way model does exist implicitly in the Elo *update* step (used during training on group-stage-style matches), just not in the knockout simulation.
- **No player-level information.** Injuries, suspensions (Jarrell Quansah is suspended for England's quarterfinal, for instance), and squad rotation aren't in this model at all. Elo only knows team-level historical results.

## Project layout

```
data/results.csv         Historical international results, 1872-2026
src/elo.py                 Elo rating engine
src/backtest.py             Out-of-sample validation
src/simulate.py              Monte Carlo bracket simulation
tests/                        17 tests covering both
results/                       Saved simulation output and chart
```

## Data source

[martj42/international_results](https://github.com/martj42/international_results) — a maintained, commonly-used dataset of men's international football results going back to the first official international match in 1872.

## License

MIT, see `LICENSE`.
