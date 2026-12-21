# propdp

Code and results for the paper *Exact Optimal Position Sizing for Trailing-Drawdown Trading Evaluations: Dynamic
Programming, Intraday Monitoring, and the Zero-Skill Ceiling* (Adam Gohar, December 2026, manuscript).

A trailing-drawdown evaluation is passed by reaching a profit target before equity falls to a floor that trails the
highest close. This code solves for the position size, as a function of day, equity and peak, that maximises the
probability of passing. The solution is exact for a lattice model; selected policies are also simulated in the
continuous model.

**Every number here is computed from a model or simulated. None is a trading result, and nothing here is financial
advice.** No market data is used.

## Files
- `propdp.py`: the model, the lattice dynamic programme and the Monte Carlo simulators.
- `propdp_paper.py`: the experiments; writes `results/`.
- `test_propdp.py`: tests.
- `results/`: saved results, generated LaTeX tables and the figure.

## Run
```
pip install -r requirements.txt
python -m pytest -q
python propdp_paper.py --tables-only   # rebuild the tables from the saved results
python propdp_paper.py --quick         # smoke test on a coarse grid (overwrites the generated tables)
python propdp_paper.py                 # full run, about 50 minutes; overwrites results/
```

## Limits
- Daily P&L is a Brownian motion with a size-invariant Sharpe ratio, with no gaps through stops.
- One evaluation stage with a generic rule set; no fees, consistency rules or funded stage.
- Ten of the twenty main cells were also simulated in the continuous model; the other values are lattice values.

## How to cite
Gohar, A. (2026). *Exact Optimal Position Sizing for Trailing-Drawdown Trading Evaluations: Dynamic Programming,
Intraday Monitoring, and the Zero-Skill Ceiling.* Manuscript. https://github.com/soulseet/propdp

Builds on Hall, N. (2026), arXiv:2609.14859. See `THIRD_PARTY_NOTICES.md`.

## Licence
MIT, see `LICENSE`. `hall_algorithm_mc` is based on code by Nicholas Hall, also MIT; see `THIRD_PARTY_NOTICES.md`.
