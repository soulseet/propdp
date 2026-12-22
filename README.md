# propdp

Code and saved results for two manuscripts by Adam Gohar on retail trading evaluations: contracts that a trader passes by
reaching a profit target before a loss limit.

**Every number here is proved, computed from a model or simulated. None is a trading result, and nothing here is
financial advice.** No market data is used.

## The 40% Test: What Passing a Trading Evaluation Proves

An evaluation is a hypothesis test of "this trader has no edge". For a common contract (target $3,000, loss limit $2,000,
90 days):

| Loss limit | Best pass probability, no edge | Best, daily Sharpe ratio 0.1 | Evidence in 90 days |
|---|---|---|---|
| Fixed | 0.400 | 0.757 | 90 days |
| Trails the highest live balance | 0.223 | 0.574 | 90 days |
| Trails the highest closing balance | 0.400 | 0.677 | about 51 days |

The table assumes continuous prices and continuous monitoring. The bound of 0.400 for a fixed limit or a closing trail holds
for any strategy and any returns, if losses cannot jump past the limit. With jumps, the three rules are nearly the same test.
The bound for any returns at a daily Sharpe ratio of 0.1 is 0.841.

Code in [`forty_percent_test/`](forty_percent_test):

| File | What it does | Writes to `results/` | Time |
|---|---|---|---|
| `exact.py` | best strategy over all intraday strategies | `EXACT2.json` | 6 minutes |
| `extra_cases.py` | 26 more closing-trail cases | a new file you name | 35 seconds |
| `any_returns.py` | the bound for any returns, and its checks | `ANY.json` | 30 seconds |
| `live_check.py` | simulation of the live-trail theorem | `LIVE_CHECK.json` | 5 minutes |
| `one_size_a_day.py` | traders who choose one size a day | `EVAL_TEST.json` | 11 minutes |
| `make_paper.py` | tables, numbers and figure from the saved results | `.tex` files, `fig_test.pdf`, `fig_test.png` | seconds |

```
pip install -r requirements.txt
python -m pytest -q              # under a minute
cd forty_percent_test
python extra_cases.py --check    # the saved cases are complete
python make_paper.py             # rebuild the tables and figure from the saved results
```

The other scripts **overwrite the saved results**, so run them in a copy of the repository. Times are for one 16-thread
desktop with several scripts running at once. On 22 December 2026 all five result
files were recreated from an empty folder and were identical to the saved ones (Python 3.15.2, numpy 2.5.4, scipy 1.18.1).

## Earlier manuscript: exact position sizing

*Exact Optimal Position Sizing for Trailing-Drawdown Trading Evaluations: Dynamic Programming, Intraday Monitoring, and the
Zero-Skill Ceiling.* It solves for the position size, as a function of day, equity and peak, that maximises the probability
of passing. The solution is exact for a lattice model; selected policies are also simulated in the continuous model.

- `propdp.py`: the model, the lattice dynamic programme and the Monte Carlo simulators. The 40% Test uses it too.
- `propdp_paper.py`: the experiments; writes `results/`.
- `test_propdp.py`: tests.
- `results/`: saved results, generated LaTeX tables and the figure.

```
python propdp_paper.py --tables-only   # rebuild the tables from the saved results
python propdp_paper.py --quick         # smoke test on a coarse grid (overwrites the generated tables)
python propdp_paper.py                 # full run, about 50 minutes; overwrites results/
```

Its limits: daily P&L is a Brownian motion with a size-invariant Sharpe ratio, with no gaps through stops. It covers one
evaluation stage with a generic rule set, without fees, consistency rules or a funded stage. Ten of the twenty main cells
were also simulated in the continuous model; the other values are lattice values.

## How to cite
Gohar, A. (2026). *The 40% Test: What Passing a Trading Evaluation Proves.* Manuscript. https://github.com/soulseet/propdp

Gohar, A. (2026). *Exact Optimal Position Sizing for Trailing-Drawdown Trading Evaluations: Dynamic Programming, Intraday
Monitoring, and the Zero-Skill Ceiling.* Manuscript. https://github.com/soulseet/propdp

Both build on Hall, N. (2026), arXiv:2609.14859. See `THIRD_PARTY_NOTICES.md`.

## AI use
Claude (Anthropic) derived the proofs, wrote the code and drafted the text. Codex (OpenAI) checked the results. The author directed and reviewed the work and takes full responsibility for it. No human expert has checked the proofs.

## Licence
MIT, see `LICENSE`. `hall_algorithm_mc` is based on code by Nicholas Hall, also MIT; see `THIRD_PARTY_NOTICES.md`.
