"""One position size a day: the simple-sizing comparisons in "The 40% Test" (Section 5). Uses the solver in propdp.py.

python one_size_a_day.py     # writes results/EVAL_TEST.json (10 to 20 minutes)
No market data. All values are computed from a model or simulated; none is a trading result.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import binom, norm
sys.path.append(str(Path(__file__).resolve().parents[1]))          # in the public repository propdp.py is one folder up
import propdp as pd

OUT = Path(__file__).resolve().parent / "results"
RHOS = (0.0, 0.05, 0.10, 0.20)
RULES = {"fixed": dict(trailing=False), "fixed_dll": dict(trailing=False, dll=1000.0), "trail_lock": dict(lock=True),
         "trail": dict(), "firm": dict(lock=True, dll=1000.0)}


def envelope(alpha, info):
    """Largest pass probability of any strategy: size alpha, information info = rho^2 * days (Theorem 3)."""
    return norm.cdf(norm.ppf(alpha) + np.sqrt(info))


def effective_days(p, alpha, rho):
    """Days a perfect test of size alpha would need to pass a trader of daily Sharpe rho with probability p."""
    return float((max(norm.ppf(p) - norm.ppf(alpha), 0.0) / rho) ** 2)


def rules(kw, **over):
    return pd.Rules(intraday=True, take_profit=True, **{**kw, **over})


def acts(n=24):
    return np.concatenate([[0.0], np.geomspace(50, 12000, n)])


def main():
    t0, a = time.time(), 0.4
    res = {"envelope": {str(r): float(envelope(a, r * r * 90)) for r in RHOS}, "rules": {}, "general": {}, "naive": {}}
    for name, kw in RULES.items():
        r, row = rules(kw), {}
        lat = pd.Lattice(r, 50.0)
        for rho in RHOS:
            s = lat.solve(acts(), rho)
            c = {"dp": s.value}
            if rho:
                c["effective_days"] = effective_days(s.value, a, rho)
                sim = [pd.mc_continuous(r, lat.policy_sigma_fn(s), rho, 10000, sd, n_sub=32) for sd in (11, 12, 13, 14, 15)]
                c["sim"], c["sim_ci"] = float(np.mean(sim)), float(1.96 * np.std(sim, ddof=1) / 5 ** 0.5)
            row[str(rho)] = c
        res["rules"][name] = row
        print(name, {k: (round(v["dp"], 4), round(v.get("sim", 0), 4), round(v.get("effective_days", 0), 1)) for k, v in row.items()}, round(time.time() - t0), flush=True)
    for target in (2000.0, 3000.0, 4000.0, 6000.0):                      # does the result depend on the contract?
        for H in (30, 90, 180):
            for rho in (0.1,):
                al = 2000.0 / (2000.0 + target)
                v = {n: pd.Lattice(rules(RULES[n], target=target, horizon=H), 100.0).solve(acts(12), rho).value for n in ("fixed", "trail_lock")}
                v["envelope"] = float(envelope(al, rho * rho * H)); v["alpha"] = al
                res["general"][f"{target:g}|{H}|{rho}"] = v
                print(target, H, {k: round(x, 4) for k, x in v.items()}, flush=True)
    for sd in (200.0, 336.0, 600.0, 1000.0, 2000.0):                      # traders who do not game the rules
        res["naive"][f"{sd:g}"] = {n: [pd.Lattice(rules(RULES[n]), 50.0).solve(np.array([sd]), rho).value for rho in (0.0, 0.1)] for n in ("fixed", "trail_lock", "firm")}
        print("naive", sd, res["naive"][f"{sd:g}"], flush=True)
    res["passes_needed_5pct"] = {str(n): next((k for k in range(n + 1) if binom.sf(k - 1, n, a) <= 0.05), None) for n in (1, 2, 3, 4, 5, 6, 8, 10, 20)}
    res["at_least_one_pass"] = {str(n): 1 - (1 - a) ** n for n in (1, 2, 3, 5, 10)}
    res["days_needed"] = {f"{al}|{sr}": int(np.ceil(((norm.ppf(1 - al) + norm.ppf(0.8)) / (sr / 252 ** 0.5)) ** 2)) for al in (0.4, 0.2, 0.1, 0.05) for sr in (1, 2, 3)}
    OUT.mkdir(exist_ok=True); (OUT / "EVAL_TEST.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["passes_needed_5pct"], res["at_least_one_pass"], res["days_needed"], round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.exit(main())
