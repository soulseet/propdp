"""Theorem 4: (b-a)^2 = b(1-b)(exp(rho^2 H)-1) bounds the pass probability for any returns. Checks: a daily lottery
played against each rule, and linear programming over all daily distributions on a grid.

python any_returns.py     # overwrites results/ANY.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, linprog


def root(a, c): return (2*a + c + np.sqrt((2*a + c)**2 - 4*(1 + c)*a*a)) / (2*(1 + c))
def ceil_any(a, rho, H): return float(root(a, np.exp(rho*rho*H) - 1))


def odds(a, rho, H):
    p0 = 1 - (1 - a)**(1/H); return p0, brentq(lambda p: p - rho*np.sqrt(p*(1-p)) - p0, max(p0, rho*rho/(1+rho*rho)), .9999)
def lottery(a, rho, H): return float(1 - (1 - odds(a, rho, H)[1])**H)


def play(rho, rule, H=90, d=2000., T=3000., n=400000, seed=3):
    """All-or-nothing daily bets on the actual account: win jumps to T, loss costs the fair stake. Floor per rule."""
    rng = np.random.default_rng(seed); p0, p1 = odds(d/(d+T), rho, H) if rho else (1-(1-d/(d+T))**(1/H),)*2
    X, high, alive, passed, worst = np.zeros(n), np.zeros(n), np.ones(n, bool), np.zeros(n, bool), 0.
    for _ in range(H):
        stake = p0/(1-p0)*(T - X); win = rng.random(n) < p1; new = np.where(win, T, X - stake); worst = max(worst, float(stake.max()))
        X = np.where(alive, new, X); passed |= alive & win; high = np.maximum(high, np.where(alive & ~win, X, high))
        floor = -d if rule == "fixed" else np.minimum(high - d, 0.); alive &= ~win & (X > floor - 1e-6)
    return float(passed.mean()), worst


def lp(rho, H, a=.4, g=41):
    u, k = np.linspace(0, 1, g), np.sqrt(np.exp(rho*rho) - 1); v = np.zeros(g); v[-1] = 1
    for _ in range(H):
        w = v.copy()
        for i in range(g - 1):
            for mean in np.linspace(u[i], min(1, u[i] + k*.5), 25):
                s = linprog(-v, A_ub=[-(u - mean)**2], b_ub=[-((mean - u[i])/k)**2], A_eq=[np.ones(g), u], b_eq=[1, mean], bounds=(0, 1), method="highs")
                if s.status == 0: w[i] = max(w[i], -s.fun)
        v = w
    return dict(best=float(v[round(a*(g-1))]), bound=ceil_any(a, rho, H), max_excess=float(max(v[i] - ceil_any(u[i], rho, H) for i in range(g))))


if __name__ == "__main__":
    out = {"bound": {str(r): ceil_any(.4, r, 90) for r in (.05, .1, .2)}, "lottery": {str(r): lottery(.4, r, 90) for r in (.05, .1, .2)}, "played": {}, "lp": {}}
    for rule in ("fixed", "closing"):
        for r in (0., .1): out["played"][f"{rule}|{r}"], out["largest_stake"] = play(r, rule)
    for r, H in ((.3, 10), (.5, 4), (.1, 10)): out["lp"][f"{r}|{H}"] = lp(r, H)
    (Path(__file__).parent/"results/ANY.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
