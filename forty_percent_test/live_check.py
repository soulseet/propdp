"""Optimal play against a floor trailing the LIVE high, planned for $30 above the target; only true touches of the
target count as passes. Compare with Phi(Phi^-1(a) + rho sqrt(H)), a = exp(-int dm/(m-F(m))) (Theorems 2 and 3).

python live_check.py     # overwrites results/LIVE_CHECK.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm


def run(lock, rho, H=90, d=2000., T=3000., paths=20000, steps=40000, seed=7, extra=30.):
    """Size, simulated pass rate, ceiling, and ceiling for the planned (higher) target."""
    rng = np.random.default_rng(seed)
    if lock:                                                       # the floor stops at the starting balance
        G = lambda m: np.where(m <= d, np.exp(np.minimum(m, d) / d), np.e * np.maximum(m, d) / d)
        F = lambda m: np.minimum(m - d, 0.)
    else: G, F = (lambda m: np.exp(m / d)), (lambda m: m - d)
    top = float(G(np.array(T + extra))); z = norm.ppf(1 / top)
    t = H * (1 - (1 - np.linspace(0, 1, steps + 1)) ** 2)          # steps get shorter towards the deadline
    W, X, M, alive = np.zeros(paths), np.zeros(paths), np.zeros(paths), np.ones(paths, bool)
    for i in range(steps):
        dt = t[i + 1] - t[i]; dB = rho * dt + np.sqrt(dt) * rng.standard_normal(paths)     # what one unit of size earns
        tau = H - t[i]; q = (z * np.sqrt(H) + W) / np.sqrt(tau)                             # W: no-edge Brownian motion
        size_N = top * norm.pdf(q) / np.sqrt(tau); size_X = size_N * (M - F(M)) / G(M)      # the trader's size in dollars
        X = np.where(alive, X + size_X * dB, X); W = W + dB                                 # X is the actual account
        M = np.maximum(M, np.minimum(X, T)); passed = X >= T - 1e-9; dead = X <= F(M)
        alive &= ~(passed | dead); X = np.where(passed, T, X)
    a = 1 / float(G(np.array(T))); ceiling = lambda s: float(norm.cdf(norm.ppf(s) + rho * np.sqrt(H)))
    return a, float(np.mean(X >= T - 1e-9)), ceiling(a), ceiling(1 / top)


if __name__ == "__main__":
    out = {}
    for lock in (False, True):
        for rho in (0.0, .05, .1, .2):
            a, hit, th, th30 = run(lock, rho); out[f"{lock}|{rho}"] = dict(size=a, sim=hit, theory=th, theory_planned=th30)
            print("lock", lock, "rho", rho, "passes", round(hit, 4), "ceiling", round(th, 4), "for the planned target", round(th30, 4), flush=True)
    (Path(__file__).parent / "results/LIVE_CHECK.json").write_text(json.dumps(out, indent=1))
