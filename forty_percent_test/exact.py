"""Best pass probability over EVERY intraday strategy when prices are continuous (diffusions).

In a complete diffusion market a trader can turn equity e into any end-of-period payoff X >= A with E_Q[X] = e, where Q
is the no-edge law and A the lowest level the rules allow. With next value g (after the peak update), the best payoff
takes only values at the vertices of the concave hull of g and is monotone in the period's likelihood ratio, so its
cost and value are sums of normal probabilities. Payoffs are restricted to a price grid.

python exact.py     # overwrites results/EXACT2.json (96 cases, eight processes)
"""
from __future__ import annotations
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


def hull(k, g):
    idx = [0]
    for i in range(1, k.size):
        if g[i] <= g[idx[-1]]: continue
        while len(idx) > 1 and (g[idx[-1]] - g[idx[-2]]) * (k[i] - k[idx[-1]]) <= (g[i] - g[idx[-1]]) * (k[idx[-1]] - k[idx[-2]]): idx.pop()
        idx.append(i)
    return np.array(idx)


def best(g, k, e, r):
    """Value for equities e (measured from the lowest allowed level); payoffs k (k[0] = 0) with next values g."""
    j = hull(k, g); K, G = k[j], g[j]
    if r == 0.0 or j.size == 1: return np.interp(e, K, G)
    dk, dg = np.diff(K), np.diff(G); lm = np.log(dg / dk) / r; e = np.minimum(e, K[-1])
    lo, hi = np.full(e.size, lm.min() - 12.0), np.full(e.size, lm.max() + 12.0)
    for _ in range(46):                                            # cost falls as the multiplier a rises
        a = 0.5 * (lo + hi); cost = ndtr(-(a[:, None] - lm + 0.5 * r)) @ dk; up = cost > e
        lo, hi = np.where(up, a, lo), np.where(up, hi, a)
    a = 0.5 * (lo + hi)
    return G[0] + ndtr(-(a[:, None] - lm - 0.5 * r)) @ dg


def solve(rule, rho, H=90, T=3000.0, d=2000.0, L=1000.0, dx=50.0, m=1):
    n, D, S = int(round(T / dx)), int(round(d / dx)), int(round(L / dx)); r = rho / np.sqrt(m)
    if rule.startswith("live"): return _live(rule == "live_lock", r, H * m, n, D)
    dll = rule in ("fixed_dll", "close_dll"); hs = [0] if rule.startswith("fixed") else list(range(min(D, n - 1) + 1)); top = hs[-1]
    V = {h: np.concatenate([np.zeros(n - h + D), [1.0]]) for h in hs}                       # V[h][i]: equity h - D + i
    for _ in range(H):
        N = {}
        for h in hs:
            eq = np.arange(h - D, n + 1); g = V[h].copy()
            if len(hs) > 1:
                for i in np.nonzero(eq > h)[0]: q = min(int(eq[i]), top); g[i] = 1.0 if eq[i] == n else V[q][eq[i] - q + D]
            k = np.arange(eq.size, dtype=float); v = np.zeros(eq.size); v[-1] = 1.0
            if dll:
                for i in range(1, eq.size - 1): a = max(0, i - S); v[i] = best(g[a:], k[a:] - k[a], np.array([k[i] - k[a]]), r)[0]
            else: v[1:-1] = best(g, k, k[1:-1], r)
            N[h] = v
        V = N
    return float(V[0][D])


def _live(lock, r, steps, n, D):
    """Floor trails the live high: within one short period equity may end at most one grid step above the high."""
    tops = D if lock else n; V = [np.zeros(D + 2) for _ in range(tops)]; F = np.zeros(n + 1); F[-1] = 1.0
    k, q = np.arange(D + 2, dtype=float), np.arange(n + 1, dtype=float)
    for _ in range(steps):
        N = []
        for h in range(tops):
            g = V[h].copy(); g[-1] = 1.0 if h + 1 == n else (F[D] if lock and h + 1 == D else V[h + 1][D])
            v = np.zeros(D + 2); v[1:-1] = best(g, k, k[1:-1], r); N.append(v)
        if lock: G = F.copy(); G[1:-1] = best(F, q, q[1:-1], r); F = G
        V = N
    return float(V[0][D])


def job(a):
    t = time.time(); rule, rho, kw = a; return a, solve(rule, rho, **kw), time.time() - t


if __name__ == "__main__":
    R = (0.0, 0.05, 0.1, 0.2); J = [(u, x, dict(dx=dx)) for u in ("fixed", "close") for x in R for dx in (100.0, 50.0, 25.0)]
    J += [(u, x, dict(dx=dx)) for u in ("fixed_dll", "close_dll") for x in R for dx in (100.0, 50.0)]
    J += [(u, x, dict(dx=dx, m=m)) for u in ("live", "live_lock") for x in R for dx, m in ((100.0, 4), (100.0, 16), (50.0, 4), (50.0, 16))]
    J += [(u, .1, dict(dx=50.0, T=T, H=h)) for u in ("fixed", "close") for T in (2000.0, 3000.0, 4000.0, 6000.0) for h in (30, 90, 180)]
    out, P = {}, Path(__file__).parent / "results/EXACT2.json"
    with Pool(8) as p:
        for (u, x, kw), v, s in p.imap_unordered(job, J):
            key = f"{u}|{x}|" + ",".join(f"{a}={b:g}" for a, b in sorted(kw.items())); out[key] = v; print(key, round(v, 5), round(s), "s", flush=True)
            P.write_text(json.dumps(dict(sorted(out.items())), indent=1))
