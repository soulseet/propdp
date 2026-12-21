"""propdp: exact dynamic programming for position sizing under trailing-drawdown evaluations.

Standalone: numpy and scipy only.

Model. Each trading day the trader picks a size, expressed as sigma, the standard deviation of the day's P&L. Within
the day P&L follows a Brownian motion with drift rho * sigma and volatility sigma (one day = one time unit): rho is
the daily Sharpe ratio, a property of the strategy that sizing cannot change. Rules:
- pass if the day's close is >= target (checked at the close, as in Hall 2026, arXiv 2609.14859);
- the floor is peak - trail, where peak is the highest close so far (the start, 0, included) before today;
  `lock=True` stops it at the start (as some firms do); `trailing=False` keeps it at -trail (fixed barrier);
- `intraday=False` (Hall's model): fail if the close is <= floor;
  `intraday=True`: fail as soon as P&L touches the floor during the day;
- `dll`: the day ends at -dll as soon as P&L touches it during the day (a daily loss limit with no gap-through);
- after `horizon` days without a pass the attempt fails.
Barrier touches inside the day use the Brownian-bridge (reflection) law, so a day can only end at a barrier, never
below it. Without that, a stop applied to the close alone hands a zero-skill trader a free option.

- `take_profit`: the position is closed as soon as P&L touches the target during the day, which passes.
Equity lives on multiples of dx. With close-only rules and no take-profit, closes are rounded to the nearest cell.
Otherwise untouched closes are split between the two neighbouring lattice points so that their mean is kept, with the
exceptions listed in `Lattice.transition`; with a take-profit, part of the untouched mass just below the target
therefore counts as a pass. `Lattice.solve` is the exact optimum of this lattice model, not of the continuous model;
the tests compare the two by simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import log_ndtr, ndtr


@dataclass(frozen=True)
class Rules:
    target: float = 3000.0
    trail: float = 2000.0
    horizon: int = 90
    lock: bool = False
    dll: float | None = None
    trailing: bool = True
    intraday: bool = False
    take_profit: bool = False    # the trader flattens as soon as equity touches the target (a resting order)


def _log_dphi(lo, hi):
    """log(Phi(hi) - Phi(lo)) for lo <= hi, stable in both tails (-inf where the interval is empty)."""
    lo, hi = np.broadcast_arrays(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        ra, rb = log_ndtr(-lo), log_ndtr(-hi)
        right = ra + np.log1p(-np.exp(rb - ra))
        la, lb = log_ndtr(hi), log_ndtr(lo)
        left = la + np.log1p(-np.exp(lb - la))
    out = np.where(lo > 0, right, left)
    return np.where(hi > lo, out, -np.inf)


def survivor_mass(lo, hi, mu: float, s: float, a: float = np.inf, u: float = np.inf):
    """P(close in [lo, hi) and the path stays strictly inside (-a, u) all day), by the method of images with the
    Girsanov drift factor. Drift mu and sd s over one day; [lo, hi) inside [-a, u]; a or u may be inf."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if np.isfinite(a) and np.isfinite(u):
        w = a + u
        K = int(math.ceil((8.0 * s + w) / (2.0 * w))) + 1
        k = np.arange(-K, K + 1)
        c = np.concatenate([2.0 * k * w, 2.0 * u + 2.0 * k * w])
        sign = np.concatenate([np.ones(k.size), -np.ones(k.size)])
    elif np.isfinite(a):
        c, sign = np.array([0.0, -2.0 * a]), np.array([1.0, -1.0])
    elif np.isfinite(u):
        c, sign = np.array([0.0, 2.0 * u]), np.array([1.0, -1.0])
    else:
        c, sign = np.array([0.0]), np.array([1.0])
    c = c[:, None]
    z = mu * c / (s * s) + _log_dphi((lo[None, :] - c - mu) / s, (hi[None, :] - c - mu) / s)
    return np.maximum((sign[:, None] * np.exp(z)).sum(axis=0), 0.0)


def survivor_moments(lo, hi, mu: float, s: float, a: float = np.inf, u: float = np.inf):
    """(mass, first moment) of the untouched closes in each [lo, hi): same image sum as survivor_mass, plus
    E[close; close in [lo, hi), no touch] term by term (a Gaussian with mean c + mu has first moment
    (c + mu) dPhi + s (phi(z_lo) - phi(z_hi)))."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if np.isfinite(a) and np.isfinite(u):
        w = a + u
        K = int(math.ceil((8.0 * s + w) / (2.0 * w))) + 1
        k = np.arange(-K, K + 1)
        c = np.concatenate([2.0 * k * w, 2.0 * u + 2.0 * k * w])
        sign = np.concatenate([np.ones(k.size), -np.ones(k.size)])
    elif np.isfinite(a):
        c, sign = np.array([0.0, -2.0 * a]), np.array([1.0, -1.0])
    elif np.isfinite(u):
        c, sign = np.array([0.0, 2.0 * u]), np.array([1.0, -1.0])
    else:
        c, sign = np.array([0.0]), np.array([1.0])
    c = c[:, None]
    g = mu * c / (s * s)
    zl, zh = (lo[None, :] - c - mu) / s, (hi[None, :] - c - mu) / s
    mterm = np.exp(g + _log_dphi(zl, zh))
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    with np.errstate(over="ignore", invalid="ignore"):
        pl = np.where(np.isfinite(zl), np.exp(g - 0.5 * zl * zl - half_log_2pi), 0.0)
        ph = np.where(np.isfinite(zh), np.exp(g - 0.5 * zh * zh - half_log_2pi), 0.0)
    mass = (sign[:, None] * mterm).sum(axis=0)
    mom = (sign[:, None] * ((c + mu) * mterm + s * (pl - ph))).sum(axis=0)
    return np.maximum(mass, 0.0), mom


def exit_up_prob(y, mu: float, s: float, a: float, u: float):
    """P(a Brownian motion from y in [-a, u], drift mu, sd s per unit time, reaches u before -a), no deadline."""
    y = np.asarray(y, dtype=float)
    w = a + u
    th = 2.0 * mu / (s * s)
    if abs(th * w) < 1e-9:
        return (y + a) / w
    return np.expm1(-th * (y + a)) / np.expm1(-th * w)


def floor_of(peak, rules: Rules):
    """Loss floor for a peak close (scalars and arrays)."""
    peak = np.asarray(peak, dtype=float)
    if not rules.trailing:
        return np.full_like(peak, -rules.trail)
    f = peak - rules.trail
    return np.minimum(f, 0.0) if rules.lock else f


def fixed_barrier_pass(m: float, s: float, d: float, t: float) -> float:
    """Continuous Brownian motion, drift m and sd s per day, fixed barriers +t and -d: P(hit +t first)."""
    if abs(m) < 1e-12:
        return d / (d + t)
    th = 2.0 * m / (s * s)
    return (math.exp(th * d) - 1.0) / (math.exp(th * d) - math.exp(-th * t))


def survivor_cdf(x, mu: float, s: float, a: float):
    """P(close <= x and the day's low stays above -a), for x >= -a; drift mu and sd s over the day."""
    x = np.asarray(x, dtype=float)
    c = -2.0 * mu * a / (s * s)
    direct = ndtr((x - mu) / s) - ndtr((-a - mu) / s)
    mirror = np.exp(c + log_ndtr((x + 2.0 * a - mu) / s)) - np.exp(c + log_ndtr((a - mu) / s))
    return np.maximum(direct - mirror, 0.0)


def _day_barrier(e, floor, rules: Rules):
    """Distance below today's start at which the day is killed (inf = none)."""
    a = np.full(np.shape(e), np.inf)
    if rules.intraday:
        a = np.asarray(e, dtype=float) - floor
    if rules.dll is not None:
        a = np.minimum(a, rules.dll)
    return a


def mc_continuous(rules: Rules, sigma_fn, rho: float, n_paths: int, seed: int, n_sub: int = 64) -> float:
    """Monte Carlo of the continuous model under any sizing rule sigma_fn(day, equity, peak) -> sd (arrays).
    Each day is Gaussian sub-steps with an exact Brownian-bridge touch test for each barrier in every step. With two
    barriers the steps are made fine enough (sd per step <= a quarter of the gap) that one step cannot cross both;
    when the day's sd is at least twice the gap, the day ends at a barrier with probability > 1 - 1e-8, and the side
    is drawn from the exact exit probability instead."""
    rng = np.random.default_rng(seed)
    eq = np.zeros(n_paths)
    peak = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    passed = np.zeros(n_paths, dtype=bool)
    up = rules.target if rules.take_profit else np.inf
    for t in range(rules.horizon):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        s = np.asarray(sigma_fn(t, eq[idx], peak[idx]), dtype=float) * np.ones(idx.size)
        fl = floor_of(peak[idx], rules)
        low = fl.copy() if rules.intraday else np.full(idx.size, -np.inf)
        if rules.dll is not None:
            low = np.maximum(low, eq[idx] - rules.dll)
        x = eq[idx].copy()
        live = s > 0
        gap = up - low                                   # inf unless both barriers exist
        jump = live & np.isfinite(gap) & (s >= 2.0 * gap)
        if jump.any():
            a_, w_, th = (x - low)[jump], gap[jump], 2.0 * rho / s[jump]
            with np.errstate(over="ignore", invalid="ignore"):
                h = np.where(np.abs(th * w_) < 1e-9, a_ / w_, np.expm1(-th * a_) / np.expm1(-th * w_))
            x[jump] = np.where(rng.random(h.size) < h, up, low[jump])
            live &= ~jump
        ratio = np.where(live & np.isfinite(gap), s / np.where(np.isfinite(gap), gap, 1.0), 0.0)
        steps = max(n_sub, int(math.ceil(16.0 * float(ratio.max(initial=0.0)) ** 2)))
        dt = 1.0 / steps
        for _ in range(steps):
            m = np.flatnonzero(live)
            if m.size == 0:
                break
            sm = s[m]
            v = sm * sm * dt
            x0 = x[m]
            x1 = x0 + rng.normal(rho * sm * dt, sm * math.sqrt(dt))
            with np.errstate(over="ignore", invalid="ignore"):
                pu = np.where(x1 >= up, 1.0, np.exp(-2.0 * (up - x0) * (up - x1) / v)) if np.isfinite(up) else 0.0
                pl = np.where(x1 <= low[m], 1.0, np.exp(-2.0 * (x0 - low[m]) * (x1 - low[m]) / v))
            pl = np.where(np.isfinite(low[m]), pl, 0.0)
            r = rng.random(m.size)
            hit_up = r < pu
            hit_low = ~hit_up & (rng.random(m.size) < pl)
            x1 = np.where(hit_up, up, np.where(hit_low, low[m], x1))
            x[m] = x1
            live[m[hit_up | hit_low]] = False
        win = x >= rules.target - 1e-9
        ruin = ~win & (x <= fl + 1e-9)
        eq[idx] = x
        peak[idx] = np.maximum(peak[idx], x)
        passed[idx[win]] = True
        alive[idx[win | ruin]] = False
    return float(passed.mean())


def mc_fixed(mu_d: float, sd_d: float, rules: Rules, n_paths: int, seed: int) -> tuple[float, float]:
    """Monte Carlo of the continuous model with one fixed size. Returns P(pass) and mean days among passers.
    With take_profit the day needs the sub-step simulator (no days-to-pass then: nan)."""
    if rules.take_profit:
        return mc_continuous(rules, lambda t, e, h: sd_d, mu_d / sd_d, n_paths, seed), float("nan")
    rng = np.random.default_rng(seed)
    eq = np.zeros(n_paths)
    peak = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    passed = np.zeros(n_paths, dtype=bool)
    day = np.full(n_paths, np.nan)
    for t in range(rules.horizon):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        fl = floor_of(peak[idx], rules)
        a = _day_barrier(eq[idx], fl, rules)
        x = rng.normal(mu_d, sd_d, idx.size)
        if np.isfinite(a).any():
            fin = np.isfinite(a)
            touched = np.zeros(idx.size, dtype=bool)
            touched[fin] = (x[fin] <= -a[fin]) | (
                rng.random(fin.sum()) < np.exp(-2.0 * a[fin] * np.maximum(x[fin] + a[fin], 0.0) / sd_d ** 2))
            x = np.where(touched, -a, x)
        e = eq[idx] + x
        win = e >= rules.target
        ruin = ~win & (e <= fl + 1e-9)
        eq[idx] = e
        peak[idx] = np.maximum(peak[idx], e)
        passed[idx[win]] = True
        day[idx[win]] = t + 1
        alive[idx[win | ruin]] = False
    return float(passed.mean()), float(np.nanmean(day[passed])) if passed.any() else float("nan")


def _units(x: float, dx: float) -> int:
    u = x / dx
    if abs(u - round(u)) > 1e-9:
        raise ValueError(f"{x} is not a multiple of dx={dx}")
    return int(round(u))


@dataclass
class Solution:
    value: float                 # P(pass) from the start under the optimal (or the only) policy
    sigmas: np.ndarray           # the action set, dollars of daily sd
    policy: np.ndarray           # [day, peak_u, equity_u - emin] -> index into sigmas
    kernels: np.ndarray          # [barrier index, action, jump + N] probabilities; see Lattice.barrier_index
    drift_per_sd: float
    lattice: "Lattice"

    def sigma_at(self, day: int, peak: float, equity: float) -> float:
        lat = self.lattice
        return float(self.sigmas[self.policy[day, _units(peak, lat.dx), _units(equity, lat.dx) - lat.emin]])


class Lattice:
    def __init__(self, rules: Rules, dx: float):
        self.rules, self.dx = rules, float(dx)
        self.T = _units(rules.target, dx)
        self.D = _units(rules.trail, dx)
        self.N = self.T + self.D                    # no jump larger than this can matter
        self.dll_u = None if rules.dll is None else _units(rules.dll, dx)
        self.emin = -self.D + 1                     # lowest live equity, in units
        # barrier sizes (units below the day's start, 0 = none) with one kernel each. Intraday: the index is the
        # size, up to the largest distance to the floor (capped by the dll). Close-only: one kernel, the dll's.
        if rules.intraday:
            amax = max(self.D, self.T - 1)
            self.barriers = np.arange(0, (amax if self.dll_u is None else min(amax, self.dll_u)) + 1)
        else:
            self.barriers = np.array([self.dll_u or 0])

    def floor_u(self, h):
        h = np.asarray(h)
        if not self.rules.trailing:
            return np.full_like(h, -self.D)
        f = h - self.D
        return np.minimum(f, 0) if self.rules.lock else f

    def barrier_index(self, e, h):
        """Barrier (units below today's start) for states (e, h); 0 = none. Equals the index into `barriers`."""
        e = np.asarray(e)
        if not self.rules.intraday:
            return np.zeros(e.shape, dtype=np.int64)
        a = e - self.floor_u(h)
        return a if self.dll_u is None else np.minimum(a, self.dll_u)

    def kernel(self, sigmas, drift_per_sd: float, a: int | None = None) -> np.ndarray:
        """[action, jump + N]. a = barrier in units (None: the rules' dll if any, else none; 0: none)."""
        if a is None:
            a = self.dll_u or 0
        j = np.arange(-self.N, self.N + 1)
        lo, hi = (j - 0.5) * self.dx, (j + 0.5) * self.dx
        k = np.zeros((len(sigmas), j.size))
        for i, s in enumerate(np.asarray(sigmas, dtype=float)):
            if s <= 0.0:
                k[i, self.N] = 1.0                  # no trade
                continue
            mu = drift_per_sd * s
            if a == 0:
                c = ndtr((hi - mu) / s) - ndtr((lo - mu) / s)
                c[0] = ndtr((hi[0] - mu) / s)
            else:
                A = a * self.dx
                c = np.zeros(j.size)
                up = j > -a
                c[up] = survivor_cdf(np.maximum(hi[up], -A), mu, s, A) - survivor_cdf(np.maximum(lo[up], -A), mu, s, A)
                big = mu + 40.0 * s + A
                c[-1] = survivor_cdf(big, mu, s, A) - survivor_cdf(lo[-1], mu, s, A)   # upper tail of survivors
                c[j == -a] = max(1.0 - c[up].sum(), 0.0)    # killed at the barrier (plus survivors rounded to it)
            if a == 0:
                c[-1] = 1.0 - ndtr((lo[-1] - mu) / s)
            k[i] = c / c.sum()
        return k

    def transition(self, e: int, h: int, sigmas, rho: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact one-day law from equity e and peak h (units), for any rule set: [action, next equity in
        floor+1 .. target-1] and [action] pass probability; the rest of the mass fails. Intraday touches use the
        two-barrier image law. Untouched closes between two lattice points are split between them so that their
        mean is kept (mean-preserving: no drift is created by rounding, so a zero-skill lattice stays a martingale),
        except where the next-day value jumps: a close just above a close-only floor stays alive (all to the point
        above), and without a take-profit a close just below the target is not a pass (all to the point below)."""
        r, dx, T = self.rules, self.dx, self.T
        F = int(self.floor_u(h))
        ks = np.arange(F + 1, T)
        U = (T - e) * dx if r.take_profit else np.inf
        A = (e - F) * dx if r.intraday else np.inf
        stop = None                                     # equity where a daily-loss stop leaves the trader alive
        if r.dll is not None and r.dll < A:
            A = r.dll
            if e - self.dll_u > F:
                stop = e - self.dll_u
        jlo = max(F - e, -int(round(A / dx))) if np.isfinite(A) else F - e
        pts = np.arange(jlo, T - e + 1)                 # lattice points (relative units) bounding the intervals
        left, right = pts[:-1] * dx, pts[1:] * dx
        lo, hi = np.maximum(left, -A), np.minimum(right, U)
        mid = 0.5 * (lo + hi)
        k_left, k_right = e + pts[:-1] - F, e + pts[1:] - F            # index into [F, ..., T]
        out = np.zeros((len(sigmas), ks.size))
        pas = np.zeros(len(sigmas))
        for i, s in enumerate(np.asarray(sigmas, dtype=float)):
            if s <= 0.0:
                out[i, ks == e] = 1.0
                continue
            mu = rho * s
            both = np.isfinite(A) and np.isfinite(U)
            if both and s >= 2.0 * (A + U):            # survival to the close is below 1e-8
                surv, ybar = np.zeros(lo.size), mid
            else:
                surv, mom = survivor_moments(lo, hi, mu, s, A, U)
                ybar = np.clip(np.where(surv > 1e-300, mom / np.maximum(surv, 1e-300), mid), lo, hi)
            S = surv.sum()
            if both:
                # P(touch U first today) = h(0) - E[h(close); no touch], over every untouched path: also the ones
                # that close at or below a close-only floor (they fail at the close, but they did not touch U)
                pu = float(exit_up_prob(0.0, mu, s, A, U) - (surv * exit_up_prob(ybar, mu, s, A, U)).sum())
                if (F - e) * dx > -A:
                    edges = np.unique(np.append(np.arange(-A, (F - e) * dx, dx), (F - e) * dx))
                    m_low = survivor_mass(edges[:-1], edges[1:], mu, s, A, U)
                    pu -= float((m_low * exit_up_prob(0.5 * (edges[:-1] + edges[1:]), mu, s, A, U)).sum())
            elif np.isfinite(U):
                pu = 1.0 - S - float(survivor_mass([-np.inf], [(F - e) * dx], mu, s, np.inf, U)[0])
            else:
                pu = float(survivor_mass([(T - e) * dx], [np.inf], mu, s, A, np.inf)[0])
            pu = min(max(pu, 0.0), 1.0 - S)
            w_up = np.clip((ybar - left) / dx, 0.0, 1.0)
            if not r.intraday and jlo == F - e:
                w_up[0] = 1.0                           # alive above a close-only floor
            if not r.take_profit:
                w_up[-1] = 0.0                          # below the target is not a pass
            vec = np.zeros(T - F + 1)                   # [F (fail), F+1, ..., T-1, T (pass)]
            np.add.at(vec, k_left, surv * (1.0 - w_up))
            np.add.at(vec, k_right, surv * w_up)
            out[i] = vec[1:-1]
            pas[i] = pu + vec[-1]
            if stop is not None:
                out[i, stop - F - 1] += max(1.0 - S - pu, 0.0)
        return out, pas

    def _rows(self, sigmas, rho: float) -> list:
        key = (tuple(np.round(sigmas, 6)), round(float(rho), 12))
        cache = self.__dict__.setdefault("_row_cache", {})
        if key not in cache:
            rows = []
            for h in range(self.T):
                F = int(self.floor_u(h))
                es = np.arange(F + 1, h + 1)
                ks = np.arange(F + 1, self.T)
                tr = [self.transition(int(e), h, sigmas, rho) for e in es]
                M = np.stack([t[0] for t in tr]) if tr else np.zeros((0, len(sigmas), ks.size))
                P = np.stack([t[1] for t in tr]) if tr else np.zeros((0, len(sigmas)))
                rows.append((es, (np.maximum(ks, h), ks - self.emin), M, P))
            cache.clear()                               # keep one entry: the tensors are large
            cache[key] = rows
        return cache[key]

    def policy_sigma_fn(self, sol: "Solution"):
        """sigma_fn for mc_continuous that follows a solved policy, snapping the continuous state to its cell."""
        def fn(t, eq, peak):
            h = np.clip(np.floor(peak / self.dx + 1e-9).astype(np.int64), 0, self.T - 1)
            F = self.floor_u(h)
            e = np.clip(np.floor(eq / self.dx + 0.5).astype(np.int64), F + 1, h)
            return sol.sigmas[sol.policy[t, h, e - self.emin]]
        return fn

    def policy_grid(self, sigmas, rule) -> np.ndarray:
        """A stationary policy from rule(equity_$, floor_$, peak_$) -> sd_$, snapped to the nearest action (log
        distance; 0 maps to the 0 action if there is one). Returns [peak_u, equity_u - emin] action indices."""
        sigmas = np.asarray(sigmas, dtype=float)
        pos = np.flatnonzero(sigmas > 0)
        out = np.zeros((self.T, self.T - self.emin), dtype=np.int16)
        for h in range(self.T):
            F = int(self.floor_u(h))
            for e in range(F + 1, h + 1):
                want = float(rule(e * self.dx, F * self.dx, h * self.dx))
                if want <= 0 and (sigmas == 0).any():
                    out[h, e - self.emin] = int(np.flatnonzero(sigmas == 0)[0])
                else:
                    want = max(want, sigmas[pos].min())
                    out[h, e - self.emin] = int(pos[np.argmin(np.abs(np.log(sigmas[pos] / want)))])
        return out

    def solve(self, sigmas, drift_per_sd: float, fixed_policy: np.ndarray | None = None) -> Solution:
        """Exact optimum over `sigmas` each day, or the exact value of a given policy: fixed_policy is
        [peak_u, equity_u - emin] (the same every day) or [day, peak_u, equity_u - emin] (e.g. another solve's)."""
        sigmas = np.asarray(sigmas, dtype=float)
        T, N, emin, H = self.T, self.N, self.emin, self.rules.horizon
        ncol = T - emin
        V = np.zeros((T, ncol))
        policy = np.zeros((H, T, ncol), dtype=np.int16)
        hs = np.arange(T)
        floors = self.floor_u(hs)
        if self.rules.take_profit or self.rules.intraday:
            Kf = None
            state_dependent = True
            rows = self._rows(sigmas, drift_per_sd)
        else:
            Kf = np.stack([self.kernel(sigmas, drift_per_sd, int(a)) for a in self.barriers])
            tails = np.cumsum(Kf[:, :, ::-1], axis=2)[:, :, ::-1]      # P(jump index >= m)
            state_dependent = self.rules.intraday
            rows = []
        for h in (hs if not (self.rules.take_profit or self.rules.intraday) else []):
            F = int(floors[h])
            es = np.arange(F + 1, h + 1)
            ks = np.arange(F + 1, T)
            nxt = (np.maximum(ks, h), ks - emin)                       # a new high moves the peak to the close
            if state_dependent:
                ai = self.barrier_index(es, h)
                gather = ks[None, :] - es[:, None] + N
                M = Kf[ai[:, None, None], np.arange(len(sigmas))[None, :, None], gather[:, None, :]]
                P = tails[ai, :, T - es + N]                            # (ne, nS)
                rows.append((es, nxt, M, P))
            else:
                rows.append((es, nxt, None, tails[0][:, T - es + N]))
        for t in range(H - 1, -1, -1):
            Vc = np.zeros_like(V)
            for h in hs:
                es, nxt, M, P = rows[h]
                W = V[nxt]
                if state_dependent:
                    vals = (M @ W + P).T                                # (nS, ne)
                else:
                    y = fftconvolve(Kf[0], W[None, ::-1], axes=1)
                    vals = y[:, nxt[1][0] + emin - es + N + W.size - 1] + P
                if fixed_policy is None:
                    best = np.argmax(vals, axis=0)
                else:
                    best = (fixed_policy[t] if fixed_policy.ndim == 3 else fixed_policy)[h, es - emin]
                Vc[h, es - emin] = vals[best, np.arange(es.size)]
                policy[t, h, es - emin] = best
            V = np.clip(Vc, 0.0, 1.0)                                   # removes FFT round-off only
        return Solution(float(V[0, -emin]), sigmas, policy, Kf, drift_per_sd, self)

    def mc_policy(self, sol: Solution, n_paths: int, seed: int) -> float:
        """Monte Carlo on the same lattice, following the solved policy: an independent check of `solve`."""
        if self.rules.take_profit or self.rules.intraday:
            return self._mc_policy_rows(sol, n_paths, seed)
        rng = np.random.default_rng(seed)
        cdf = np.cumsum(sol.kernels, axis=2)
        last = cdf.shape[2] - 1
        e = np.zeros(n_paths, dtype=np.int64)
        h = np.zeros(n_paths, dtype=np.int64)
        alive = np.ones(n_paths, dtype=bool)
        passed = np.zeros(n_paths, dtype=bool)
        for t in range(self.rules.horizon):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            act = sol.policy[t, h[idx], e[idx] - self.emin].astype(np.int64)
            ai = self.barrier_index(e[idx], h[idx]) if self.rules.intraday else np.zeros(idx.size, dtype=np.int64)
            key = ai * len(sol.sigmas) + act
            u = rng.random(idx.size)
            j = np.empty(idx.size, dtype=np.int64)
            for kk in np.unique(key):
                sel = key == kk
                row = cdf[kk // len(sol.sigmas), kk % len(sol.sigmas)]
                j[sel] = np.minimum(np.searchsorted(row, u[sel], side="right"), last) - self.N
            e2 = e[idx] + j
            win = e2 >= self.T
            ruin = ~win & (e2 <= self.floor_u(h[idx]))
            e[idx] = e2
            h[idx] = np.maximum(h[idx], e2)
            passed[idx[win]] = True
            alive[idx[win | ruin]] = False
        return float(passed.mean())

    def _mc_policy_rows(self, sol: Solution, n_paths: int, seed: int) -> float:
        """Lattice Monte Carlo from the per-state rows (take-profit rules): outcome = a next cell, pass or fail."""
        rng = np.random.default_rng(seed)
        rows = self._rows(sol.sigmas, sol.drift_per_sd)
        e = np.zeros(n_paths, dtype=np.int64)
        h = np.zeros(n_paths, dtype=np.int64)
        alive = np.ones(n_paths, dtype=bool)
        passed = np.zeros(n_paths, dtype=bool)
        for t in range(self.rules.horizon):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            for hv in np.unique(h[idx]):
                g = idx[h[idx] == hv]
                es, _, M, P = rows[hv]
                ei = e[g] - es[0]
                act = sol.policy[t, hv, e[g] - self.emin].astype(np.int64)
                probs = np.concatenate([M[ei, act, :], P[ei, act][:, None]], axis=1)      # cells..., pass
                cdf = np.cumsum(probs, axis=1)
                pick = (cdf < rng.random(g.size)[:, None]).sum(axis=1)                    # == width -> fail
                ks0 = int(self.floor_u(hv)) + 1
                win = pick == M.shape[2]
                fail = pick > M.shape[2]
                stay = ~(win | fail)
                newe = ks0 + pick[stay]
                e[g[stay]] = newe
                h[g[stay]] = np.maximum(hv, newe)
                passed[g[win]] = True
                alive[g[win | fail]] = False
        return float(passed.mean())
