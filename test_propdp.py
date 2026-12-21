"""Tests for propdp.py (paper: exact sizing under trailing-drawdown evaluations).

The reproduction targets are Hall (2026), arXiv 2609.14859, Table 5 in section 4.3 (his verify.py calls it Table 3):
analytic fixed-barrier P and simulated trailing P (EOD checks, 2000-day horizon) for three (mu, sigma, f) cells.
"""
import numpy as np
import pytest

import propdp as pd

HALL_TABLE3 = {(5, 100, 10): (0.871, 0.731), (10, 150, 5): (0.841, 0.691), (2, 80, 20): (0.746, 0.580)}


def hall_daily(mu, sg, f):
    """Hall's per-trade (mu, sigma, f trades/day) -> daily mean and sd."""
    return f * mu, np.sqrt(f) * sg


@pytest.mark.parametrize("cell", list(HALL_TABLE3))
def test_fixed_barrier_matches_hall_table3(cell):
    m, s = hall_daily(*cell)
    assert pd.fixed_barrier_pass(m, s, 2000.0, 3000.0) == pytest.approx(HALL_TABLE3[cell][0], abs=0.0015)


def test_fixed_barrier_driftless_is_d_over_d_plus_t():
    assert pd.fixed_barrier_pass(0.0, 500.0, 2000.0, 3000.0) == pytest.approx(0.4)


# Hall's simulated column is one run of 8,000 paths with a shared seed. A reimplementation of his procedure gives his
# numbers to the 3 decimals shown with that seed. With 10 seeds of 40,000 paths, the reimplementation, our simulation
# and the extrapolated lattice agree to within 0.001, and the published values sit 0.012-0.014 above them, about
# 2.3-2.6 standard errors of one 8,000-path run (results/table_repro.tex). The references below are approximate.
TRUE_TRAILING = {(5, 100, 10): 0.719, (10, 150, 5): 0.680, (2, 80, 20): 0.565}


@pytest.mark.parametrize("cell", list(HALL_TABLE3))
def test_continuous_mc_reproduces_table3_cells(cell):
    m, s = hall_daily(*cell)
    p, _ = pd.mc_fixed(m, s, pd.Rules(horizon=2000), n_paths=8000, seed=1)
    assert p == pytest.approx(TRUE_TRAILING[cell], abs=0.015)          # 8,000 paths: MC sd about 0.005
    assert p < HALL_TABLE3[cell][0]                                     # trailing is below the fixed barrier


def test_kernel_is_a_distribution_and_dll_truncates():
    lat = pd.Lattice(pd.Rules(dll=1000.0), dx=100.0)
    k = lat.kernel(np.array([0.0, 300.0, 4000.0]), drift_per_sd=0.0)
    assert np.allclose(k.sum(axis=1), 1.0)
    assert k[0, lat.N] == 1.0                      # sigma 0 = no trade
    j = np.arange(-lat.N, lat.N + 1)
    assert k[2, j < -10].sum() == 0.0              # nothing below -dll
    assert k[2, j == -10].sum() > 0.2              # the stopped-out mass sits at -dll


def test_dp_fixed_policy_matches_lattice_mc():
    lat = pd.Lattice(pd.Rules(horizon=60), dx=100.0)
    sol = lat.solve(np.array([600.0]), drift_per_sd=0.05)
    assert sol.value == pytest.approx(lat.mc_policy(sol, n_paths=40000, seed=3), abs=0.01)


def test_dp_fixed_policy_converges_to_continuous_mc():
    rules = pd.Rules(horizon=90)
    sol = pd.Lattice(rules, dx=25.0).solve(np.array([900.0]), drift_per_sd=0.0)
    p_mc, _ = pd.mc_fixed(0.0, 900.0, rules, n_paths=40000, seed=5)
    assert sol.value == pytest.approx(p_mc, abs=0.015)


def test_lock_and_dll_match_continuous_mc():
    rules = pd.Rules(horizon=60, lock=True, dll=1000.0)
    sol = pd.Lattice(rules, dx=25.0).solve(np.array([700.0]), drift_per_sd=0.02)
    p_mc, _ = pd.mc_fixed(0.02 * 700.0, 700.0, rules, n_paths=40000, seed=6)
    assert sol.value == pytest.approx(p_mc, abs=0.015)


def test_optimal_beats_every_fixed_size_and_mc_confirms_it():
    lat = pd.Lattice(pd.Rules(horizon=60, dll=1000.0, lock=True), dx=100.0)
    sigmas = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])
    opt = lat.solve(sigmas, drift_per_sd=0.0)
    fixed = [lat.solve(sigmas[i:i + 1], drift_per_sd=0.0).value for i in range(len(sigmas))]
    assert opt.value >= max(fixed) - 1e-12
    assert 0.0 < opt.value < 1.0
    assert opt.value == pytest.approx(lat.mc_policy(opt, n_paths=40000, seed=9), abs=0.01)


def test_survivor_cdf_matches_brute_force_paths():
    rng = np.random.default_rng(0)
    n, steps, mu, s, a = 20000, 400, 30.0, 500.0, 600.0
    paths = np.cumsum(rng.normal(mu / steps, s / np.sqrt(steps), (n, steps)), axis=1)
    alive = paths.min(axis=1) > -a
    for x in (-300.0, 0.0, 400.0):
        brute = np.mean(alive & (paths[:, -1] <= x))
        # discrete paths miss some touches, so brute force sits slightly above the exact value
        assert pd.survivor_cdf(x, mu, s, a) == pytest.approx(brute, abs=0.02)


@pytest.mark.parametrize("rules", [pd.Rules(horizon=60, intraday=True),
                                   pd.Rules(horizon=60, intraday=True, lock=True, dll=1000.0)])
def test_intraday_lattice_matches_continuous_mc(rules):
    sol = pd.Lattice(rules, dx=25.0).solve(np.array([700.0]), drift_per_sd=0.05)
    p_mc, _ = pd.mc_fixed(0.05 * 700.0, 700.0, rules, n_paths=40000, seed=12)
    assert sol.value == pytest.approx(p_mc, abs=0.015)


def test_intraday_zero_skill_optimum_respects_d_over_d_plus_t():
    # Optional stopping: with intraday breach a zero-drift account can only fail at the floor (>= -trail), so no
    # sizing policy passes with probability above trail / (trail + target) = 0.4.
    lat = pd.Lattice(pd.Rules(horizon=60, intraday=True, lock=True, dll=1000.0), dx=100.0)
    opt = lat.solve(np.concatenate([[0.0], np.geomspace(100, 8000, 10)]), drift_per_sd=0.0)
    assert opt.value <= 0.4 + 0.01
    assert opt.value == pytest.approx(lat.mc_policy(opt, n_paths=40000, seed=13), abs=0.01)


def test_policy_evaluation_matches_single_action_and_is_below_optimum():
    lat = pd.Lattice(pd.Rules(horizon=40, intraday=True, lock=True, dll=1000.0), dx=100.0)
    acts = np.array([0.0, 200.0, 400.0, 800.0])
    const = lat.policy_grid(acts, lambda e, f, h: 400.0)
    assert lat.solve(acts, 0.05, fixed_policy=const).value == pytest.approx(lat.solve(acts[2:3], 0.05).value)
    prop = lat.policy_grid(acts, lambda e, f, h: 0.5 * (e - f))
    v_prop = lat.solve(acts, 0.05, fixed_policy=prop)
    assert v_prop.value <= lat.solve(acts, 0.05).value + 1e-12
    assert v_prop.value == pytest.approx(lat.mc_policy(v_prop, n_paths=40000, seed=14), abs=0.01)
    opt = lat.solve(acts, 0.05)
    assert lat.solve(acts, 0.05, fixed_policy=opt.policy).value == pytest.approx(opt.value)   # own policy, own rho
    assert lat.solve(acts, 0.0, fixed_policy=opt.policy).value <= lat.solve(acts, 0.0).value + 1e-12


def test_two_barrier_survivor_matches_bridge_corrected_paths():
    rng = np.random.default_rng(1)
    n, steps, mu, s, a, u = 40000, 100, 40.0, 600.0, 500.0, 700.0
    v = s * s / steps
    x = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    for _ in range(steps):
        x1 = x + rng.normal(mu / steps, np.sqrt(v), n)
        p_hit = 1.0 - (1.0 - np.exp(-2.0 * np.maximum(u - x, 0) * np.maximum(u - x1, 0) / v)) * \
            (1.0 - np.exp(-2.0 * np.maximum(x + a, 0) * np.maximum(x1 + a, 0) / v))
        alive &= (x1 < u) & (x1 > -a) & (rng.random(n) >= p_hit)
        x = x1
    for y in (-200.0, 100.0, 500.0):
        assert pd.survivor_mass([-a], [y], mu, s, a, u)[0] == pytest.approx(np.mean(alive & (x <= y)), abs=0.008)


def test_take_profit_zero_skill_bracket_reaches_ceiling_and_dp_cannot_beat_it():
    rules = pd.Rules(horizon=30, intraday=True, take_profit=True)
    lat = pd.Lattice(rules, dx=100.0)
    acts = np.array([0.0, 500.0, 2000.0, 12000.0])
    big = lat.solve(acts[3:4], 0.0).value
    assert big == pytest.approx(0.4, abs=0.005)        # one bracket: +3000 before -2000
    assert lat.solve(acts, 0.0).value <= 0.4 + 0.008    # lattice rounding only


@pytest.mark.parametrize("rules", [pd.Rules(horizon=40, intraday=True, take_profit=True),
                                   pd.Rules(horizon=40, intraday=True, lock=True, dll=1000.0, take_profit=True),
                                   pd.Rules(horizon=40, take_profit=True, dll=1000.0)])
def test_take_profit_lattice_matches_continuous_mc(rules):
    lat = pd.Lattice(rules, dx=50.0)
    sol = lat.solve(np.array([700.0]), 0.05)
    p_mc = pd.mc_continuous(rules, lambda t, e, h: 700.0, 0.05, n_paths=20000, seed=21)
    assert sol.value == pytest.approx(p_mc, abs=0.02)
    assert sol.value == pytest.approx(lat.mc_policy(sol, n_paths=20000, seed=22), abs=0.015)


def test_dp_policy_holds_up_in_the_continuous_model():
    rules = pd.Rules(horizon=40, intraday=True, lock=True, dll=1000.0, take_profit=True)
    lat = pd.Lattice(rules, dx=50.0)
    acts = np.concatenate([[0.0], np.geomspace(100, 8000, 8)])
    opt = lat.solve(acts, 0.1)
    best_fixed = max(lat.solve(acts[i:i + 1], 0.1).value for i in range(1, len(acts)))
    cont = pd.mc_continuous(rules, lat.policy_sigma_fn(opt), 0.1, n_paths=20000, seed=23)
    assert cont == pytest.approx(opt.value, abs=0.015)   # mean-preserving lattice: no systematic optimism
    assert cont > best_fixed + 0.03                       # the state-dependent gain survives off the lattice


def test_zero_skill_dp_policy_respects_ceiling_in_continuous_model():
    # Large sizes against a $1,000 daily-loss gap: one coarse sub-step could cross both barriers. The simulator
    # must not credit the target first (it once gave 0.43 here, above the proven ceiling).
    rules = pd.Rules(horizon=40, intraday=True, lock=True, dll=1000.0, take_profit=True)
    lat = pd.Lattice(rules, dx=100.0)
    opt = lat.solve(np.concatenate([[0.0], np.geomspace(100, 12000, 8)]), 0.0)
    assert opt.value <= 0.4 + 1e-9                        # exact martingale on the lattice
    cont = pd.mc_continuous(rules, lat.policy_sigma_fn(opt), 0.0, n_paths=20000, seed=31, n_sub=32)
    assert cont <= 0.4 + 0.012                            # 20,000 paths: sd 0.0035


def test_fixed_floor_small_steps_respect_martingale_bound():
    # A floor that never trails, small daily steps, zero drift: P(pass) -> d/(d+T) = 0.4 (optional stopping).
    # Lattice overshoot (about 0.58 sd on each side) moves it up by under 0.01 at sd 300.
    sol = pd.Lattice(pd.Rules(horizon=800, trailing=False), dx=100.0).solve(np.array([300.0]), drift_per_sd=0.0)
    assert sol.value == pytest.approx(0.4, abs=0.02)
