"""Fast tests for the code behind "The 40% Test" (the full runs are listed in the README)."""
import json, math
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import norm
import any_returns, exact, extra_cases

R = Path(__file__).parent / "results"
load = lambda n: json.loads((R / f"{n}.json").read_text())
ceiling = lambda a, rho, H=90: norm.cdf(norm.ppf(a) + rho * math.sqrt(H))


@pytest.mark.parametrize("rule", ["fixed", "close", "fixed_dll", "close_dll"])
def test_no_edge_passes_forty_percent(rule):
    assert exact.solve(rule, 0.0, H=5, dx=500.0) == pytest.approx(0.4, abs=1e-9)


def test_fixed_limit_approaches_the_ceiling_from_below():
    coarse, fine = (exact.solve("fixed", .1, H=10, dx=dx) for dx in (250.0, 100.0))
    assert coarse < fine < ceiling(.4, .1, 10) and ceiling(.4, .1, 10) - fine < .01


def test_closing_trail_is_harder_than_a_fixed_limit():
    assert exact.solve("close", .1, H=10, dx=250.0) < exact.solve("fixed", .1, H=10, dx=250.0)


def test_any_returns_bound():
    for a in (.05, .4):
        assert any_returns.ceil_any(a, 0.0, 90) == pytest.approx(a)
        for rho in (.05, .1, .2):
            b, c = any_returns.ceil_any(a, rho, 90), math.exp(rho * rho * 90) - 1
            assert (b - a) ** 2 == pytest.approx(c * b * (1 - b)) and any_returns.lottery(a, rho, 90) < b < 1 and ceiling(a, rho) < b


def test_saved_results_respect_the_ceilings():
    for key, v in load("EXACT2").items():
        rule, rho, _ = key.split("|")
        if rule in ("fixed", "close", "fixed_dll", "close_dll") and "T=" not in key: assert v <= ceiling(.4, float(rho)) + 1e-9
    for v in load("LIVE_CHECK").values(): assert v["sim"] <= v["theory"] + .01
    assert all(v["best"] <= v["bound"] + 1e-9 and v["max_excess"] < 1e-9 for v in load("ANY")["lp"].values())


def test_live_trail_size():
    m = np.linspace(0, 3000, 300001); size = lambda gap: math.exp(-np.trapezoid(1 / gap, m))
    s = load("LIVE_CHECK"); assert size(np.full(m.size, 2000.)) == pytest.approx(s["False|0.0"]["size"], abs=1e-6)
    assert size(np.maximum(m, 2000.)) == pytest.approx(s["True|0.0"]["size"], abs=1e-6)


def test_supplemental_cases():
    saved = load("EXTRA"); extra_cases.check(saved, "EXTRA.json"); saved.popitem()
    with pytest.raises(SystemExit): extra_cases.check(saved, "EXTRA.json")
