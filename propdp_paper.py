"""Experiments for the paper "Exact optimal sizing under trailing-drawdown evaluations" (propdp).

python propdp_paper.py                  # full run (about 50 minutes), writes results/
python propdp_paper.py --quick          # coarse grid, for a smoke test
python propdp_paper.py --tables-only    # tables from results/RESULTS.json

Every number in the paper comes from RESULTS.json written here. No market data is read: the experiments are exact
solutions and simulations of a contract model. Seeds are fixed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import propdp as pd

OUT = Path(__file__).resolve().parent / "results"
HALL_TABLE3 = {"5,100,10": (0.871, 0.731), "10,150,5": (0.841, 0.691), "2,80,20": (0.746, 0.580)}
HALL_SG_GRID = (40, 60, 90, 130, 200, 300, 500, 800, 1200)       # Hall's verify.py zero-skill frontier grid
REPRO_SEEDS = tuple(range(1, 11))
MC_SEEDS = (101, 202, 303, 404, 505)
FIRM = dict(intraday=True, lock=True, dll=1000.0)
VARIANTS = {                                                     # the take-profit rules are the main case
    "A_close_tp": pd.Rules(take_profit=True),
    "C_close_lock_dll_tp": pd.Rules(lock=True, dll=1000.0, take_profit=True),
    "D_intraday_tp": pd.Rules(intraday=True, take_profit=True),
    "E_firm_tp": pd.Rules(take_profit=True, **FIRM),
    "E_firm_hold": pd.Rules(**FIRM),                             # ablation: no take-profit (hold to the close)
}
VARIANT_LABELS = {"A_close_tp": "close-only floor", "C_close_lock_dll_tp": "close-only + lock + DLL",
                  "D_intraday_tp": "intraday floor", "E_firm_tp": "intraday + lock + DLL",
                  "E_firm_hold": "same, no take-profit"}
RHOS = (0.0, 0.05, 0.10, 0.20)
TABLE_RHOS = (0.0, 0.10)
CAPS = (3000.0, 6000.0, 12000.0, 24000.0)


def actions(quick: bool, cap: float = 12000.0) -> np.ndarray:
    return np.concatenate([[0.0], np.geomspace(50, cap, 12 if quick else 24)])


def heuristics(target: float) -> dict:
    """Stationary rules sd = f(equity e, floor F, peak h), each tuned over its constant c (largest size: none)."""
    cs = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
    return {
        "largest_size": ((1.0,), lambda c: (lambda e, F, h: 1e12)),
        "floor_proportional": (cs, lambda c: (lambda e, F, h: c * (e - F))),
        "target_proportional": (cs, lambda c: (lambda e, F, h: c * (target - e))),
        "min_distance": (cs, lambda c: (lambda e, F, h: c * min(e - F, target - e))),
    }


def hall_algorithm_mc(mu: float, sg: float, f: float, d_max: int, n: int, seed: int) -> float:
    """A reimplementation of the published procedure in Hall's sim_phase.p_pass (MIT; github.com/nicholasbhall/
    gate-design-prop-evals, sim_phase.py lines 16-38), written here from the public source; the upstream program
    itself was not run. Gaussian days, close-only trailing floor that does not lock, $3,000 target, $2,000 trail."""
    r = np.random.default_rng(seed)
    passed = 0
    for start in range(0, n, 8000):            # chunks of 8,000 paths keep memory bounded; n=8000 is Hall's run
        m = min(8000, n - start)
        eq = np.cumsum(r.normal(f * mu, np.sqrt(f) * sg, size=(m, d_max)), axis=1)
        peak = np.maximum.accumulate(np.concatenate([np.zeros((m, 1)), eq], axis=1), axis=1)[:, :-1]
        peak = np.maximum(peak, 0.0)
        ruin, win = eq <= peak - 2000.0, eq >= 3000.0
        big = d_max + 1
        rd = np.where(ruin.any(1), ruin.argmax(1), big)
        wd = np.where(win.any(1), win.argmax(1), big)
        passed += int(((wd < rd) & (wd <= d_max - 1)).sum())
    return passed / n


def _ci(x) -> dict:
    x = np.asarray(x, dtype=float)
    se = x.std(ddof=1) / np.sqrt(x.size)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": [float(x.mean() - 1.96 * se),
                                                                         float(x.mean() + 1.96 * se)]}


def reproduction(quick: bool) -> dict:
    out = {}
    n = 8000 if quick else 40000
    seeds = REPRO_SEEDS[:3] if quick else REPRO_SEEDS
    dxs = (50.0,) if quick else (50.0, 25.0, 12.5)
    for key, (pub_an, pub_sim) in HALL_TABLE3.items():
        mu, sg, f = (float(x) for x in key.split(","))
        m, s = f * mu, np.sqrt(f) * sg
        rules = pd.Rules(horizon=2000)
        lat = {str(dx): pd.Lattice(rules, dx).solve(np.array([s]), m / s).value for dx in dxs}
        row = {"published_fixed_barrier": pub_an, "published_trailing_sim": pub_sim,
               "fixed_barrier": pd.fixed_barrier_pass(m, s, 2000.0, 3000.0),
               "hall_algorithm_published_seed_8000": hall_algorithm_mc(mu, sg, f, 2000, 8000, 1),
               "hall_algorithm": _ci([hall_algorithm_mc(mu, sg, f, 2000, n, 1000 + sd) for sd in seeds]),
               "ours": _ci([pd.mc_fixed(m, s, rules, n_paths=n, seed=2000 + sd)[0] for sd in seeds]),
               "paths_per_seed": n, "seeds": len(seeds), "lattice": lat}
        if len(dxs) == 3:     # Richardson, error linear in dx: v0 = 2 v(dx/2) - v(dx), from the two finest
            row["lattice_extrapolated"] = 2.0 * lat["12.5"] - lat["25.0"]
        out[key] = row
        print("repro", key, round(row["ours"]["mean"], 4), round(row["hall_algorithm"]["mean"], 4), lat, flush=True)
    front = {}
    lat = pd.Lattice(pd.Rules(), 50.0)
    for f in (1, 5, 20):                        # at zero skill only sqrt(f) * sigma matters
        vals = {sg: lat.solve(np.array([np.sqrt(f) * sg]), 0.0).value for sg in HALL_SG_GRID}
        best = max(vals, key=vals.get)
        front[str(f)] = {"best_sigma_per_trade": best, "p_pass": vals[best]}
    out["zero_skill_frontier_hall_grid"] = front
    return out


def _best_fixed(lat: pd.Lattice, acts: np.ndarray, rho: float) -> tuple[float, float]:
    vals = {float(s): lat.solve(np.array([s]), rho).value for s in acts[acts > 0]}
    s = max(vals, key=vals.get)
    return s, vals[s]


def _cont(rules, fn, rho, quick) -> dict:
    return _ci([pd.mc_continuous(rules, fn, rho, n_paths=3000 if quick else 10000, seed=sd, n_sub=32)
                for sd in (MC_SEEDS[:2] if quick else MC_SEEDS)])


def main_table(quick: bool) -> dict:
    acts = actions(quick)
    res = {}
    for vname, rules in VARIANTS.items():
        lat = pd.Lattice(rules, 50.0)
        for rho in RHOS:
            t0 = time.time()
            row = {}
            sbest, pbest = _best_fixed(lat, acts, rho)
            row["fixed_best"] = {"p": pbest, "param": sbest}
            for hname, (cs, make) in heuristics(rules.target).items():
                best = None
                for c in cs:
                    v = lat.solve(acts, rho, fixed_policy=lat.policy_grid(acts, make(c))).value
                    if best is None or v > best["p"]:
                        best = {"p": v, "param": c, "grid_edge": c in (cs[0], cs[-1]) and len(cs) > 1}
                row[hname] = best
            opt = lat.solve(acts, rho)
            row["exact_dp"] = {"p": opt.value,
                               "lattice_mc": _ci([lat.mc_policy(opt, n_paths=3000 if quick else 10000, seed=sd)
                                                  for sd in MC_SEEDS])}
            if rho in TABLE_RHOS:
                row["exact_dp"]["continuous_mc"] = _cont(rules, lat.policy_sigma_fn(opt), rho, quick)
                row["fixed_best"]["continuous_mc"] = _cont(rules, lambda t, e, h, s=sbest: s, rho, quick)
            row["misspecified"] = {str(r2): {"dp_policy": lat.solve(acts, r2, fixed_policy=opt.policy).value,
                                             "fixed_size_tuned_for_rho": lat.solve(np.array([sbest]), r2).value,
                                             "dp_at_true_rho": lat.solve(acts, r2).value}
                                   for r2 in RHOS if r2 < rho}
            row["seconds"] = round(time.time() - t0, 1)
            res[f"{vname}|{rho}"] = row
            print(vname, rho, {k: round(v["p"], 4) for k, v in row.items() if isinstance(v, dict) and "p" in v},
                  row["seconds"], "s", flush=True)
    return res


def cap_sensitivity(quick: bool) -> dict:
    out = {}
    rules = VARIANTS["E_firm_tp"]
    lat = pd.Lattice(rules, 50.0)
    for cap in (CAPS[1:3] if quick else CAPS):
        acts = actions(True, cap)
        for rho in TABLE_RHOS:
            s, p = _best_fixed(lat, acts, rho)
            out[f"{cap:g}|{rho}"] = {"fixed_best": p, "fixed_best_sigma": s, "exact_dp": lat.solve(acts, rho).value}
        print("cap", cap, flush=True)
    return out


def convergence(quick: bool) -> dict:
    out = {}
    acts = actions(True)
    for vname in ("D_intraday_tp", "E_firm_tp", "C_close_lock_dll_tp"):
        for rho in TABLE_RHOS:
            out[f"{vname}|{rho}"] = {str(dx): pd.Lattice(VARIANTS[vname], dx).solve(acts, rho).value
                                     for dx in ((100.0, 50.0) if quick else (100.0, 50.0, 25.0))}
        print("convergence", vname, out[f"{vname}|0.1"], flush=True)
    return out


def hero_figure(path: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat = pd.Lattice(VARIANTS["E_firm_tp"], 50.0)
    acts = actions(False)
    sol = lat.solve(acts, 0.10)
    grid = np.full((lat.T, lat.T - lat.emin), np.nan)
    for h in range(lat.T):
        F = int(lat.floor_u(h))
        for e in range(F + 1, h + 1):
            grid[h, e - lat.emin] = sol.sigmas[sol.policy[0, h, e - lat.emin]]
    rhos = np.linspace(0, 0.2, 9)
    curve = {"rho": rhos.tolist(), "exact_dp": [lat.solve(acts, r).value for r in rhos],
             "best_fixed": [_best_fixed(lat, acts, r)[1] for r in rhos]}
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    eq = np.arange(lat.emin, lat.T) * lat.dx
    im = ax[0].pcolormesh(eq, np.arange(lat.T) * lat.dx, np.log10(np.where(grid > 0, grid, np.nan)),
                          cmap="viridis", shading="auto")
    ax[0].set_xlabel("equity ($)")
    ax[0].set_ylabel("peak close ($)")
    ax[0].set_title("optimal daily sd on day 1, log10 $ (white: equity above peak, impossible)", fontsize=9)
    fig.colorbar(im, ax=ax[0])
    ax[1].plot(rhos, curve["exact_dp"], label="exact DP (state-dependent size)")
    ax[1].plot(rhos, curve["best_fixed"], label="best fixed size")
    ax[1].axhline(0.4, ls=":", c="gray")
    ax[1].set_xlabel("daily Sharpe ratio (skill)")
    ax[1].set_ylabel("P(pass)")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("pass probability vs skill (take-profit at target)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return curve


METHODS = (("fixed_best", "Best fixed size"), ("largest_size", "Largest size"),
           ("floor_proportional", "$\\sigma=c\\,(x-F)$"), ("target_proportional", "$\\sigma=c\\,(T-x)$"),
           ("min_distance", "$\\sigma=c\\min(x-F,T-x)$"), ("exact_dp", "\\textbf{Exact DP (ours)}"))


def write_tables(res: dict, out: Path) -> None:
    """LaTeX tables and number macros for paper.tex, all read from RESULTS.json."""
    rep = res["reproduction"]
    k0 = next(iter(HALL_TABLE3))
    lines = ["\\begin{table}[t]\\centering\\small",
             "\\caption{Reproduction of the three benchmark cells of \\citet{hall2026gate}, Table 5 (\\S4.3; the "
             "author's verification script calls them Table 3). Close-only trailing floor, 2{,}000-day horizon. "
             "``Reimpl.'' is our reimplementation of the published simulation procedure. "
             f"Monte Carlo: {rep[k0]['seeds']} seeds of " + f"{rep[k0]['paths_per_seed']:,}".replace(",", "{,}")
             + " paths, mean and 95\\% interval across seeds. Lattice: exact solution at step $\\Delta$, extrapolated "
             "linearly to $\\Delta\\to0$.}\\label{tab:repro}",
             "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccccc}\\toprule",
             "cell $(\\mu,\\sigma,f)$ & fixed barrier & published & reimpl., his seed & reimpl., 10 seeds & ours, MC "
             "& lattice $\\Delta{=}50/25/12.5$ & extrapolated\\\\\\midrule"]
    for key in HALL_TABLE3:
        r = rep[key]
        lat = " / ".join(f"{v:.3f}" for v in r["lattice"].values())
        h, o = r["hall_algorithm"], r["ours"]
        lines.append(f"({key}) & {r['fixed_barrier']:.3f} & {r['published_trailing_sim']:.3f} & "
                     f"{r['hall_algorithm_published_seed_8000']:.3f} & "
                     f"{h['mean']:.3f} [{h['ci95'][0]:.3f}, {h['ci95'][1]:.3f}] & "
                     f"{o['mean']:.3f} [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}] & {lat} & "
                     f"{r.get('lattice_extrapolated', float('nan')):.3f}\\\\")
    fr = rep["zero_skill_frontier_hall_grid"]
    lines += ["\\midrule\\multicolumn{8}{l}{Zero-skill pass probability, best fixed size on the coarse grid of the "
              "author's verification script (90 days, lattice): "
              + ", ".join(f"$f={f}$: {v['p_pass']:.3f}" for f, v in fr.items()) + "}\\\\",
              "\\multicolumn{8}{l}{(The script checks the range 0.33--0.49; the paper reports 0.36--0.47 on the finer "
              "grid of its Figure 2, \\S5.3, which we did not rerun.)}\\\\",
              "\\bottomrule\\end{tabular}}\\end{table}"]
    (out / "table_repro.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    main = res["main"]
    cols = [(v, r) for v in VARIANTS for r in TABLE_RHOS]
    lines = ["\\begin{table}[t]\\centering\\small",
             "\\caption{Pass probability by sizing method (90 days, target \\$3{,}000, trailing \\$2{,}000, daily loss "
             "limit (DLL) \\$1{,}000 where used, take-profit at the target except in the last column pair; lattice "
             "$\\Delta{=}50$, sizes up to \\$12{,}000 daily sd). Heuristics are tuned over $c$. $\\rho$ is the daily "
             "Sharpe ratio. The last two rows run the solved policy and the best fixed size in the continuous model "
             "(5 seeds). All values are computed from the model.}\\label{tab:main}",
             "\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule",
             "rules & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{VARIANT_LABELS[v]}}}" for v in VARIANTS) + "\\\\",
             "$\\rho$ & " + " & ".join(f"{r:g}" for _, r in cols) + "\\\\\\midrule"]
    for m, label in METHODS:
        cells = []
        for v, r in cols:
            p = main[f"{v}|{r}"][m]["p"]
            cells.append(f"\\textbf{{{p:.3f}}}" if m == "exact_dp" else f"{p:.3f}")
        lines.append(label + " & " + " & ".join(cells) + "\\\\")
    for m, label in (("exact_dp", "Exact DP policy, continuous model"), ("fixed_best", "Best fixed, continuous model")):
        cells = [f"{main[f'{v}|{r}'][m]['continuous_mc']['mean']:.3f}" for v, r in cols]
        lines.append(("\\midrule " if m == "exact_dp" else "") + label + " & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    (out / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def num(name: str, x: float) -> str:
        return f"\\newcommand{{\\{name}}}{{{x:.3f}}}"
    e0, e1 = main["E_firm_tp|0.0"], main["E_firm_tp|0.1"]
    d1 = main["D_intraday_tp|0.1"]
    macros = [num("EzeroFixed", e0["fixed_best"]["p"]), num("EzeroDP", e0["exact_dp"]["p"]),
              num("EtenFixed", e1["fixed_best"]["continuous_mc"]["mean"]),
              num("EtenDP", e1["exact_dp"]["continuous_mc"]["mean"]),
              num("EtenDPlattice", e1["exact_dp"]["p"]),
              num("DtenFixed", d1["fixed_best"]["continuous_mc"]["mean"]),
              num("DtenDP", d1["exact_dp"]["continuous_mc"]["mean"]),
              num("AzeroDP", main["A_close_tp|0.0"]["exact_dp"]["p"]),
              num("AtenDP", main["A_close_tp|0.1"]["exact_dp"]["p"]),
              num("CzeroDP", main["C_close_lock_dll_tp|0.0"]["exact_dp"]["p"]),
              num("HoldZeroDP", main["E_firm_hold|0.0"]["exact_dp"]["p"]),
              num("HoldZeroFixed", main["E_firm_hold|0.0"]["fixed_best"]["p"]),
              num("HoldTenDP", main["E_firm_hold|0.1"]["exact_dp"]["continuous_mc"]["mean"]),
              num("HoldTenFixed", main["E_firm_hold|0.1"]["fixed_best"]["continuous_mc"]["mean"]),
              num("EtwentyDP", main["E_firm_tp|0.2"]["exact_dp"]["p"]),
              num("EtwentyFixed", main["E_firm_tp|0.2"]["fixed_best"]["p"]),
              num("EfiveDP", main["E_firm_tp|0.05"]["exact_dp"]["p"]),
              num("EfiveFixed", main["E_firm_tp|0.05"]["fixed_best"]["p"]),
              num("EtenBestHeur", max(e1[h]["p"] for h in ("floor_proportional", "target_proportional",
                                                           "min_distance"))),
              num("MisZeroDP", e1["misspecified"]["0.0"]["dp_policy"]),
              num("MisZeroFixed", e1["misspecified"]["0.0"]["fixed_size_tuned_for_rho"]),
              num("MisHalfDP", e1["misspecified"]["0.05"]["dp_policy"]),
              num("MisHalfFixed", e1["misspecified"]["0.05"]["fixed_size_tuned_for_rho"]),
              num("MisHalfOpt", e1["misspecified"]["0.05"]["dp_at_true_rho"])]
    fixed_sig = e1["fixed_best"]["param"]
    macros.append(f"\\newcommand{{\\EtenFixedSigma}}{{{fixed_sig:,.0f}}}".replace(",", "{,}"))
    if "caps" in res:
        cp = res["caps"]
        lo_cap, hi_cap = min(cp, key=lambda k: float(k.split("|")[0])), max(cp, key=lambda k: float(k.split("|")[0]))
        lo_cap, hi_cap = lo_cap.split("|")[0], hi_cap.split("|")[0]
        macros += [num("CapLoDP", cp[f"{lo_cap}|0.1"]["exact_dp"]), num("CapLoFixed", cp[f"{lo_cap}|0.1"]["fixed_best"]),
                   num("CapHiDP", cp[f"{hi_cap}|0.1"]["exact_dp"]), num("CapHiFixed", cp[f"{hi_cap}|0.1"]["fixed_best"]),
                   num("CapLoZeroDP", cp[f"{lo_cap}|0.0"]["exact_dp"])]
    gaps = [rep[k]["published_trailing_sim"] - rep[k]["ours"]["mean"] for k in HALL_TABLE3]
    agree = [abs(rep[k]["ours"]["mean"] - rep[k]["hall_algorithm"]["mean"]) for k in HALL_TABLE3]
    macros += [num("ReproGapMin", min(gaps)), num("ReproGapMax", max(gaps)), num("ReproAgreeMax", max(agree))]
    if all("lattice_extrapolated" in rep[k] for k in HALL_TABLE3):
        macros.append(num("ReproLatticeMax", max(abs(rep[k]["lattice_extrapolated"] - rep[k]["ours"]["mean"])
                                                 for k in HALL_TABLE3)))
    fr = rep["zero_skill_frontier_hall_grid"]
    macros += [num("HallFrontierLo", min(v["p_pass"] for v in fr.values())),
               num("HallFrontierHi", max(v["p_pass"] for v in fr.values()))]
    (out / "numbers.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tables-only", action="store_true", help="rewrite the .tex tables from RESULTS.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = "RESULTS_quick.json" if args.quick else "RESULTS.json"
    if args.tables_only:
        write_tables(json.loads((OUT / name).read_text(encoding="utf-8")), OUT)
        return 0
    t0 = time.time()
    res = {"quick": args.quick}
    for part, fn in (("main", main_table), ("convergence", convergence), ("caps", cap_sensitivity),
                     ("reproduction", reproduction)):
        res[part] = fn(args.quick)
        (OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8")      # save after every part
        print(part, "done", round(time.time() - t0), "s", flush=True)
    if not args.quick:
        res["hero_curve"] = hero_figure(OUT / "fig_hero.png")
        (OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_tables(res, OUT)
    print("done", round(time.time() - t0), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
