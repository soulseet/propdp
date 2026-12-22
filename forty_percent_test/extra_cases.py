"""The 26 supplemental closing-trail cases that make_paper.py reads from results/EXTRA.json.

python extra_cases.py --check                       # keys only, never loads the solver
python extra_cases.py --check results/OTHER.json    # the same check on another file
python extra_cases.py --run results/EXTRA_NEW.json  # solves all 26 with exact.py; refuses an existing file
A missing, unexpected, duplicate or non-finite entry, or a key that is also in EXACT2.json, stops with an error.
"""
import json, math, sys
from pathlib import Path

HERE = Path(__file__).parent
CURVE = [("close", x, dict(dx=dx)) for x in (.025, .075, .125, .15, .175, .225, .25) for dx in (100.0, 50.0)]       # Figure 1a
CONTRACTS = [("close", .1, dict(dx=100.0, T=T, H=h)) for T in (2000.0, 3000.0, 4000.0, 6000.0) for h in (30, 90, 180)]  # Table 3
JOBS = CURVE + CONTRACTS


def key(rule, rho, kw):                                            # the format used by exact.py
    return f"{rule}|{rho}|" + ",".join(f"{a}={b:g}" for a, b in sorted(kw.items()))


def strict(path):
    def pairs(items):
        names = [k for k, _ in items]; twice = sorted({k for k in names if names.count(k) > 1})
        if twice: raise SystemExit(f"{path}: duplicate keys {twice}")
        return dict(items)
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs)


def wanted(jobs=None):
    names = [key(*j) for j in (JOBS if jobs is None else jobs)]
    if len(names) != 26 or len(set(names)) != 26: raise SystemExit(f"the job list must give 26 distinct keys, got {len(names)}/{len(set(names))}")
    both = sorted(set(names) & set(strict(HERE / "results/EXACT2.json")))
    if both: raise SystemExit(f"keys already in EXACT2.json: {both}")
    return set(names)


def check(values, where):
    need = wanted(); missing, extra = sorted(need - set(values)), sorted(set(values) - need)
    if missing or extra: raise SystemExit(f"{where}: missing {missing}, unexpected {extra}")
    bad = sorted(k for k, v in values.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1)
    if bad: raise SystemExit(f"{where}: not a probability {bad}")
    print(f"{where}: 26 of 26 keys, none missing, unexpected, duplicate or shared with EXACT2.json")


def run(target):
    target = Path(target)
    if target.exists(): raise SystemExit(f"{target} exists; choose a new file name")
    wanted()
    from multiprocessing import Pool
    from exact import job
    out = {}
    with Pool(6) as pool:
        for (rule, rho, kw), value, seconds in pool.imap_unordered(job, JOBS):
            name = key(rule, rho, kw)
            if name in out: raise SystemExit(f"solved twice: {name}")
            out[name] = float(value); print(name, round(value, 5), round(seconds), "s", flush=True)
    check(out, str(target))
    with open(target, "x", encoding="utf-8") as f: json.dump(dict(sorted(out.items())), f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) in (2, 3) and sys.argv[1] == "--check":
        path = sys.argv[2] if len(sys.argv) == 3 else HERE / "results/EXTRA.json"; check(strict(path), str(path))
        if "exact" in sys.modules: raise SystemExit("the solver was loaded during a check")
    elif len(sys.argv) == 3 and sys.argv[1] == "--run": run(sys.argv[2])
    else: raise SystemExit(__doc__)
