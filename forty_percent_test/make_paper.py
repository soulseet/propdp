"""Number macros, tables and figure for paper.tex: closed forms plus the saved results."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom, norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from any_returns import ceil_any, lottery
R = Path(__file__).parent / "results"; E = json.loads((R/"EXACT2.json").read_text()); X = json.loads((R/"EXTRA.json").read_text()); old = json.loads((R/"EVAL_TEST.json").read_text()); E = {**E, **X}
L = json.loads((R/"LIVE_CHECK.json").read_text())
P, Q = norm.cdf, norm.ppf; ceil = lambda a, r, H=90: float(P(Q(a) + r*np.sqrt(H))); days = lambda p, a, r: ((Q(p) - Q(a))/r)**2
ext = lambda c, f: f + (f - c)/2.2                                   # error falls 3.2-fold per halving, calibrated on the fixed limit
def grid(rule, r, extra=""): return ext(E[f"{rule}|{r}|{extra}dx=100"], E[f"{rule}|{r}|{extra}dx=50"])
for r in (.05, .1, .2): print("fixed limit, extrapolated minus exact:", r, round(grid("fixed", r) - ceil(.4, r), 5), "| closing: extrapolated vs dx=25", round(grid("close", r), 4), round(E[f"close|{r}|dx=25"], 4))
S = (.05, .1, .2); live, lock = np.exp(-1.5), np.exp(-1)*2/3; f3 = lambda x: f"{x:.3f}"; m = {}
rows = [("Fixed limit", .4, [ceil(.4, r) for r in S], 1), ("Trails the live high", live, [ceil(live, r) for r in S], 1), ("Trails the live high, locks at the start", lock, [ceil(lock, r) for r in S], 1), None,
        ("Fixed limit, daily loss limit", .4, [grid("fixed_dll", r) for r in S], 0), ("Trails the closing high, locks at the start", .4, [grid("close", r) for r in S], 0), ("Same, with a daily loss limit", .4, [grid("close_dll", r) for r in S], 0)]
T = [r"\midrule" if x is None else f"{x[0]} & {f3(x[1])} & " + " & ".join(map(f3, x[2])) + " & " + " & ".join("90" if x[3] else f"{days(p, x[1], r):.0f}" for p, r in zip(x[2], S)) + r"\\" for x in rows]
(R/"table_rules.tex").write_text("\\begin{tabular}{lccccccc}\\toprule\n & & \\multicolumn{3}{c}{best pass probability} & \\multicolumn{3}{c}{effective days of 90}\\\\\ndaily Sharpe ratio & 0 (size) & 0.05 & 0.1 & 0.2 & 0.05 & 0.1 & 0.2\\\\\\midrule\n" + "\n".join(T) + "\n\\bottomrule\\end{tabular}\n", newline="\n")
G = []; loss = []; keep = []
for t in (2000, 3000, 4000, 6000):
    a, l = 2000/(2000+t), np.exp(-t/2000); c = {h: grid("close", .1, f"H={h},T={t},") for h in (30, 90, 180)}
    loss += [100*(ceil(a, .1, h) - c[h]) for h in c]; keep += [days(c[h], a, .1)/h for h in c]
    G.append(f"{t/2000:g} & {f3(a)} & {f3(l)} & {f3(ceil(a, .1))} & {f3(c[90])} & {f3(ceil(l, .1))} & " + " & ".join(f"{100*days(c[h], a, .1)/h:.0f}\\%" for h in c) + r"\\")
(R/"table_general.tex").write_text("\\begin{tabular}{ccccccccc}\\toprule\n & \\multicolumn{2}{c}{size} & \\multicolumn{3}{c}{best pass probability, 90 days} & \\multicolumn{3}{c}{evidence kept by a closing trail}\\\\\n$T/d$ & fixed, closing & live & fixed & closing & live & 30 days & 90 days & 180 days\\\\\\midrule\n" + "\n".join(G) + "\n\\bottomrule\\end{tabular}\n", newline="\n")
D = []
for a in (.4, .2, .1, .05):
    c = (.8-a)**2/.16; dd = [int(np.ceil(((Q(.8)-Q(a))/(s/252**.5))**2)) for s in (1, 2, 3)]; an = [int(np.ceil(np.log(1+c)*252/s**2)) for s in (1, 2, 3)]
    D.append(f"{a:g} & {1/a-1:.1f} & {np.log(1/a):.1f} & {1/a:.1f} & " + " & ".join(f"{x:,}".replace(",", "{,}") for x in dd + an) + r"\\"); print("days", a, dd, an)
(R/"table_days.tex").write_text("\\begin{tabular}{cccccccccc}\\toprule\n & \\multicolumn{2}{c}{target needed, $T/d$} & e-value & \\multicolumn{3}{c}{days, continuous prices} & \\multicolumn{3}{c}{days, any returns}\\\\\nsize & fixed, closing & live & of a pass & SR 1 & SR 2 & SR 3 & SR 1 & SR 2 & SR 3\\\\\\midrule\n" + "\n".join(D) + "\n\\bottomrule\\end{tabular}\n", newline="\n")
ns = (1, 2, 3, 4, 5, 6, 8, 10, 20); need = lambda n, a: next((k for k in range(n+1) if binom.sf(k-1, n, a) <= .05), None)
(R/"table_passes.tex").write_text("\\begin{tabular}{l" + "c"*len(ns) + "}\\toprule\nattempts & " + " & ".join(map(str, ns)) + "\\\\\\midrule\n" + "\n".join(f"passes needed, {n} & " + " & ".join("--" if need(k, a) is None else str(need(k, a)) for k in ns) + r"\\" for n, a in (("fixed limit or closing trail (0.400)", .4), ("live trail (0.223)", live))) + "\n" + "\n".join(f"at least one pass, {n} & " + " & ".join((lambda v: f"{100*v:.0f}\\%" if v < .985 else "$>$98\\%")(1-(1-a)**k) for k in ns) + r"\\" for n, a in (("size 0.400", .4), ("size 0.223", live))) + "\n\\bottomrule\\end{tabular}\n", newline="\n")
for r, n in zip(S, ("Low", "Mid", "High")):
    m["Env"+n], m["Live"+n], m["Close"+n], m["Any"+n] = f3(ceil(.4, r)), f3(ceil(live, r)), f3(grid("close", r)), f3(ceil_any(.4, r, 90)); m["Days"+n] = f"{days(grid('close', r), .4, r):.0f}"
N = json.loads((R/"ANY.json").read_text()); m["Lottery"] = f3(lottery(.4, .1, 90)); m["PlayClose"] = f3(N["played"]["closing|0.1"]); m["LPgap"] = f"{max(v['bound']-v['best'] for v in N['lp'].values())+.0005:.3f}"; m["LossMin"], m["LossMax"] = f"{min(loss):.0f}", f"{max(loss):.0f}"; m["KeepMin"], m["KeepMax"] = f"{100*min(keep):.0f}", f"{100*max(keep):.0f}"
m["OneFix"], m["OneClose"] = f3(old["rules"]["fixed"]["0.1"]["dp"]), f3(old["rules"]["trail_lock"]["0.1"]["dp"])
nv = old["naive"]["336"]; m["NvFixN"], m["NvFixS"], m["NvClN"], m["NvClS"] = [f3(x) for x in nv["fixed"] + nv["trail_lock"]]; m["LRfix"], m["LRcl"] = f"{nv['fixed'][1]/nv['fixed'][0]:.2f}", f"{nv['trail_lock'][1]/nv['trail_lock'][0]:.2f}"
m["Bayes"] = f"{ceil(.4, .1)/.4:.2f}"; m["PostA"] = f"{100*.05*ceil(.4,.1)/(.05*ceil(.4,.1)+.95*.4):.0f}"; m["PostB"] = f"{100*.05*ceil(.4,.1)/.168:.0f}"
m["LiveT"] = f"{2000*(np.exp(1.5)-1):,.0f}".replace(",", "{,}"); m["SameT"] = f"{10*round(200*np.log(2.5)):,.0f}".replace(",", "{,}")
m["SimLive"], m["SimZero"] = f3(L["False|0.1"]["sim"]), f3(L["False|0.0"]["sim"])
(R/"numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()), newline="\n"); print(m)
x = np.linspace(0, .25, 200); xs = (0, .025, .05, .075, .1, .125, .15, .175, .2, .225, .25); c = [.4 if r == 0 else grid("close", r) for r in xs]
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9)); B, O, K = "#1b6f8c", "#b24a34", "#18222e"
ax[0].plot(x, [ceil(.4, r) for r in x], color=B, lw=2, label="fixed limit"); ax[0].plot(xs, c, color=O, lw=2, label="trails the closing high"); ax[0].plot(x, [ceil(live, r) for r in x], color=K, lw=2, label="trails the live high")
ax[0].set(xlabel="daily Sharpe ratio (skill)", ylabel="best chance of passing", ylim=(.15, 1), xlim=(0, .25)); ax[0].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[0].set_title("a. The best any trader can do in 90 days", fontsize=10, loc="left")
A = np.linspace(1e-4, .6, 400); ax[1].plot(A, [ceil(a, .1, 619) for a in A], color="#8a9aa8", lw=1.6, label="most a 619-day test can do"); ax[1].plot(A, [ceil(a, .1) for a in A], color="#8a9aa8", lw=1.6, ls="--", label="most a 90-day test can do")
for a, p, col, t, dx, dy, ha in ((.4, ceil(.4, .1), B, "fixed limit", -.012, .035, "right"), (live, ceil(live, .1), K, "trails the live high", -.012, .035, "right"), (.4, grid("close", .1), O, "trails the closing high", .016, -.05, "left"), (.05, .8, "#8a9aa8", "conventional standard", .02, -.045, "left")):
    ax[1].plot([a], [p], "o", color=col, ms=7); ax[1].text(a+dx, p+dy, t, color=col if a != .05 else "#5b6b78", fontsize=8.5, ha=ha)
ax[1].set(xlabel="best chance of a trader with no edge", ylabel="best chance of a skilled trader", xlim=(0, .6), ylim=(0, 1)); ax[1].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[1].set_title("b. What each rule tells you (daily Sharpe ratio 0.1)", fontsize=10, loc="left")
for z in ax: z.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(R/"fig_test.pdf"); fig.savefig(R/"fig_test.png", dpi=120)
