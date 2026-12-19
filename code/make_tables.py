"""Builds the LaTeX tables and the numbers quoted in the text of the paper from the result files.

Run after notebooks 01-07:   python code/make_tables.py
Output: paper/tables/*.tex and paper/numbers.tex (one \\newcommand per number used in the text).
Nothing is typed by hand: every number in the paper comes from data/processed/.
"""

import numpy as np
import pandas as pd

from helpers import DATA_PROC, ROOT, TICKERS, ROLL_WINDOW, HORIZON

OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

NAME = {t: v[1] for t, v in TICKERS.items()}
DEFENCE = [NAME[t] for t, v in TICKERS.items() if v[2] == "defence"]
MARKET = NAME["^STOXX50E"]
ORDER = DEFENCE + [MARKET]
SHORT = {"Rheinmetall": "Rhein.", "Leonardo": "Leon.", "BAE Systems": "BAE", "Thales": "Thales", "Saab": "Saab",
         "Dassault Aviation": "Dassault", "EURO STOXX 50": "STOXX 50"}

ev = pd.read_csv(DATA_PROC / "evaluation_tables.csv").rename(columns={"Unnamed: 0": "block", "Unnamed: 1": "series"})
hr = pd.read_csv(DATA_PROC / "high_risk_tables.csv").rename(columns={"Unnamed: 0": "block", "Unnamed: 1": "series"})
nn = pd.read_csv(DATA_PROC / "nn_tables.csv").rename(columns={"Unnamed: 0": "block", "Unnamed: 1": "series"})
ip = pd.read_csv(DATA_PROC / "diag_insample_periods.csv").rename(columns={"Unnamed: 0": "series", "Unnamed: 1": "period"})
ins = pd.read_csv(DATA_PROC / "diag_insample.csv").rename(columns={"Unnamed: 0": "series"})
ext = pd.read_csv(DATA_PROC / "diag_extrapolation.csv")
conc = pd.read_csv(DATA_PROC / "diag_concentration.csv", index_col=0)
crange = pd.read_csv(DATA_PROC / "diag_coef_range.csv", index_col=0)["defence"]
byyear = pd.read_csv(DATA_PROC / "diag_bias_by_year.csv")
val = pd.read_csv(DATA_PROC / "nn_validation.csv")
panel = pd.read_csv(DATA_PROC / "panel.csv", index_col="date", parse_dates=True)


def f3(x):
    return f"{x:.3f}".replace("-", "$-$")


def f2(x):
    return f"{x:.2f}".replace("-", "$-$")


def write(name, body):
    (OUT / name).write_text(body)


def tabular(header, rows, spec):
    lines = [f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for r in rows:
        lines.append(r if r == "\\midrule" else r + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def get(df, block, col):
    d = df[df.block == block].set_index("series")[col]
    return d.reindex(ORDER)


# ---------------------------------------------------------------- data table
test = panel[panel.index >= "2020-01-01"]
rows = []
for t, (_, label, grp) in TICKERS.items():
    p = panel[panel.ticker == t]
    rows.append(f"{label} & {grp} & {p.index.min():%Y-%m-%d} & {p.index.max():%Y-%m-%d} & {len(p):,} & {(p.index >= '2020-01-01').sum():,}".replace(",", "\\,"))
write("data.tex", tabular("Series & Group & First day & Last day & Days & Test days", rows, "llcccc"))

# ---------------------------------------------------------------- main table
m = ev[ev.block == "main"].set_index("series").reindex(ORDER)
rows = []
for s, r in m.iterrows():
    rows.append(f"{s} & {int(r['n'])} & {f3(r['QLIKE HAR'])} & {f3(r['QLIKE GPR'])} & {f3(r['QLIKE ratio'])} & {f3(r['MSE ratio'])} & {f2(r['CW t'])} & {f3(r['CW p'])}")
    if s == DEFENCE[-1]:
        rows.append("\\midrule")
write("main.tex", tabular("Series & $n$ & QLIKE HAR & QLIKE GPR & QLIKE ratio & MSE ratio & CW $t$ & CW $p$", rows, "lrrrrrrr"))

# ---------------------------------------------------------------- robustness
blocks = [("main", "Main specification"), ("robust: GPR day t-1 only", "GPR of day $t-1$ only"),
          ("robust: total GPR instead of Threats + Acts", "Total GPR (not split)"),
          ("robust: r² target", "Target from $r_t^2$"), ("robust: window 2,000 days", "2,000-day window"),
          ("robust: expanding window", "Expanding window")]
hdr = "Specification & " + " & ".join(SHORT[s] for s in ORDER)
r1 = [f"{lab} & " + " & ".join(f3(v) for v in get(ev, b, "QLIKE ratio")) for b, lab in blocks]
r2 = [f"{lab} & " + " & ".join(f2(v) for v in get(ev, b, "CW t")) for b, lab in blocks]
write("robust_ratio.tex", tabular(hdr, r1, "l" + "r" * 7))
write("robust_cw.tex", tabular(hdr, r2, "l" + "r" * 7))

subs = [("main", "Full test period"), ("sub: 2020-2021", "2020--2021"), ("sub: 2022-2026", "2022--2026"),
        ("sub: excluding Feb-Mar 2022", "Excluding Feb--Mar 2022")]
write("sub_ratio.tex", tabular("Period & " + " & ".join(SHORT[s] for s in ORDER),
                               [f"{lab} & " + " & ".join(f3(v) for v in get(ev, b, "QLIKE ratio")) for b, lab in subs], "l" + "r" * 7))
write("sub_cw.tex", tabular("Period & " + " & ".join(SHORT[s] for s in ORDER),
                            [f"{lab} & " + " & ".join(f2(v) for v in get(ev, b, "CW t")) for b, lab in subs], "l" + "r" * 7))

# ---------------------------------------------------------------- high-risk days
rows = []
for s_ in ORDER:
    h90 = hr[(hr.block == "90% high-risk") & (hr.series == s_)].iloc[0]
    o90 = hr[(hr.block == "90% other") & (hr.series == s_)].iloc[0]
    h95 = hr[(hr.block == "95% high-risk") & (hr.series == s_)].iloc[0]
    rows.append(f"{s_} & " + " & ".join(f"{int(r['n'])} & {f3(r['QLIKE ratio'])} & {f2(r['CW t'])}" for r in (h90, o90, h95)))
    if s_ == DEFENCE[-1]:
        rows.append("\\midrule")
hdr = ("Series & \\multicolumn{3}{c}{High risk (90th pct.)} & \\multicolumn{3}{c}{Other days (90th pct.)} & \\multicolumn{3}{c}{High risk (95th pct.)} \\\\\n"
       "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
       " & $n$ & Ratio & CW $t$ & $n$ & Ratio & CW $t$ & $n$ & Ratio & CW $t$")
write("highrisk.tex", tabular(hdr, rows, "lrrrrrrrrr"))

# ---------------------------------------------------------------- neural network
rows = []
for s in ORDER:
    cells = []
    for b in ["A: nn_har vs HAR", "B: nn_gpr vs nn_har", "C: nn_gpr vs HAR"]:
        r = nn[(nn.block == b) & (nn.series == s)].iloc[0]
        cells += [f3(r["QLIKE ratio"]), f2(r["DM t"])]
    rows.append(f"{s} & " + " & ".join(cells))
    if s == DEFENCE[-1]:
        rows.append("\\midrule")
write("nn.tex", tabular("Series & \\multicolumn{2}{c}{A: NN vs.\\ HAR} & \\multicolumn{2}{c}{B: NN+GPR vs.\\ NN} & \\multicolumn{2}{c}{C: NN+GPR vs.\\ HAR} \\\\\n"
                        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
                        " & Ratio & DM $t$ & Ratio & DM $t$ & Ratio & DM $t$", rows, "lrrrrrr").replace(
    "\\midrule\nSeries", "\\midrule\nSeries", 1))

# ---------------------------------------------------------------- in-sample, two periods
rows = []
for s in ORDER:
    a = ip[(ip.series == s) & (ip.period == "2007-2019")].iloc[0]
    b = ip[(ip.series == s) & (ip.period == "2020-2026")].iloc[0]
    rows.append(f"{s} & {f3(a['Threats coef'])} & {f2(a['Threats t'])} & {f3(b['Threats coef'])} & {f2(b['Threats t'])}"
                f" & {f3(a['Acts coef'])} & {f2(a['Acts t'])} & {f3(b['Acts coef'])} & {f2(b['Acts t'])}")
    if s == DEFENCE[-1]:
        rows.append("\\midrule")
write("insample.tex", tabular("Series & \\multicolumn{2}{c}{Threats 2007--2019} & \\multicolumn{2}{c}{Threats 2020--2026}"
                              " & \\multicolumn{2}{c}{Acts 2007--2019} & \\multicolumn{2}{c}{Acts 2020--2026}", rows, "lrrrrrrrr"))

# ---------------------------------------------------------------- extrapolation by distance
rows = []
for grp, lab in [("defence", "Defence stocks"), ("market", "EURO STOXX 50")]:
    for b in ["z < 0", "0 to 1", "1 to 2", "z > 2"]:
        r = ext[(ext.group == grp) & (ext.bin == b)].iloc[0]
        rows.append(f"{lab} & {b.replace('z < 0', '$z<0$').replace('z > 2', '$z>2$')} & {int(r['days'])} & {f3(r['mean_gain'])} & {f3(r['bias_har'])} & {f3(r['bias_gpr'])}")
    if grp == "defence":
        rows.append("\\midrule")
write("extrapolation.tex", tabular("Group & Distance of GPR & Days & Mean QLIKE gain & Bias HAR & Bias HAR+GPR", rows, "llrrrr"))

# ---------------------------------------------------------------- extensions (exploratory)
x = pd.read_csv(DATA_PROC / "ext_e1_e2_tables.csv").rename(columns={"Unnamed: 0": "block", "Unnamed: 1": "series"})
xo = pd.read_csv(DATA_PROC / "ext_e1_e2_overview.csv", index_col=0)
nrm = pd.read_csv(DATA_PROC / "exploratory_normalised.csv").rename(columns={"Unnamed: 0": "block", "Unnamed: 1": "series"})
rows = []
for s_ in ORDER:
    cells = []
    for b in ["E1 panel h5", "E2 individual h22", "E2 panel h22"]:
        d = x[(x.block == b) & (x.series == s_)]
        cells += [f3(d["QLIKE ratio"].iloc[0]), f2(d["CW t"].iloc[0])] if len(d) else ["--", "--"]
    rows.append(f"{s_} & " + " & ".join(cells))
    if s_ == DEFENCE[-1]:
        rows.append("\\midrule")
ov = xo.loc[["E1 panel (h = 5)", "E2 individual models (h = 22)", "E2 panel (h = 22)"]]
rows.append("\\midrule")
rows.append("Defence avg.\\ / panel & " + " & ".join(f"{f3(ov['defence avg QLIKE ratio'].iloc[i])} & {f2(ov['panel CW t'].iloc[i])}" for i in range(3)))
write("extensions.tex", tabular("Series & \\multicolumn{2}{c}{E1: panel, $h=5$} & \\multicolumn{2}{c}{E2: individual, $h=22$} & \\multicolumn{2}{c}{E2: panel, $h=22$} \\\\\n"
                                "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
                                " & Ratio & CW $t$ & Ratio & CW $t$ & Ratio & CW $t$", rows, "lrrrrrr"))

# ---------------------------------------------------------------- multiple testing and the list of CW statistics above 1.645
from statsmodels.stats.multitest import multipletests

LABEL = {"main": "main specification", "robust: GPR day t-1 only": "GPR of day $t-1$", "robust: total GPR instead of Threats + Acts": "total GPR",
         "robust: r² target": "$r^2$ target", "robust: window 2,000 days": "2,000-day window", "robust: expanding window": "expanding window",
         "sub: 2020-2021": "2020--2021", "sub: 2022-2026": "2022--2026", "sub: excluding Feb-Mar 2022": "excluding Feb--Mar 2022",
         "90% high-risk": "high-risk days, 90th percentile", "90% other": "other days (90th percentile split)", "95% high-risk": "high-risk days, 95th percentile"}
famA = pd.concat([ev[["block", "series", "CW t", "CW p"]], hr[["block", "series", "CW t", "CW p"]]]).reset_index(drop=True)
parts = [x[x.block.isin(["E1 panel h5", "E2 individual h22", "E2 panel h22"])][["CW p"]]]
parts.append(pd.DataFrame({"CW p": xo["panel CW p"].dropna()}))       # the three panel tests
parts.append(nrm[["CW p"]])
famB = pd.concat(parts).reset_index(drop=True)


def adjust(p):
    p = np.asarray(p, dtype=float)
    return multipletests(p, method="holm")[1], multipletests(p, method="fdr_bh")[1]


mt_rows, MT = [], {}
for lab, p in [("Design, robustness checks, sub-periods, high-risk days", famA["CW p"]),
               ("Extensions and normalised GPR", famB["CW p"]),
               ("All tests together", pd.concat([famA["CW p"], famB["CW p"]]))]:
    h, bh = adjust(p)
    row = (len(p), int((p < 0.05).sum()), int((h < 0.05).sum()), int((bh < 0.05).sum()), p.min(), h.min(), bh.min())
    mt_rows.append(f"{lab} & {row[0]} & {row[1]} & {row[2]} & {row[3]} & {row[4]:.3f} & {row[5]:.2f} & {row[6]:.2f}")
    MT[lab] = row
write("multiple.tex", tabular("Family & Tests & Raw $p<0.05$ & Holm & BH & Smallest raw $p$ & Smallest Holm $p$ & Smallest BH $p$", mt_rows, "lrrrrrrr"))

above = famA[famA["CW t"] > 1.645].sort_values("CW t", ascending=False)
ABOVE_TXT = "; ".join(f"{r.series} ({LABEL[r.block]}, $t={r['CW t']:.2f}$)" for _, r in above.iterrows())
below_one = pd.concat([ev, hr])
BELOW_ONE = below_one[below_one["QLIKE ratio"] < 1]

# ---------------------------------------------------------------- numbers quoted in the text
N = {}


def avg(block, col, df=ev):
    d = df[df.block == block].set_index("series")[col]
    return d.reindex(DEFENCE).mean(), d.loc[MARKET]


N["mainDefQ"], N["mainMktQ"] = avg("main", "QLIKE ratio")
N["mainDefM"], N["mainMktM"] = avg("main", "MSE ratio")
N["mainMinP"] = ev[ev.block == "main"].set_index("series")["CW p"].reindex(DEFENCE).min()
N["mainMinPseries"] = ev[ev.block == "main"].set_index("series")["CW p"].reindex(DEFENCE).idxmin()
N["mainNsig"] = int((ev[ev.block == "main"].set_index("series")["CW p"].reindex(ORDER) < 0.05).sum())
N["hiDefQ90"], N["hiMktQ90"] = avg("90% high-risk", "QLIKE ratio", hr)
N["loDefQ90"], N["loMktQ90"] = avg("90% other", "QLIKE ratio", hr)
N["hiDefQ95"], N["hiMktQ95"] = avg("95% high-risk", "QLIKE ratio", hr)
mh = hr[hr.block == "90% high-risk"].set_index("series")["mean actual RV"]
mo = hr[hr.block == "90% other"].set_index("series")["mean actual RV"]
rr = (mh / mo).reindex(ORDER)
N["rvRatioMax"], N["rvRatioMaxSeries"] = rr.max(), rr.idxmax()
N["rvRatioMin"] = rr.min()
for k, b in [("A", "A: nn_har vs HAR"), ("B", "B: nn_gpr vs nn_har"), ("C", "C: nn_gpr vs HAR")]:
    N[f"nn{k}Def"], N[f"nn{k}Mkt"] = avg(b, "QLIKE ratio", nn)
    d = nn[nn.block == b].set_index("series")
    N[f"nn{k}Sig"] = int((d["DM p"].reindex(ORDER) < 0.05).sum())
    N[f"nn{k}Worse"] = int((d["DM t"].reindex(ORDER) < -1.645).sum())
for name in ["nn_har", "nn_gpr"]:
    b = val[val.model == name].sort_values("QLIKE 2017-2019").iloc[0]
    N["valBest" + name.split("_")[1].capitalize()] = b["QLIKE 2017-2019"]
N["valMin"], N["valMax"] = val["QLIKE 2017-2019"].min(), val["QLIKE 2017-2019"].max()
N["thrMin"], N["thrMax"] = crange["threats_min"], crange["threats_max"]
N["thrNegShare"] = crange["share_threats_negative"]
N["aboveMax"] = crange["share_above_max"]
N["concTotalD"], N["concWorstD"], N["concBestD"] = conc.loc["defence", "total_gain"], conc.loc["defence", "worst5"], conc.loc["defence", "best5"]
N["shareBetterD"], N["shareBetterM"] = conc.loc["defence", "share_better"], conc.loc["market", "share_better"]
N["r2HarRhein"] = ins.set_index("series").loc["Rheinmetall", "R2 HAR"]
N["r2GprRhein"] = ins.set_index("series").loc["Rheinmetall", "R2 HAR+GPR"]
N["r2GainMax"] = (ins.set_index("series")["R2 HAR+GPR"] - ins.set_index("series")["R2 HAR"]).max()
ipd = ip[ip.period == "2007-2019"].set_index("series")
ipt = ip[ip.period == "2020-2026"].set_index("series")
N["thrTpreMin"], N["thrTpreMax"] = ipd["Threats t"].min(), ipd["Threats t"].max()
N["thrTpostMin"], N["thrTpostMax"] = ipt["Threats t"].min(), ipt["Threats t"].max()
N["extDefHigh"] = ext[(ext.group == "defence") & (ext.bin == "z > 2")]["mean_gain"].iloc[0]
N["extDefLow"] = ext[(ext.group == "defence") & (ext.bin == "z < 0")]["mean_gain"].iloc[0]
N["extDefHighDays"] = int(ext[(ext.group == "defence") & (ext.bin == "z > 2")]["days"].iloc[0])

# share of days flagged high-risk (threshold known at the end of the estimation window, as in notebook 05)
for q in (0.90, 0.95):
    fl = []
    for t in TICKERS:
        g = panel.loc[panel.ticker == t, "gpr_w"]
        thr = g.rolling(ROLL_WINDOW).quantile(q).shift(HORIZON)
        fl.append((g > thr).where(thr.notna()).loc["2020-01-01":].mean())
    N[f"flag{int(q * 100)}"] = float(np.mean(fl))

# extensions (exploratory)
N["extEOneDef"] = xo.loc["E1 panel (h = 5)", "defence avg QLIKE ratio"]
N["extEOnePt"], N["extEOnePp"] = xo.loc["E1 panel (h = 5)", "panel CW t"], xo.loc["E1 panel (h = 5)", "panel CW p"]
N["extETwoIDef"] = xo.loc["E2 individual models (h = 22)", "defence avg QLIKE ratio"]
N["extETwoIPt"], N["extETwoIPp"] = xo.loc["E2 individual models (h = 22)", "panel CW t"], xo.loc["E2 individual models (h = 22)", "panel CW p"]
N["extETwoPDef"] = xo.loc["E2 panel (h = 22)", "defence avg QLIKE ratio"]
N["extETwoPt"], N["extETwoPp"] = xo.loc["E2 panel (h = 22)", "panel CW t"], xo.loc["E2 panel (h = 22)", "panel CW p"]
th = x[(x.block == "E1 panel h5") & (x.series == "Thales")].iloc[0]
N["extThalesP"], N["extThalesRatio"] = th["CW p"], th["QLIKE ratio"]
mk = x[(x.block == "E2 individual h22") & (x.series == MARKET)].iloc[0]
N["extMktRatio"], N["extMktT"], N["extMktP"] = mk["QLIKE ratio"], mk["CW t"], mk["CW p"]
def nr(block, series):
    return nrm[(nrm.block == block) & (nrm.series.isin(series))]["QLIKE ratio"].mean()
N["nrmDevDef"], N["nrmDevMkt"] = nr("gpr_dev", DEFENCE), nr("gpr_dev", [MARKET])
N["nrmZDef"], N["nrmZMkt"] = nr("gpr_z", DEFENCE), nr("gpr_z", [MARKET])
N["nrmMaxSig"] = int((nrm["CW p"] < 0.05).sum())

N["famAn"], N["famBn"] = len(famA), len(famB)
N["mtAll"], N["mtRaw"], N["mtHolm"], N["mtBH"], N["mtMinP"], N["mtMinHolm"], N["mtMinBH"] = MT["All tests together"]
N["aboveN"] = len(above)
N["aboveList"] = ABOVE_TXT
N["belowOneN"] = len(BELOW_ONE)
bo = BELOW_ONE.iloc[0]
N["belowOneText"] = f"{bo.series} in {LABEL[bo.block]} (ratio {bo['QLIKE ratio']:.3f})" if len(BELOW_ONE) else "none"
dmB = nn[nn.block == "B: nn_gpr vs nn_har"]["DM t"]
N["nnBOneSided"] = int((dmB < -1.645).sum())
N["nnBTwoSided"] = int((dmB < -1.96).sum())
N["nnBMaxT"] = dmB.max()
N["nnBRhein"] = nn[(nn.block == "B: nn_gpr vs nn_har") & (nn.series == "Rheinmetall")]["DM t"].iloc[0]
N["mtExp"] = f"{0.05 * N['mtAll']:.0f}"
N["nnBOneWord"] = "all seven" if N["nnBOneSided"] == 7 else f"{N['nnBOneSided']} of the seven"
N["mainNoneWord"] = "None of the seven" if N["mainNsig"] == 0 else f"{N['mainNsig']} of the seven"
N["testStart"] = "1 January 2020"
N["testEnd"] = f"{test.index.max():%-d %B %Y}"
N["nTest"] = int(test[test.ticker == "RHM.DE"].shape[0])
N["nStocksDef"] = len(DEFENCE)


def macro(k, v):
    if isinstance(v, str):
        s = v
    elif isinstance(v, (int, np.integer)):
        s = f"{v:,}".replace(",", "\\,")
    elif k.startswith(("share", "flag", "aboveMax", "thrNeg")):
        s = f"{100 * v:.1f}\\%"
    else:
        s = f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    s = s.replace("-", "\\ensuremath{-}") if not isinstance(v, str) else s
    k = k.replace("95", "NinetyFive").replace("90", "Ninety").replace("r2", "rTwo")
    return f"\\newcommand{{\\{k}}}{{{s}}}"


(ROOT / "paper" / "numbers.tex").write_text("% generated by code/make_tables.py, do not edit\n" + "\n".join(macro(k, v) for k, v in N.items()) + "\n")
print("tables:", sorted(p.name for p in OUT.glob("*.tex")))
print("numbers:", len(N))

# figures used by the paper are copied next to it, so that paper/ can be uploaded to Overleaf on its own
import shutil
(ROOT / "paper" / "figures").mkdir(exist_ok=True)
for fig in sorted((ROOT / "figures").glob("fig0*.pdf")):
    shutil.copy(fig, ROOT / "paper" / "figures" / fig.name)
print("figures copied:", sorted(p.name for p in (ROOT / "paper" / "figures").glob("*.pdf")))
