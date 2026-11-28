"""Genera le tabelle e le macro numeriche del paper dai risultati salvati.

    python paper/build.py --tag test_T1_p1_n30 [--base-tag test_T1_p1_n30_base]
    cd paper && tectonic paper.tex

Ogni numero citato nel testo è una macro definita in `generated.tex`, così
rieseguendo l'esperimento il paper si aggiorna senza copia-incolla.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent

LAB = {"kronos": "Kronos (raw)", "kronos_cal": "Kronos (recalibrated)", "rw": "Bootstrap random walk",
       "garch": "GARCH(1,1)-$t$", "ewma": "EWMA ($\\lambda=0.97$)", "hist24": "Realised, last 24h",
       "hist7d": "Realised, last 7d", "buy_hold": "Buy \\& hold", "momentum": "24h momentum",
       "kronos_dir": "Kronos directional", "voltarget_kronos": "Vol-target (Kronos)",
       "voltarget_garch": "Vol-target (GARCH)", "voltarget_hist7d": "Vol-target (realised 7d)"}


def f(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def pct(x, d=1):
    return "--" if x is None else f"{100 * x:.{d}f}\\%"


def pval(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def macro(name: str, val: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def build_size(tag: str, base_tag: str) -> list[str]:
    """Tabella small vs base (stesso protocollo, stesse origini) e relative macro."""
    import sys

    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from kronosdash.analysis import diebold_mariano

    A = json.loads((ROOT / "results/analysis" / tag / "summary.json").read_text())
    B = json.loads((ROOT / "results/analysis" / base_tag / "summary.json").read_text())
    XA = json.loads((ROOT / "results/analysis" / tag / "exploratory.json").read_text())
    XB = json.loads((ROOT / "results/analysis" / base_tag / "exploratory.json").read_text())
    ea = pd.read_csv(ROOT / "results/analysis" / tag / "forecast_eval.csv.gz")
    eb = pd.read_csv(ROOT / "results/analysis" / base_tag / "forecast_eval.csv.gz")
    assert (ea[["symbol", "origin", "h"]].to_numpy() == eb[["symbol", "origin", "h"]].to_numpy()).all()

    def dm(col, h):  # stat < 0 => base migliore di small
        m = ea["h"] == h
        return diebold_mariano(eb.loc[m, col].to_numpy(), ea.loc[m, col].to_numpy(), h)

    rows = []
    for h in ("6", "24"):
        for col, lab in (("crps_kronos", "raw"), ("crps_kronos_cal", "recalibrated")):
            st, p = dm(col, int(h))
            rows.append((f"CRPS $h={h}$, {lab} (bp)", f(A["forecast"]["by_h"][h][col], 1),
                         f(B["forecast"]["by_h"][h][col], 1), f"{f(st)} ({pval(p)})"))
    for h in ("12", "24"):
        rows.append((f"CRPS $h={h}$, centred (bp)", f(XA["by_h"][h]["crps_centered"], 1),
                     f(XB["by_h"][h]["crps_centered"], 1), "--"))
        rows.append((f"\\quad DM vs GARCH, $h={h}$", f"{f(XA['by_h'][h]['dm_vs_garch'][0])} ({pval(XA['by_h'][h]['dm_vs_garch'][1])})",
                     f"{f(XB['by_h'][h]['dm_vs_garch'][0])} ({pval(XB['by_h'][h]['dm_vs_garch'][1])})", "--"))
    a24, b24 = A["forecast"]["by_h"]["24"], B["forecast"]["by_h"]["24"]
    rows.append(("Cov$_{80}$ $h=24$, raw", pct(a24["cov80_kronos"], 0), pct(b24["cov80_kronos"], 0), "--"))
    rows.append(("Direction hit rate $h=24$", pct(a24["hit_kronos"]), pct(b24["hit_kronos"]), "--"))
    va, vb = A["volatility"]["ALL"], B["volatility"]["ALL"]
    rows.append(("Volatility QLIKE, recalibrated", f(va["kronos_cal"]["qlike"], 3), f(vb["kronos_cal"]["qlike"], 3), "--"))
    rows.append(("Volatility MZ $R^2$", f(va["kronos"]["mz_r2"], 3), f(vb["kronos"]["mz_r2"], 3), "--"))
    rows.append(("Volatility rank corr.", f(va["kronos"]["spearman"], 3), f(vb["kronos"]["spearman"], 3), "--"))
    rows.append(("Encompassing $t$ (Kronos coef.)", f(va["encompassing"]["t_kronos"], 1),
                 f(vb["encompassing"]["t_kronos"], 1), "--"))
    pa, pb = A["strategies"]["PORTF"]["voltarget_kronos"], B["strategies"]["PORTF"]["voltarget_kronos"]
    rows.append(("Vol-target (Kronos): net return", pct(pa["total_return_pct"] / 100), pct(pb["total_return_pct"] / 100), "--"))
    rows.append(("Vol-target (Kronos): Sharpe / DSR", f"{f(pa['sharpe'])} / {f(pa['dsr'])}",
                 f"{f(pb['sharpe'])} / {f(pb['dsr'])}", "--"))
    pg = B["strategies"]["PORTF"]["voltarget_garch"]
    t = ["\\begin{tabular}{lrrr}", "\\toprule", "Test period & Kronos-small & Kronos-base & DM base vs small (p) \\\\",
         "\\midrule"] + [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_size.tex").write_text("\n".join(t))
    st24, p24 = dm("crps_kronos", 24)
    return [macro("BaseCrpsTwentyFour", f(b24["crps_kronos"], 1)), macro("BaseDmP", pval(p24)),
            macro("BaseCovKronos", pct(b24["cov80_kronos"], 0)), macro("BaseHit", pct(b24["hit_kronos"])),
            macro("BaseMzRtwo", f(vb["kronos"]["mz_r2"], 2)), macro("SmallMzRtwo", f(va["kronos"]["mz_r2"], 2)),
            macro("BaseEncT", f(vb["encompassing"]["t_kronos"], 1)),
            macro("BaseCentredTwelveP", pval(XB["by_h"]["12"]["dm_vs_garch"][1])),
            macro("BaseCentredTwentyFourP", pval(XB["by_h"]["24"]["dm_vs_garch"][1])),
            macro("BaseVtReturn", pct(pb["total_return_pct"] / 100)), macro("BaseVtSharpe", f(pb["sharpe"])),
            macro("BaseVtDsr", f(pb["dsr"])), macro("BaseVtGarchReturn", pct(pg["total_return_pct"] / 100)),
            macro("BaseKTwentyFour", f(B["calibration_k"][-1]))]


def build(tag: str, base_tag: str | None = None) -> None:
    S = json.loads((ROOT / "results/analysis" / tag / "summary.json").read_text())
    sel = json.loads((ROOT / "results/analysis/selection.json").read_text())
    fc, vol, st = S["forecast"], S["volatility"], S["strategies"]
    out = []

    # ---------------------------------------------------------------- macro
    nori = S["n_origins"]
    out.append(macro("NOrigins", str(next(iter(nori.values())))))
    out.append(macro("NTotal", str(sum(nori.values()))))
    out.append(macro("TestStart", S["period"][0][:10]))
    out.append(macro("TestEnd", S["period"][1][:10]))
    out.append(macro("TargetVol", pct(S["target_daily_vol"], 2)))
    out.append(macro("KOne", f(S["calibration_k"][0])))
    out.append(macro("KTwentyFour", f(S["calibration_k"][-1])))
    out.append(macro("SelTag", sel["selected"].replace("_", "\\_")))
    t = ["\\begin{tabular}{lrrr}", "\\toprule", "Configuration & $T$ & top-$p$ & Mean CRPS (bp) \\\\", "\\midrule"]
    best = min(sel["scores_bp"].values())
    for tg, v in sorted(sel["scores_bp"].items()):
        _, T, p, _ = tg.split("_")
        cell = f(v, 2) if abs(v - best) > 1e-9 else "\\textbf{" + f(v, 2) + "}"
        t.append(f"{tg.replace('_', '\\_')} & {T[1:]} & {p[1:]} & {cell} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_val.tex").write_text("\n".join(t))
    b24, b1 = fc["by_h"]["24"], fc["by_h"]["1"]
    for m in ("kronos", "kronos_cal", "rw", "garch"):
        mm = m.replace("_", "").replace("kronoscal", "kronosCal").title().replace("Kronoscal", "KronosCal")
        out.append(macro(f"Crps{mm}", f(b24[f"crps_{m}"], 1)))
        out.append(macro(f"CrpsOne{mm}", f(b1[f"crps_{m}"], 1)))
        out.append(macro(f"Cov{mm}", pct(b24[f"cov80_{m}"], 1)))
    out.append(macro("HitKronos", pct(b24["hit_kronos"], 1)))
    out.append(macro("HitKronosLo", pct(b24["hit_kronos_ci"][0], 1)))
    out.append(macro("HitKronosHi", pct(b24["hit_kronos_ci"][1], 1)))
    out.append(macro("HitMomentum", pct(b24["hit_momentum"], 1)))
    out.append(macro("HitUp", pct(b24["hit_up"], 1)))
    out.append(macro("MaeKronos", f(b24["mae_kronos"], 1)))
    out.append(macro("MaeNaive", f(b24["mae_naive"], 1)))
    dm = fc["dm"]["24"]["ALL"]
    out.append(macro("DmCalGarch", f(dm["kronos_cal_vs_garch"][0])))
    out.append(macro("DmCalGarchP", pval(dm["kronos_cal_vs_garch"][1])))
    out.append(macro("DmMaeNaive", f(dm["kronos_mae_vs_naive"][0])))
    out.append(macro("DmMaeNaiveP", pval(dm["kronos_mae_vs_naive"][1])))
    va = vol["ALL"]
    for m in ("kronos", "kronos_cal", "garch", "ewma", "hist24", "hist7d"):
        mm = {"kronos": "Kronos", "kronos_cal": "KronosCal", "garch": "Garch", "ewma": "Ewma",
              "hist24": "HistDay", "hist7d": "HistWeek"}[m]
        out.append(macro(f"Ql{mm}", f(va[m]["qlike"], 3)))
        out.append(macro(f"Rsq{mm}", f(va[m]["mz_r2"], 2)))
    out.append(macro("VolDm", f(va["dm_kronos_vs_garch"][0])))
    out.append(macro("VolDmP", pval(va["dm_kronos_vs_garch"][1])))
    enc = va["encompassing"]
    out.append(macro("EncBetaKronos", f(enc["beta_kronos"])))
    out.append(macro("EncTKronos", f(enc["t_kronos"])))
    out.append(macro("EncBetaGarch", f(enc["beta_garch"])))
    P = st["PORTF"]
    for k in ("buy_hold", "momentum", "kronos_dir", "voltarget_kronos", "voltarget_garch", "voltarget_hist7d"):
        mm = "".join(w.title() for w in k.split("_")).replace("Hist7D", "HistWeek")
        out.append(macro(f"Sr{mm}", f(P[k]["sharpe"])))
        out.append(macro(f"Ret{mm}", f(P[k]["total_return_pct"], 1) + "\\%"))
        out.append(macro(f"Dsr{mm}", f(P[k]["dsr"])))
    out.append(macro("NTrials", str(st["n_trials"])))

    # -------------------------------------------------------------- tabelle
    hs = ["1", "6", "12", "24"]
    t = ["\\begin{tabular}{l" + "rr" * len(hs) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$h={h}$}}" for h in hs) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(hs))),
         "Method & " + " & ".join(["CRPS & Cov$_{80}$"] * len(hs)) + " \\\\", "\\midrule"]
    for m in ("kronos", "kronos_cal", "rw", "garch"):
        best = {h: min(fc["by_h"][h][f"crps_{x}"] for x in ("kronos", "kronos_cal", "rw", "garch")) for h in hs}
        cells = []
        for h in hs:
            v = fc["by_h"][h][f"crps_{m}"]
            cells.append(("\\textbf{" + f(v, 1) + "}") if abs(v - best[h]) < 1e-9 else f(v, 1))
            cells.append(pct(fc["by_h"][h][f"cov80_{m}"], 0))
        t.append(LAB[m] + " & " + " & ".join(cells) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_crps.tex").write_text("\n".join(t))

    syms = [s for s in fc["dm"]["24"] if s != "ALL"]
    t = ["\\begin{tabular}{l" + "r" * (len(syms) + 1) + "}", "\\toprule",
         "Comparison ($h=24$) & " + " & ".join(s.replace("USDT", "") for s in syms) + " & Pooled \\\\", "\\midrule"]
    names = {"kronos_cal_vs_garch": "CRPS: Kronos (recal.) vs GARCH", "kronos_cal_vs_rw": "CRPS: Kronos (recal.) vs RW",
             "kronos_vs_garch": "CRPS: Kronos (raw) vs GARCH", "kronos_mae_vs_naive": "AE: Kronos median vs no-change"}
    for k, lab in names.items():
        cells = [f"{f(fc['dm']['24'][s][k][0])} ({pval(fc['dm']['24'][s][k][1])})" for s in syms + ["ALL"]]
        t.append(lab + " & " + " & ".join(cells) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_dm.tex").write_text("\n".join(t))

    t = ["\\begin{tabular}{lrrrr}", "\\toprule", "Forecast & QLIKE & MZ $R^2$ & Spearman & Mean ratio \\\\", "\\midrule"]
    best = min(va[m]["qlike"] for m in ("kronos", "kronos_cal", "garch", "ewma", "hist24", "hist7d"))
    for m in ("kronos", "kronos_cal", "garch", "ewma", "hist24", "hist7d"):
        r = va[m]
        q = f(r["qlike"], 3)
        t.append(f"{LAB[m]} & {'\\textbf{' + q + '}' if abs(r['qlike'] - best) < 1e-12 else q} & "
                 f"{f(r['mz_r2'])} & {f(r['spearman'])} & {f(r['bias_ratio'])} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_vol.tex").write_text("\n".join(t))

    t = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Strategy & Return & Ann.\\ vol & Sharpe & Max DD & DSR \\\\", "\\midrule"]
    for k in ("buy_hold", "momentum", "kronos_dir", "voltarget_kronos", "voltarget_garch", "voltarget_hist7d"):
        r = P[k]
        t.append(f"{LAB[k]} & {f(r['total_return_pct'], 1)}\\% & {f(r['ann_vol_pct'], 1)}\\% & {f(r['sharpe'])} & "
                 f"{f(r['max_dd_pct'], 1)}\\% & {f(r['dsr'])} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_strat.tex").write_text("\n".join(t))

    t = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "Asset & B\\&H & Momentum & Kronos dir. & VT Kronos & VT GARCH & VT 7d \\\\", "\\midrule"]
    for s in sorted(k for k in st if k not in ("PORTF", "n_trials")):
        r = st[s]
        t.append(s.replace("USDT", "") + " & " + " & ".join(
            f(r[k]["sharpe"]) for k in ("buy_hold", "momentum", "kronos_dir", "voltarget_kronos",
                                        "voltarget_garch", "voltarget_hist7d")) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_strat_asset.tex").write_text("\n".join(t))

    ex_path = ROOT / "results/analysis" / tag / "exploratory.json"
    if ex_path.exists():
        ex = json.loads(ex_path.read_text())
        t = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "Horizon & Kronos centred & GARCH(1,1)-$t$ & DM stat (p) & Cov$_{80}$ centred \\\\", "\\midrule"]
        for h, r in ex["by_h"].items():
            t.append(f"$h={h}$ & {f(r['crps_centered'], 1)} & {f(r['crps_garch'], 1)} & "
                     f"{f(r['dm_vs_garch'][0])} ({pval(r['dm_vs_garch'][1])}) & {pct(r['cov80_centered'], 0)} \\\\")
        t += ["\\bottomrule", "\\end{tabular}"]
        (HERE / "tab_explore.tex").write_text("\n".join(t))
        e24 = ex["by_h"]["24"]
        out.append(macro("CrpsCentred", f(e24["crps_centered"], 1)))
        out.append(macro("CrpsCentredSix", f(ex["by_h"]["6"]["crps_centered"], 1)))
        out.append(macro("CrpsCentredTwelve", f(ex["by_h"]["12"]["crps_centered"], 1)))
        out.append(macro("DmCentredSixP", pval(ex["by_h"]["6"]["dm_vs_garch"][1])))
        out.append(macro("DmCentredTwelveP", pval(ex["by_h"]["12"]["dm_vs_garch"][1])))
        out.append(macro("KCentredMin", f(min(ex["k_centered"]))))
        out.append(macro("KCentredMax", f(max(ex["k_centered"]))))
    out.append(macro("VarInflation", f(va["kronos_cal"]["bias_ratio"], 1)))
    out.append(macro("VarRatioRaw", f(va["kronos"]["bias_ratio"], 2)))
    if base_tag:
        out += build_size(tag, base_tag)
    (HERE / "generated.tex").write_text("".join(out))
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    for p in (ROOT / "results/analysis" / tag).glob("fig_*.png"):
        shutil.copy(p, figdir / p.name)
    print("macro e tabelle scritte in", HERE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-tag", default=None, help="risultati di Kronos-base per il confronto di dimensione")
    a = ap.parse_args()
    build(a.tag, a.base_tag)
