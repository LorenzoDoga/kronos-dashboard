"""Analisi esplorativa (NON pre-registrata): da dove viene l'errore di Kronos?

Scompone l'errore distributivo in una componente di posizione (drift della
mediana) e una di scala. Variante "kronos_centered": scenari Kronos traslati a
mediana zero (nessun drift) e riscalati con k_h stimato SOLO in validazione.
Se il CRPS migliora molto, il difetto principale è la direzione/drift inventato.

    python -m kronosdash.exploratory --tag test_T1_p0.9_n30 --val-tag val_T1_p0.9_n30
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .analysis import OUT_DIR, build, crps_fair, diebold_mariano, fit_scale, scale_paths_steps
from .experiment import HORIZON


def center(lp: np.ndarray) -> np.ndarray:
    return lp - np.median(lp, axis=0, keepdims=True)


def run(tag: str, val_tag: str) -> dict:
    val = build(val_tag, with_baselines=False)
    for recs in val.values():
        for r in recs:
            r["kc"] = center(r["kronos"])
    k = fit_scale(val, method="kc")
    test = build(tag)
    out = {"k_centered": k.tolist(), "by_h": {}}
    for h in (1, 6, 12, 24):
        a, g, cov = [], [], []
        per_origin_a, per_origin_g = {}, {}
        for sym, recs in test.items():
            for j, r in enumerate(recs):
                x = scale_paths_steps(center(r["kronos"]), k)[:, h - 1]
                y = r["y"][h - 1]
                ca, cg = crps_fair(x, y), crps_fair(r["garch"][:, h - 1], y)
                a.append(ca); g.append(cg)
                per_origin_a.setdefault(j, []).append(ca); per_origin_g.setdefault(j, []).append(cg)
                lo, hi = np.quantile(x, [0.1, 0.9]); cov.append(lo <= y <= hi)
        la = np.array([np.mean(v) for _, v in sorted(per_origin_a.items())])
        lg = np.array([np.mean(v) for _, v in sorted(per_origin_g.items())])
        out["by_h"][h] = {"crps_centered": float(np.mean(a)) * 1e4, "crps_garch": float(np.mean(g)) * 1e4,
                          "cov80_centered": float(np.mean(cov)), "dm_vs_garch": diebold_mariano(la, lg)}
    (OUT_DIR / tag / "exploratory.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--val-tag", required=True)
    a = ap.parse_args()
    print(json.dumps(run(a.tag, a.val_tag), indent=1))
