"""Decomposition of the difference between the previous and the fully cross-fitted coupling decoder.

The previous decoder (step 14) differed from the fully cross-fitted one (step 15) in three ways:
(i) units were scaled with whole-session statistics, (ii) lambda was chosen by cross-validated R^2
over all folds, and (iii) every fold was trained on the same target, whose learning rate was fitted
without the test fold of the coupling model but with data that included the decoder's test fold.
For every prior-decodable session (all units, movements regressed out, saturated base) this script
turns each change on alone and all together, and records the strictest coupling test (saturated
base, movements removed, relative to the synthetic null) and the decoder-target correlation.

    python scripts/34_crossfit_decomposition.py --out results/review
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PRIORSPEED_N_PSEUDO"] = "0"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from priorspeed import decode  # noqa: E402
from priorspeed.parallel import pmap  # noqa: E402

L = decode.LAMBDAS
# name: (training-fold scaling, inner-CV lambda, per-fold target)
VARIANTS = {"previous": (0, 0, 0), "train_scaling": (1, 0, 0), "inner_lambda": (0, 1, 0),
            "perfold_target": (0, 0, 1), "full_crossfit": (1, 1, 1)}


def ridge(Xs, y, lam_list):
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    ym = y.mean()
    Uty = U.T @ (y - ym)
    return [(Vt.T @ ((s / (s ** 2 + lam)) * Uty), ym) for lam in lam_list]


def decoder(X, Yf, ycv, scale_train, inner, perfold, n_folds=5):
    n = len(X)
    folds = np.array_split(np.arange(n), n_folds)
    pred = np.zeros((len(L), n))
    out = np.zeros(n)
    for k, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        y = Yf[:, k] if perfold else ycv
        mu, sd = (X[tr].mean(0), X[tr].std(0) + 1e-6) if scale_train else (X.mean(0), X.std(0) + 1e-6)
        if inner:
            inn = [f for j, f in enumerate(folds) if j != k]
            sc = np.zeros(len(L))
            for j, vf in enumerate(inn):
                it = np.concatenate([f for i, f in enumerate(inn) if i != j])
                m2, s2 = (X[it].mean(0), X[it].std(0) + 1e-6) if scale_train else (mu, sd)
                for i, (w, b) in enumerate(ridge((X[it] - m2) / s2, y[it], L)):
                    sc[i] += ((((X[vf] - m2) / s2) @ w + b - y[vf]) ** 2).sum()
            best = int(np.argmin(sc))
            w, b = ridge((X[tr] - mu) / sd, y[tr], [L[best]])[0]
            out[te] = ((X[te] - mu) / sd) @ w + b
        else:
            for i, (w, b) in enumerate(ridge((X[tr] - mu) / sd, y[tr], L)):
                pred[i, te] = ((X[te] - mu) / sd) @ w + b
    if not inner:
        out = pred[int(np.argmin(((pred - ycv[None]) ** 2).sum(1)))]
    return out


def job(item):
    i, eid, trials, files, move = item
    try:
        probes = []
        for stem in files:
            z = np.load(f"{stem}.npz")
            probes.append(({k: z[k] for k in z.files}, pd.read_parquet(f"{stem}_units.parquet")))
        rng = np.random.default_rng(i)
        common = None
        for a, _ in probes:
            common = set(a["trial"].tolist()) if common is None else common & set(a["trial"].tolist())
        tid, tg, _ = decode.session_targets(trials, rng, common)
        blocks, beryl = [], []
        for a, units in probes:
            idx = pd.Series(np.arange(len(a["trial"])), index=a["trial"]).reindex(tid).to_numpy().astype(int)
            blocks.append(a["counts_pre"][:, idx].T.astype(float))
            beryl.append(units.region.to_numpy())
        X = np.hstack(blocks)
        X = X[:, ~np.isin(np.concatenate(beryl), list(decode.EXCLUDE_REGIONS))]
        n = len(tid)
        Mv = decode.movement_matrix(move, tid)
        M1 = np.column_stack([np.ones(n), Mv])
        X = X - M1 @ np.linalg.lstsq(M1, X, rcond=None)[0] + X.mean(0)
        X = X[:, X.std(0) > 0]
        sat = np.column_stack([tg["sat"], Mv])
        lev = np.unique(tg["sc"])
        row = {"eid": eid}
        for name, flags in VARIANTS.items():
            yh = decoder(X, tg["prior_fold"], tg["prior_cv"], *flags)
            t, m, s, rho = decode.synthetic_coupling_null(tg, yh, tg["prior_cv"], lev,
                                                          np.random.default_rng(i), extra=sat)
            row[name] = (t - m) / (s + 1e-9)
            row[f"{name}_rho"] = rho
        return [row]
    except Exception as e:  # noqa: BLE001
        print("failed", eid, type(e).__name__, e, flush=True)
        return []


LABELS = {"previous": "whole-session decoder", "train_scaling": "training-fold scaling only",
          "inner_lambda": "nested $\\lambda$ only", "perfold_target": "per-fold target only",
          "full_crossfit": "fully cross-fitted"}


def fmt_p(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def write_table(R, path):
    yes = {0: "--", 1: "yes"}
    lines = []
    for name, flags in VARIANTS.items():
        r = R[name]
        lines.append(f"{LABELS[name]} & {yes[flags[2]]} & {yes[flags[0]]} & {yes[flags[1]]} & "
                     f"{r['mean']:.2f} & {fmt_p(r['p'])} & {r['median_decoder_target_rho']:.2f} \\\\")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", default=str(ROOT / "results/neural"))
    ap.add_argument("--video", default=str(ROOT / "results/step12/video_features.parquet"))
    ap.add_argument("--step13", default=str(ROOT / "results/step13/neural_metrics.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--table-only", action="store_true", help="rewrite Table S4 from the saved JSON")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = ROOT / "paper/tables/tableS4_crossfit_decomposition.tex"
    if args.table_only:
        write_table(json.loads((out / "crossfit_decomposition.json").read_text()), table)
        return
    S = pd.read_csv(args.step13)
    dec = set(S[(S.level == "all") & (S.p_prior < 0.05)].eid)
    T = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{args.neural}/trials_shard*.parquet")])
    T = T.drop_duplicates(["eid", "trial"])
    by_eid = {}
    for s in sorted(f[:-len("_units.parquet")] for f in glob.glob(f"{args.neural}/probes/*_units.parquet")):
        by_eid.setdefault(Path(s).name.split("_probe")[0], []).append(s)
    tr = dict(tuple(T.groupby("eid")))
    mv = dict(tuple(pd.read_parquet(args.video).groupby("eid")))
    items = [(i, e, tr[e], f, mv[e]) for i, (e, f) in enumerate(sorted(by_eid.items()))
             if e in tr and e in dec and e in mv]
    D = pd.DataFrame([r for x in pmap(job, items, desc="decomposition") for r in x])
    D = D.join(T.groupby("eid")[["subject"]].first(), on="eid")
    D.to_csv(out / "crossfit_decomposition.csv", index=False)
    R = {"n_sessions": int(len(D)), "n_mice": int(D.subject.nunique()),
         "test": "z_syn, saturated base, movements removed, all units, prior-decodable sessions"}
    for name in VARIANTS:
        mm = D.groupby("subject")[name].mean()
        R[name] = {"mean": round(float(mm.mean()), 3), "p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue),
                   "median_decoder_target_rho": round(float(D[f"{name}_rho"].median()), 3)}
    (out / "crossfit_decomposition.json").write_text(json.dumps(R, indent=2))
    write_table(R, table)
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
