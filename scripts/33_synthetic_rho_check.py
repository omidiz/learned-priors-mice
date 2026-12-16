"""Check of the synthetic-decoder (misspecification) null used for trial-by-trial coupling.

Each synthetic decoder is rho * z_target + roll(residual, k). The circular shift preserves the
residual's autocorrelation but does not keep the synthetic decoder's correlation with the target
exactly at rho, because the target is slowly varying. For every prior-decodable session (all
units), this script recomputes the decoder output exactly as in step 14 and, for each of 50
synthetic decoders, records its realised correlation with the target and its coupling Wald z.
It then compares the coupling z against (i) the original null and (ii) a null adjusted to zero
correlation deviation (per-session regression of synthetic Wald z on the deviation, evaluated
at zero), for the base model and for the saturated base after movement removal.

    python scripts/33_synthetic_rho_check.py --out results/review               # previous decoder
    python scripts/33_synthetic_rho_check.py --crossfit --out results/review    # fully cross-fitted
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
CROSSFIT = "--crossfit" in sys.argv

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from priorspeed import decode  # noqa: E402
from priorspeed.parallel import pmap  # noqa: E402

K_SYN = 50


def null_with_rho(tg, yhat, target, levels, rng, extra):
    zy = (yhat - yhat.mean()) / (yhat.std() + 1e-12)
    zt = (target - target.mean()) / (target.std() + 1e-12)
    rho = float(np.mean(zy * zt))
    res = zy - rho * zt
    true, _ = decode.coupling_single(tg, yhat, levels, extra)
    n = len(zy)
    rows = []
    for _ in range(K_SYN):
        sh = int(rng.integers(n // 10, n - n // 10))
        syn = rho * zt + np.roll(res, sh)
        r_syn = float(np.corrcoef(syn, zt)[0, 1])
        w, _ = decode.coupling_single(tg, syn, levels, extra)
        rows.append((r_syn, w))
    a = np.array([r for r in rows if np.isfinite(r[1])])
    dev = a[:, 0] - rho
    m, s = a[:, 1].mean(), a[:, 1].std()
    # null mean adjusted to zero deviation of the realised correlation
    b = np.polyfit(dev, a[:, 1], 1) if dev.std() > 0 else (0.0, m)
    m_adj = float(np.polyval(b, 0.0))
    s_adj = float(np.std(a[:, 1] - np.polyval(b, dev)))
    return {"rho": rho, "dev_mean": float(dev.mean()), "dev_sd": float(dev.std()),
            "dev_abs_mean": float(np.abs(dev).mean()), "wald": true, "null_mean": m, "null_sd": s,
            "z": (true - m) / (s + 1e-9), "null_mean_adj": m_adj, "z_adj": (true - m_adj) / (s_adj + 1e-9),
            "slope_wald_on_dev": float(b[0])}


def fit(X, tg, target):
    if CROSSFIT:
        return decode.cv_ridge_crossfit(X, tg["prior_fold"], target)[0]
    return decode.cv_ridge_folds(X, target)[0]


def job(item):
    i, eid, trials, files, move = item
    probes = []
    for stem in files:
        z = np.load(f"{stem}.npz")
        probes.append(({k: z[k] for k in z.files}, pd.read_parquet(f"{stem}_units.parquet")))
    try:
        rng = np.random.default_rng(i)
        common = None
        for arr, _ in probes:
            common = set(arr["trial"].tolist()) if common is None else common & set(arr["trial"].tolist())
        tid, tg, _ = decode.session_targets(trials, rng, common)
        blocks, beryl = [], []
        for arr, units in probes:
            pos = pd.Series(np.arange(len(arr["trial"])), index=arr["trial"])
            idx = pos.reindex(tid).to_numpy()
            blocks.append(arr["counts_pre"][:, idx.astype(int)].T.astype(float))
            beryl.append(units.region.to_numpy())
        X, beryl = np.hstack(blocks), np.concatenate(beryl)
        X = X[:, ~np.isin(beryl, list(decode.EXCLUDE_REGIONS))]
        X = X[:, X.std(0) > 0]
        n = len(tid)
        lev = np.unique(tg["sc"])
        Mv = decode.movement_matrix(move, tid)
        target = tg["prior_cv"]
        out = {"eid": eid}
        yh = fit(X, tg, target)
        for k, v in null_with_rho(tg, yh, target, lev, rng, Mv).items():
            out[f"base_{k}"] = v
        M1 = np.column_stack([np.ones(n), Mv])
        Xr = X - M1 @ np.linalg.lstsq(M1, X, rcond=None)[0] + X.mean(0)
        Xr = Xr[:, Xr.std(0) > 0]
        yh = fit(Xr, tg, target)
        sat = np.column_stack([tg["sat"], Mv])
        for k, v in null_with_rho(tg, yh, target, lev, rng, sat).items():
            out[f"satmv_{k}"] = v
        return [out]
    except Exception as e:  # noqa: BLE001
        print("failed", eid, type(e).__name__, e, flush=True)
        return []


def mtest(df, col):
    mm = df.groupby("subject")[col].mean().dropna()
    t = stats.ttest_1samp(mm, 0)
    return {"mice": int(len(mm)), "mean": round(float(mm.mean()), 3), "p": float("%.2g" % t.pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", default=str(ROOT / "results/neural"))
    ap.add_argument("--video", default=str(ROOT / "results/step12/video_features.parquet"))
    ap.add_argument("--step13", default=str(ROOT / "results/step13/neural_metrics.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--crossfit", action="store_true", help="fully cross-fitted decoder (primary)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(args.step13)
    S = S[S.level == "all"]
    dec = set(S[S.p_prior < 0.05].eid)
    T = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{args.neural}/trials_shard*.parquet")])
    T = T.drop_duplicates(["eid", "trial"])
    stems = sorted(f[:-len("_units.parquet")] for f in glob.glob(f"{args.neural}/probes/*_units.parquet"))
    by_eid = {}
    for s in stems:
        by_eid.setdefault(Path(s).name.split("_probe")[0], []).append(s)
    tr = dict(tuple(T.groupby("eid")))
    mv = dict(tuple(pd.read_parquet(args.video).groupby("eid")))
    items = [(i, e, tr[e], f, mv.get(e)) for i, (e, f) in enumerate(sorted(by_eid.items()))
             if e in tr and e in dec and e in mv]
    if args.max_sessions:
        items = items[: args.max_sessions]
    print(f"{len(items)} sessions", flush=True)
    res = pmap(job, items, desc="synthetic-null check")
    D = pd.DataFrame([r for x in res for r in x])
    D = D.join(T.groupby("eid")[["subject"]].first(), on="eid")
    stem = "synthetic_rho_check_crossfit" if args.crossfit else "synthetic_rho_check"
    D.to_csv(out / f"{stem}.csv", index=False)
    R = {"n_sessions": int(len(D)), "n_mice": int(D.subject.nunique())}
    for p in ("base", "satmv"):
        R[p] = {"realised_minus_target_rho": {
                    "median_of_session_mean": round(float(D[f"{p}_dev_mean"].median()), 4),
                    "median_of_session_sd": round(float(D[f"{p}_dev_sd"].median()), 4),
                    "median_abs_dev": round(float(D[f"{p}_dev_abs_mean"].median()), 4),
                    "median_rho": round(float(D[f"{p}_rho"].median()), 3)},
                "median_slope_wald_on_dev": round(float(D[f"{p}_slope_wald_on_dev"].median()), 3),
                "z_vs_null": mtest(D, f"{p}_z"), "z_vs_null_adjusted": mtest(D, f"{p}_z_adj")}
    (out / f"{stem}.json").write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
