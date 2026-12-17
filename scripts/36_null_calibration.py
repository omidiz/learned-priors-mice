"""Step 16 (supervisor review, points 2 and 3): calibration of the two decoding nulls, a
matched-donor permutation null, and coupling with independent session selection.

Per session (all units), with the cross-fitted decoder of step 15:

Null calibration (whole session)
  The decodability of the behavioural prior is tested against two nulls: pseudo-priors
  (choices simulated on pseudo-sessions; N_PSEUDO) and the behavioural priors of other
  mice's sessions (session-permutation donors). Each null is a stand-in for "a target
  with no relation to these neurons", so each can be checked with targets that are
  known to be unrelated:
    fpr_pseudo_on_donor    donor traces (real behaviour, real slow drifts) tested against
                           the pseudo-prior null: fraction with p <= 0.05. Above 0.05
                           means the pseudo null is too liberal for realistic targets.
    fpr_perm_on_pseudo     pseudo-priors tested against the donor null.
    fpr_matched_on_donor   random donors tested against the matched-donor null.
  Matched-donor null: from all sessions of other mice, the N_MATCH donors whose traces
  (truncated to this session's length) are closest to this session's target in low-
  frequency power and autocorrelation at lags 10 and 50 (standardised Euclidean).
  z/p of the true target against each null: pseudo, random donors, matched donors.

Independent selection (first half) and coupling (second half)
  Decodability is re-tested on the first half of the session only, against the pseudo,
  random-donor and matched-donor nulls. Coupling is tested on the second half only,
  with the synthetic-decoder null (base and saturated behavioural models, neural
  activity as recorded and after regressing out pre-stimulus movements).

Outputs (--out): null_calibration.csv (one row per session).
Example (Kaggle, 4 cores; about 1-2 h):
    python scripts/36_null_calibration.py --neural results/neural \\
        --video results/step12/video_features.parquet --out /kaggle/working/results/step16/nulls
"""
import argparse
import warnings
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PRIORSPEED_N_PSEUDO", "200")  # as in step 13
os.environ["PRIORSPEED_CROSSFIT"] = "1"

from priorspeed.parallel import n_cores, pmap, shard  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from priorspeed import decode  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")

N_RANDOM = 200   # random donors (at most; as in step 13)
N_MATCH = 100    # matched donors (at most half of the eligible pool)
MIN_POOL = 40    # fewer eligible donors: no donor nulls for the session
ALPHA = 0.05


def feats(x):
    return np.array([decode._lowfreq(x), decode._ac(x, 10), decode._ac(x, 50)])


def emp_p(stat, null):
    null = null[np.isfinite(null)]
    return (np.sum(null >= stat) + 1) / (len(null) + 1) if len(null) > 10 else np.nan


def zscore(stat, null):
    null = null[np.isfinite(null)]
    return (stat - null.mean()) / (null.std() + 1e-9) if len(null) > 10 else np.nan


def fpr(fake, null):
    """Fraction of fake targets (known unrelated) declared decodable against `null`."""
    ps = np.array([emp_p(v, null) for v in fake if np.isfinite(v)])
    ps = ps[np.isfinite(ps)]
    return float(np.mean(ps <= ALPHA)) if len(ps) >= 10 else np.nan


def syn_null(tg, yh, target, lev, rng, extra, rows, k=50):
    """decode.synthetic_coupling_null restricted to the trials in `rows`."""
    zy = (yh - yh.mean()) / (yh.std() + 1e-12)
    zt = (target - target.mean()) / (target.std() + 1e-12)
    rho = float(np.mean(zy * zt))
    res = zy - rho * zt
    t, b = decode.coupling_single(tg, yh, lev, extra, rows=rows)
    n = len(zy)
    null = []
    for _ in range(k):
        sh = int(rng.integers(n // 10, n - n // 10))
        null.append(decode.coupling_single(tg, rho * zt + np.roll(res, sh), lev, extra, rows=rows)[0])
    null = np.array([v for v in null if np.isfinite(v)])
    m, s = (null.mean(), null.std()) if len(null) > 5 else (np.nan, np.nan)
    return t, (t - m) / (s + 1e-9), b


def job(item):
    i, eid, trials, files, pool, move = item
    try:
        return _job(i, eid, trials, files, pool, move)
    except Exception as e:  # noqa: BLE001
        print("failed", eid, type(e).__name__, e, flush=True)
        return []


def _job(i, eid, trials, files, pool, move):
    rng = np.random.default_rng(i)
    probes = []
    for stem in files:
        z = np.load(f"{stem}.npz")
        probes.append(({k: z[k] for k in z.files}, pd.read_parquet(f"{stem}_units.parquet")))
    common = None
    for arr, _ in probes:
        common = set(arr["trial"].tolist()) if common is None else common & set(arr["trial"].tolist())
    tid, tg, _ = decode.session_targets(trials, rng, common)
    n = len(tid)
    if n < decode.MIN_TRIALS:
        return []
    blocks, atlas, beryl = [], [], []
    for arr, units in probes:
        pos = pd.Series(np.arange(len(arr["trial"])), index=arr["trial"])
        idx = pos.reindex(tid).to_numpy()
        blocks.append(arr["counts_pre"][:, idx.astype(int)].T.astype(float))
        beryl.append(units.region.to_numpy())
    X = np.hstack(blocks)
    X = X[:, ~np.isin(np.concatenate(beryl), list(decode.EXCLUDE_REGIONS))]
    X = X[:, X.std(0) > 0]
    if X.shape[1] < decode.MIN_UNITS:
        return []
    # donors: other mice's sessions at least as long, truncated to this session's length
    long_enough = [t[:n] for t in pool if len(t) >= n]
    don = np.column_stack(long_enough) if long_enough else np.zeros((n, 0))
    ft = feats(tg["prior"])
    has_don = don.shape[1] >= MIN_POOL
    if has_don:
        order = rng.permutation(don.shape[1])[:N_RANDOM]
        rand = don[:, order]
        F = np.array([feats(don[:, j]) for j in range(don.shape[1])])
        sd = np.nanstd(F, 0) + 1e-9
        dist = np.sqrt(np.nansum(((F - ft) / sd) ** 2, 1))
        near = np.argsort(dist)[:min(N_MATCH, don.shape[1] // 2)]
        matched = don[:, near]
        outside = ~np.isin(order, near)  # random donors that are not in the matched set
    else:
        rand = matched = np.zeros((n, 0))
        outside = np.zeros(0, bool)
    npz = tg["pseudo_prior"].shape[1]
    Y = np.column_stack([tg["prior"], tg["pseudo_prior"], rand, matched])
    i_ps, i_rd, i_mt = 1, 1 + npz, 1 + npz + rand.shape[1]

    def null_block(r2, tag):
        true, ps, rd, mt = r2[0], r2[i_ps:i_rd], r2[i_rd:i_mt], r2[i_mt:]
        return {f"r2_prior{tag}": true,
                f"z_pseudo{tag}": zscore(true, ps), f"p_pseudo{tag}": emp_p(true, ps),
                f"z_perm{tag}": zscore(true, rd), f"p_perm{tag}": emp_p(true, rd),
                f"z_matched{tag}": zscore(true, mt), f"p_matched{tag}": emp_p(true, mt),
                f"fpr_pseudo_on_donor{tag}": fpr(rd, ps),
                f"fpr_perm_on_pseudo{tag}": fpr(ps, rd),
                f"fpr_matched_on_donor{tag}": fpr(rd[outside], mt),
                f"r2_pseudo_mean{tag}": float(np.nanmean(ps)), f"r2_perm_mean{tag}": float(np.nanmean(rd)),
                f"r2_matched_mean{tag}": float(np.nanmean(mt))}

    row = {"eid": eid, "n_units": X.shape[1], "n_trials": n, "n_donor_pool": don.shape[1],
           "lf_true": ft[0], "ac10_true": ft[1], "ac50_true": ft[2]}
    Fm = F[near] if has_don else np.full((1, 3), np.nan)
    Fr = F[order] if has_don else np.full((1, 3), np.nan)
    row.update({"n_random": rand.shape[1], "n_matched": matched.shape[1],
                "lf_matched": float(np.nanmean(Fm[:, 0])), "ac10_matched": float(np.nanmean(Fm[:, 1])),
                "ac50_matched": float(np.nanmean(Fm[:, 2])), "lf_random": float(np.nanmean(Fr[:, 0])),
                "ac10_random": float(np.nanmean(Fr[:, 1])), "ac50_random": float(np.nanmean(Fr[:, 2])),
                "lf_pseudo": float(np.mean([decode._lowfreq(tg["pseudo_prior"][:, j]) for j in range(min(20, npz))]))})
    r2, _ = decode.cv_ridge_r2(X, Y)
    row.update(null_block(r2, ""))
    half = np.arange(n) < n // 2
    r2h, _ = decode.cv_ridge_r2(X[half], Y[half])
    row.update(null_block(r2h, "_h1"))
    # coupling on the second half (cross-fitted decoder over the whole session)
    lev = np.unique(tg["sc"])
    Mv = decode.movement_matrix(move, tid) if move is not None else np.zeros((n, 0))
    has_mv = Mv.shape[1] > 0
    extra_b = Mv if has_mv else None
    sat = np.column_stack([tg["sat"], Mv]) if has_mv else tg["sat"]
    variants = [("", X)]
    if has_mv:
        M1 = np.column_stack([np.ones(n), Mv])
        Xr = X - M1 @ np.linalg.lstsq(M1, X, rcond=None)[0] + X.mean(0)
        variants.append(("_moveres", Xr[:, Xr.std(0) > 0]))
    row["has_video"] = has_mv
    for sfx, Xv in variants:
        yh = decode.cv_ridge_crossfit(Xv, tg["prior_fold"], tg["prior_cv"])[0]
        for base, extra in (("base", extra_b), ("sat", sat)):
            for part, rows in (("h2", ~half), ("full", np.ones(n, bool))):
                if part == "full" and base == "base":
                    continue  # whole-session values are in step 15; one check column is enough
                t, z, b = syn_null(tg, yh, tg["prior_cv"], lev, rng, extra, rows)
                row[f"wald_{base}_{part}{sfx}"] = t
                row[f"z_{base}_vs_syn_{part}{sfx}"] = z
                row[f"dP_{base}_{part}{sfx}"] = b / 4 if np.isfinite(b) else np.nan
    return [row]


def trace_job(item):
    eid, trials = item
    try:
        return eid, decode.session_prior_trace(trials)
    except Exception:  # noqa: BLE001
        return eid, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", default="results/neural")
    ap.add_argument("--video", default="results/step12/video_features.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--pool-limit", type=int, default=None, help="testing: donor pool from the first N sessions")
    args = ap.parse_args()
    T = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{args.neural}/trials_shard*.parquet")])
    T = T.drop_duplicates(["eid", "trial"])
    stems = sorted(f[:-len("_units.parquet")] for f in glob.glob(f"{args.neural}/probes/*_units.parquet"))
    by_eid = {}
    for s in stems:
        by_eid.setdefault(Path(s).name.split("_probe")[0], []).append(s)
    tr = dict(tuple(T.groupby("eid")))
    traces = dict(pmap(trace_job, [(e, tr[e]) for e in sorted(tr)[:args.pool_limit]],
                       desc="prior traces"))
    subj = T.groupby("eid").subject.first()
    ok = [e for e, t in traces.items() if t is not None]
    mv = dict(tuple(pd.read_parquet(args.video).groupby("eid"))) if Path(args.video).exists() else {}
    items = [(i, e, tr[e], f, [traces[o] for o in ok if subj[o] != subj[e]], mv.get(e))
             for i, (e, f) in enumerate(sorted(by_eid.items())) if e in tr]
    items = shard(items, args.shard, args.n_shards)
    if args.max_sessions:
        items = items[: args.max_sessions]
    print(f"{len(items)} sessions; {n_cores()} cores; N_PSEUDO={decode.N_PSEUDO}", flush=True)
    res = pmap(job, items, desc="null calibration")
    M = pd.DataFrame([r for x in res for r in x])
    M = M.join(T.groupby("eid")[["subject", "lab", "date"]].first(), on="eid")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    M.to_csv(out / f"null_calibration{tag}.csv", index=False)
    print(f"{len(M)} sessions, {M.subject.nunique()} mice")


if __name__ == "__main__":
    main()
