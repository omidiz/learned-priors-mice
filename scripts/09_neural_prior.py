"""Step 05a: prior decoding per session x region (all CPU cores).

Reads the step-04 extraction (results/neural) and writes neural_metrics.csv:
one row per session x region with prior-decoding strength (R^2 and z-score vs
pseudo-sessions), the neural updating speed (learning rate / hazard rate whose
trace is best decoded) and firing-rate measures.

Example (Kaggle):
    python scripts/09_neural_prior.py --neural results/neural --out /kaggle/working/results
"""
import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorspeed.parallel import n_cores, pmap, shard  # noqa: E402  (sets thread env first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from priorspeed import decode  # noqa: E402


def prior_trace_job(item):
    eid, trials = item
    try:
        return eid, decode.session_prior_trace(trials)
    except Exception:  # noqa: BLE001
        return eid, None


def job(item):
    i, eid, trials, files, perm, move = item
    probes = []
    for stem in files:
        z = np.load(f"{stem}.npz")
        probes.append(({k: z[k] for k in z.files}, pd.read_parquet(f"{stem}_units.parquet")))
    try:
        return decode.analyse_session(eid, trials, probes, seed=i, perm_traces=perm, move=move)
    except Exception as e:  # noqa: BLE001
        print("failed", eid, type(e).__name__, e, flush=True)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", default="results/neural")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--n-pseudo", type=int, default=None, help="pseudo-sessions per test (default 100)")
    ap.add_argument("--video", default=None, help="video_features.parquet from 18_video_extract.py")
    args = ap.parse_args()
    if args.n_pseudo:  # read by priorspeed.decode at import, also in the worker processes
        os.environ["PRIORSPEED_N_PSEUDO"] = str(args.n_pseudo)
        decode.N_PSEUDO = args.n_pseudo

    T = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{args.neural}/trials_shard*.parquet")])
    T = T.drop_duplicates(["eid", "trial"])
    stems = sorted(f[:-len("_units.parquet")] for f in glob.glob(f"{args.neural}/probes/*_units.parquet"))
    by_eid = {}
    for s in stems:
        by_eid.setdefault(Path(s).name.split("_probe")[0], []).append(s)
    tr = dict(tuple(T.groupby("eid")))
    items = [(i, e, tr[e], f) for i, (e, f) in enumerate(sorted(by_eid.items())) if e in tr]
    items = shard(items, args.shard, args.n_shards)
    if args.max_sessions:
        items = items[: args.max_sessions]
    # session-permutation null: behavioural priors of sessions from OTHER mice
    traces = dict(pmap(prior_trace_job, [(e, tr[e]) for e in sorted(tr)], desc="prior traces"))
    subj = T.groupby("eid").subject.first()
    rng = np.random.default_rng(0)
    eids_all = [e for e, t in traces.items() if t is not None]
    n_perm = int(os.environ.get("PRIORSPEED_N_PSEUDO", 100))
    mv = dict(tuple(pd.read_parquet(args.video).groupby("eid"))) if args.video else {}
    items = [(i, e, t, f, [traces[o] for o in rng.permutation([x for x in eids_all if subj[x] != subj[e]])
                            [: 3 * n_perm]], mv.get(e)) for (i, e, t, f) in items]
    print(f"{len(items)} sessions, {len(stems)} probes; {n_cores()} cores", flush=True)

    res = pmap(job, items, desc="decoding prior")
    M = pd.DataFrame([r for x in res for r in x])
    meta = T.groupby("eid")[["subject", "lab", "date"]].first()
    M = M.join(meta, on="eid")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    M.to_csv(out / f"neural_metrics{tag}.csv", index=False)
    print(f"{len(M)} session x region rows, {M.region.nunique()} regions, {M.subject.nunique()} mice; "
          f"significant (p<0.05): {(M.p_block < 0.05).mean():.2f}")


if __name__ == "__main__":
    main()
