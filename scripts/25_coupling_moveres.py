"""Step 14 (review round 3, points 2 and 3): trial-by-trial coupling with the saturated
behavioural base AFTER regressing pre-stimulus movements out of the neural activity, each
with the synthetic-decoder (misspecification) null, for all units and each Cosmos
division; plus fold-level decoder-sign diagnostics for the negative coupling in poorly
decoded sessions. No pseudo-session decoding (decodability/selection come from step 13).

With --crossfit, each test fold's decoder is trained on a target whose learning rate was fitted
without that fold, units are scaled on the training folds only, and lambda is chosen by inner
cross-validation (no information from the test fold).

Example (Kaggle):
    python scripts/25_coupling_moveres.py --neural results/neural --video results/step12/video_features.parquet \\
        --out /kaggle/working/results/step14 --shard 0 --n-shards 2
"""
import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["PRIORSPEED_N_PSEUDO"] = "0"  # read by priorspeed.decode at import (also in workers)
if "--crossfit" in sys.argv:  # fully cross-fitted decoder (target, scaling and lambda per test fold)
    os.environ["PRIORSPEED_CROSSFIT"] = "1"

from priorspeed.parallel import n_cores, pmap, shard  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from priorspeed import decode  # noqa: E402


def job(item):
    i, eid, trials, files, move = item
    probes = []
    for stem in files:
        z = np.load(f"{stem}.npz")
        probes.append(({k: z[k] for k in z.files}, pd.read_parquet(f"{stem}_units.parquet")))
    try:
        return decode.analyse_coupling(eid, trials, probes, seed=i, move=move)
    except Exception as e:  # noqa: BLE001
        print("failed", eid, type(e).__name__, e, flush=True)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", default="results/neural")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--crossfit", action="store_true", help="fully cross-fitted decoder (review round 6)")
    args = ap.parse_args()
    T = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{args.neural}/trials_shard*.parquet")])
    T = T.drop_duplicates(["eid", "trial"])
    stems = sorted(f[:-len("_units.parquet")] for f in glob.glob(f"{args.neural}/probes/*_units.parquet"))
    by_eid = {}
    for s in stems:
        by_eid.setdefault(Path(s).name.split("_probe")[0], []).append(s)
    tr = dict(tuple(T.groupby("eid")))
    mv = dict(tuple(pd.read_parquet(args.video).groupby("eid")))
    items = [(i, e, tr[e], f, mv.get(e)) for i, (e, f) in enumerate(sorted(by_eid.items())) if e in tr]
    items = shard(items, args.shard, args.n_shards)
    if args.max_sessions:
        items = items[: args.max_sessions]
    print(f"{len(items)} sessions; {n_cores()} cores", flush=True)
    res = pmap(job, items, desc="coupling (movement-removed)")
    M = pd.DataFrame([r for x in res for r in x])
    M = M.join(T.groupby("eid")[["subject", "lab"]].first(), on="eid")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    M.to_csv(out / f"coupling_metrics{tag}.csv", index=False)
    print(f"{len(M)} rows, {M.eid.nunique()} sessions, {M.subject.nunique()} mice")


if __name__ == "__main__":
    main()
