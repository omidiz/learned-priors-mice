"""Step 04: extract trial-aligned spike counts of good units for brain-wide-map probes.

Network-bound (each probe ~200 MB downloaded, ~0.3 MB kept), so probes are
processed by several threads; split across notebooks with --shard/--n-shards.
Re-running resumes (finished probes are skipped). Only public S3 is used for the
spike files, so many notebooks can run in parallel without Alyx rate limits.

Example (Kaggle):
    python scripts/08_neural_extract.py --out /kaggle/working/neural --shard 0 --n-shards 4
    python scripts/08_neural_extract.py --out /kaggle/working/neural --dry-run   # sizes only
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from priorspeed import ibl_data, neural  # noqa: E402
from priorspeed.parallel import shard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="neural")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-probes", type=int, default=None, help="for quick tests")
    ap.add_argument("--dry-run", action="store_true", help="only list probes and sizes")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "probes").mkdir(parents=True, exist_ok=True)

    one = ibl_data.connect(cache_dir=out / "ibl_cache")
    S = ibl_data.list_prior_sessions(one)
    S = S[S.task.eq("ephys") & S.projects.astype(str).str.contains(ibl_data.BWM_PROJECT)]
    P = neural.list_probes(one, S)
    P.to_csv(out / "probes_all.csv", index=False)
    print(f"{len(P)} probes in {P.eid.nunique()} sessions from {P.subject.nunique()} mice; "
          f"download {P.size_mb.sum() / 1e3:.0f} GB (median {P.size_mb.median():.0f} MB/probe)")
    if args.dry_run:
        return

    P = P.iloc[shard(list(range(len(P))), args.shard, args.n_shards)]
    if args.max_probes:
        P = P.head(args.max_probes)

    # trials of these sessions (small, direct S3)
    sess = S[S.eid.isin(P.eid)]
    ibl_data.download_trials(one, sess, out / "trials", workers=16)
    T = ibl_data.combine_trials(sess, out / "trials")
    T.to_parquet(out / f"trials_shard{args.shard}.parquet")
    by_eid = dict(tuple(T.groupby("eid")))

    from iblatlas.regions import BrainRegions
    regions = BrainRegions()
    http = requests.Session()
    http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.threads * 2))

    def job(row):
        stem = out / "probes" / f"{row['eid']}_{row['probe']}"
        if Path(f"{stem}_units.parquet").exists():
            return row["eid"], row["probe"], "cached", None, 0
        if row["eid"] not in by_eid:
            return row["eid"], row["probe"], "no_trials", None, 0
        t0 = time.time()
        for k in range(3):
            try:
                units, arrs = neural.extract_probe(row, by_eid[row["eid"]], http, regions)
                np.savez_compressed(f"{stem}.npz", **arrs)
                units.to_parquet(f"{stem}_units.parquet")  # written last = completion marker
                return row["eid"], row["probe"], "ok", None, round(time.time() - t0, 1)
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                time.sleep(5 * (k + 1))
        return row["eid"], row["probe"], "failed", err, 0

    log, t_start = [], time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        futs = [ex.submit(job, r) for r in P.to_dict("records")]
        for i, f in enumerate(as_completed(futs), 1):
            log.append(f.result())
            if i % 10 == 0 or i == len(futs):
                el = time.time() - t_start
                print(f"{i}/{len(futs)} probes, {el / 60:.1f} min elapsed, "
                      f"~{el / i * (len(futs) - i) / 60:.0f} min left, "
                      f"{sum(x[2] == 'failed' for x in log)} failed", flush=True)
    L = pd.DataFrame(log, columns=["eid", "probe", "status", "error", "seconds"])
    L.to_csv(out / f"extract_log_shard{args.shard}.csv", index=False)
    print(L.status.value_counts().to_string())

    U = pd.concat([pd.read_parquet(f) for f in sorted((out / "probes").glob("*_units.parquet"))
                   if f.name.split("_probe")[0] in set(P.eid)], ignore_index=True)
    U.to_parquet(out / f"units_shard{args.shard}.parquet")
    print(f"{len(U)} good units in {U.region.nunique()} regions; "
          f"top regions: {U.region.value_counts().head(8).to_dict()}")


if __name__ == "__main__":
    main()
