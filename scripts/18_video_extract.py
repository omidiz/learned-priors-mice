"""Step 12a: per-trial uninstructed-movement features for all brain-wide-map sessions.

Downloads only processed files (~35 MB per session: motion energy, pupil, wheel,
licks) from the public S3 bucket, with several threads, and keeps one small table
per session. Output: <out>/video_features.parquet (and per-session files; resumable).

    python scripts/18_video_extract.py --trials results/neural/trials_shard0.parquet --out /kaggle/working/video
"""
import argparse
import glob
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from priorspeed import ibl_data, video  # noqa: E402
from priorspeed.parallel import shard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-sessions", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    T = pd.concat([pd.read_parquet(f) for f in sorted({f for p in args.trials for f in glob.glob(p)})])
    one = ibl_data.connect(cache_dir=out / "ibl_cache")
    S = one._cache["sessions"].reset_index().rename(columns={"id": "eid"})
    S["eid"] = S.eid.astype(str)
    S = S[S.eid.isin(set(T.eid))]
    urls = video.url_table(one, S)
    eids = shard(sorted(set(T.eid)), args.shard, args.n_shards)
    if args.max_sessions:
        eids = eids[: args.max_sessions]
    by_eid = dict(tuple(T.groupby("eid")))
    http = requests.Session()
    http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.threads * 2))
    print(f"{len(eids)} sessions; with video files: {sum(e in urls for e in eids)}", flush=True)

    def job(eid):
        f = out / "sessions" / f"{eid}.parquet"
        if f.exists():
            return eid, "cached"
        if eid not in urls:
            return eid, "no_files"
        for k in range(3):
            try:
                video.extract_session(urls[eid], by_eid[eid], http).to_parquet(f)
                return eid, "ok"
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                time.sleep(3 * (k + 1))
        return eid, err

    log, t0 = [], time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        futs = [ex.submit(job, e) for e in eids]
        for i, fu in enumerate(as_completed(futs), 1):
            log.append(fu.result())
            if i % 25 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} sessions, {(time.time() - t0) / 60:.1f} min", flush=True)
    L = pd.DataFrame(log, columns=["eid", "status"])
    L.to_csv(out / f"video_log_shard{args.shard}.csv", index=False)
    print(L.status.str[:40].value_counts().to_string())
    V = pd.concat([pd.read_parquet(f) for f in sorted((out / "sessions").glob("*.parquet"))], ignore_index=True)
    V.to_parquet(out / "video_features.parquet")
    print(f"{len(V)} trials, {V.eid.nunique()} sessions; feature coverage:",
          V[video.FEATURES].notna().mean().round(2).to_dict())


if __name__ == "__main__":
    main()
