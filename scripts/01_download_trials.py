"""Step 1: download the trials table of every IBL session with a block prior.

Network-bound, so it uses many threads (default 32) rather than processes.
Can be split across notebooks with --shard/--n-shards; re-running resumes.

Example (Kaggle):
    python scripts/01_download_trials.py --out /kaggle/working/data
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorspeed import ibl_data  # noqa: E402
from priorspeed.parallel import shard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--threads", type=int, default=32)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--n-shards", type=int, default=1)
ap.add_argument("--max-sessions", type=int, default=None, help="for quick tests")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
one = ibl_data.connect(cache_dir=out / "ibl_cache")

S = ibl_data.list_prior_sessions(one)
S.to_csv(out / "sessions.csv", index=False)
print(f"{len(S)} sessions, {S.subject.nunique()} mice "
      f"({S[S.bwm_subject].subject.nunique()} brain-wide-map mice)")

S = S.iloc[shard(list(range(len(S))), args.shard, args.n_shards)]
if args.max_sessions:
    S = S.head(args.max_sessions)

log = ibl_data.download_trials(one, S, out / "trials", workers=args.threads)
log.to_csv(out / f"download_log_shard{args.shard}.csv", index=False)
print(log.status.value_counts().to_string())

T = ibl_data.combine_trials(S, out / "trials")
name = "all_trials.parquet" if args.n_shards == 1 else f"trials_shard{args.shard}.parquet"
T.to_parquet(out / name)
print(f"saved {out / name}: {len(T)} trials, {T.eid.nunique()} sessions")
