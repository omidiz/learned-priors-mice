"""Step 2: fit prior-updating models per session and per mouse (CPU-bound, all cores).

For every mouse:
  * per-session fits (learning rate alpha, stimulus and action kernels) + descriptives
  * pooled fit over all its good sessions
  * split-half fits (odd vs even sessions by date) for test-retest reliability
  * model-free block-switch time constant (tau_mf), pooled and per half

One job per mouse, spread over all cores. Mice can be split across notebooks with
--shard/--n-shards; then run 03_summarize.py on all shard outputs together.

Example (Kaggle):
    python scripts/02_fit_behavior.py --trials /kaggle/working/data/all_trials.parquet \
        --out /kaggle/working/results
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorspeed.parallel import n_cores, pmap, shard  # noqa: E402  (sets thread env first)

import pandas as pd  # noqa: E402

from priorspeed import models  # noqa: E402

# Session inclusion criteria
MIN_VALID_TRIALS = 300
MIN_ACC_HIGH = 0.80
MIN_SESSIONS_FOR_HALVES = 4


def fit_subject(item):
    subject, sessions = item  # sessions: list of (eid, meta dict, raw trials df), date-sorted
    sess_rows, prepared = [], []
    for eid, meta, raw in sessions:
        s = models.prepare_session(raw)
        row = {"subject": subject, "eid": eid, **meta, **models.session_descriptives(s)}
        row["included"] = (row["n_valid_trials"] >= MIN_VALID_TRIALS
                           and row["acc_high_contrast"] >= MIN_ACC_HIGH
                           and (s.pLeft != 0.5).sum() > 100)
        if row["included"]:
            for k in models.KERNELS:
                f = models.fit_alpha([s], k)
                row.update({f"{k}_{key}": v for key, v in f.items() if key != "kernel"})
            prepared.append((eid, s))
        sess_rows.append(row)

    subj = {"subject": subject, "lab": sessions[0][1]["lab"],
            "bwm_subject": sessions[0][1]["bwm_subject"],
            "n_sessions_total": len(sessions), "n_sessions_included": len(prepared)}
    curves = []
    if prepared:
        sl = [s for _, s in prepared]
        groups = {"all": sl}
        if len(sl) >= MIN_SESSIONS_FOR_HALVES:
            groups["h1"], groups["h2"] = sl[0::2], sl[1::2]
        for g, ss in groups.items():
            for k in models.KERNELS:
                f = models.fit_alpha(ss, k)
                subj.update({f"{g}_{k}_{key}": v for key, v in f.items() if key != "kernel"})
            curve, fit = models.switch_curve(ss)
            subj.update({f"{g}_{key}": v for key, v in fit.items()})
            d = pd.DataFrame([models.session_descriptives(s) for s in ss])
            subj.update({f"{g}_{c}": d[c].mean() for c in d.columns})
            if g == "all":
                curves.append(curve.assign(subject=subject))
    return pd.DataFrame(sess_rows), subj, (pd.concat(curves) if curves else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True,
                    help="parquet file(s) or glob(s), e.g. shard outputs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--max-subjects", type=int, default=None, help="for quick tests")
    args = ap.parse_args()

    files = sorted({f for pat in args.trials for f in glob.glob(pat)})
    T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    T = T.drop_duplicates(["eid", "trial"])
    print(f"{len(T)} trials, {T.eid.nunique()} sessions, {T.subject.nunique()} mice; "
          f"{n_cores()} cores")

    meta_cols = ["lab", "date", "number", "task", "bwm_subject"]
    order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(
        ["subject", "date", "number"])
    by_eid = dict(tuple(T.groupby("eid")))
    items = []
    for subject, g in order.groupby("subject", sort=True):
        items.append((subject, [(eid, by_eid[eid].iloc[0][meta_cols].to_dict(), by_eid[eid])
                                for eid in g.index]))
    items = shard(items, args.shard, args.n_shards)
    if args.max_subjects:
        items = items[: args.max_subjects]
    items.sort(key=lambda it: -len(it[1]))  # longest jobs first: better load balance

    res = pmap(fit_subject, items, n_jobs=args.n_jobs, desc="fitting mice")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    pd.concat([r[0] for r in res]).to_csv(out / f"session_fits{tag}.csv", index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(out / f"subject_fits{tag}.csv", index=False)
    curves = [r[2] for r in res if r[2] is not None]
    if curves:
        pd.concat(curves).to_csv(out / f"switch_curves{tag}.csv", index=False)
    print("saved to", out)


if __name__ == "__main__":
    main()
