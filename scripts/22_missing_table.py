"""Step 13: which sessions are missing from the public data, and are they systematic?

    python scripts/22_missing_table.py --sessions data/sessions.csv --log data/download_log_shard0.csv \
        --meta results/step03/mouse_meta.csv --out results/step13
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(args.sessions)
    L = pd.concat([pd.read_csv(f) for f in args.log]).drop_duplicates("eid", keep="last")
    S = S.merge(L[["eid", "status", "error"]], on="eid", how="left")
    S["missing"] = S.status.eq("failed")
    S["reason"] = "available"
    S.loc[S.missing & S.error.str.contains("404", na=False), "reason"] = "not on public S3 (404)"
    S.loc[S.missing & S.error.str.contains("ALFObjectNotFound", na=False), "reason"] = "no trials data"
    meta = pd.read_csv(args.meta).set_index("subject")
    S["group"] = S.subject.map(meta.group)
    by_lab = S.groupby("lab").agg(sessions=("eid", "size"), missing=("missing", "sum"),
                                  mice=("subject", "nunique"))
    by_lab["mice_with_missing"] = S[S.missing].groupby("lab").subject.nunique()
    by_lab = by_lab.fillna(0).astype(int)
    by_lab["frac_missing"] = (by_lab.missing / by_lab.sessions).round(3)
    by_lab.to_csv(out / "missing_by_lab.csv")
    proj = S[S.missing].projects.astype(str).value_counts()
    print(by_lab.sort_values("missing", ascending=False).to_string())
    print("\nreasons:", S[S.missing].reason.value_counts().to_dict())
    print("projects of missing sessions:", proj.head(8).to_dict())
    print("groups of mice with missing sessions:", S[S.missing].drop_duplicates("subject").group.value_counts().to_dict())
    print("BWM ephys sessions missing:", int((S.missing & S.task.eq("ephys") & S.bwm_subject).sum()))


if __name__ == "__main__":
    main()
