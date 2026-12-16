"""Step 03: subject metadata (line, strain, sex, birth date, projects) and group labels.

IBL's public database leaves `genotype` empty for these mice, but the `line`
field identifies the autism-model lines used by Noel et al. (Nat Neurosci 2025):
  Fmr1     line contains "Fmr1"
  Cntnap2  line "CSP" or contains "Cntnap2"
  Shank3   line contains "SHANK3"/"Shank3"
Groups:
  asd_model        one of the three lines (mutants; littermate status unknown)
  asd_project_wt   C57BL/6J mice of the autism project (that study's controls)
  asd_project_unk  autism-project mice with no line recorded (excluded from WT)
  wt               all other mice (brain-wide map and other IBL projects)

Example:
    python scripts/06_subject_metadata.py --sessions /kaggle/working/data/sessions.csv \
        --out /kaggle/working/results/mouse_meta.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorspeed import ibl_data  # noqa: E402

ASD_PROJECT = "angelaki_mouseASD"


def line_group(line: str) -> str | None:
    line = str(line or "")
    if "Fmr1" in line:
        return "Fmr1"
    if line == "CSP" or "Cntnap2" in line:
        return "Cntnap2"
    if "SHANK3" in line.upper():
        return "Shank3"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True, help="sessions.csv from 01_download_trials.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    S = pd.read_csv(args.sessions)
    subjects = set(S.subject)
    one = ibl_data.connect()
    rows = []
    for lab in sorted(S.lab.unique()):  # one REST query per lab
        for r in one.alyx.rest("subjects", "list", lab=lab):
            if r["nickname"] in subjects:
                rows.append({k: r.get(k) for k in ("nickname", "lab", "sex", "birth_date", "strain",
                                                   "line", "source", "projects")})
    M = pd.DataFrame(rows).rename(columns={"nickname": "subject"}).drop_duplicates("subject")
    missing = subjects - set(M.subject)
    for s in sorted(missing):  # fall back to one query per subject
        try:
            r = one.alyx.rest("subjects", "read", id=s)
            M.loc[len(M)] = [s] + [r.get(k) for k in ("lab", "sex", "birth_date", "strain", "line",
                                                      "source", "projects")]
        except Exception as e:  # noqa: BLE001
            print("no metadata for", s, type(e).__name__)

    sess_proj = S.groupby("subject").projects.agg(lambda x: "|".join(sorted(set(map(str, x)))))
    M["session_projects"] = M.subject.map(sess_proj)
    in_asd = M.session_projects.str.contains(ASD_PROJECT, na=False) | \
        M.projects.astype(str).str.contains(ASD_PROJECT)
    M["asd_line"] = M.line.map(line_group)
    M["group"] = "wt"
    M.loc[in_asd & M.asd_line.isna() & M.line.astype(str).str.contains("C57BL/6J"), "group"] = "asd_project_wt"
    M.loc[in_asd & M.asd_line.isna() & ~M.line.astype(str).str.contains("C57BL/6J"), "group"] = "asd_project_unk"
    M.loc[M.asd_line.notna(), "group"] = "asd_model"
    first = S.groupby("subject").date.min()
    M["age_weeks_at_first_session"] = ((pd.to_datetime(M.subject.map(first)) -
                                        pd.to_datetime(M.birth_date)).dt.days / 7).round(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    M.to_csv(args.out, index=False)
    print(M.group.value_counts().to_string())
    print(M[M.group == "asd_model"].asd_line.value_counts().to_string())
    print("sex:", M.sex.value_counts().to_dict())


if __name__ == "__main__":
    main()
