"""Step 10 (revision): autism-model lines vs same-lab controls, separating amount of
data from training experience (reviewer point 5).

For each mouse of the autism project (3 mutant lines + same-lab C57BL/6J controls),
models are fitted on 4-session windows that equalise the amount of data:
  first4  the first 4 good biased sessions      (matched early experience)
  mid4    good biased sessions 5-8              (matched later experience)
  last4   the last 4 good sessions               (matched data, unmatched experience)
  rand4   4 random good sessions                 (matched data, random experience)
Training experience = number of sessions of ANY task (incl. training) before a session,
taken from the IBL session table.

Per window and line: Hedges' g vs controls with bootstrap 95% CI, permutation p,
and a cross-validated classifier AUC (mutants vs controls) with bootstrap CI and
permutation p. Model-free measures (bias shift at 0% contrast, switch speed) are
included as analogues of the measures of Noel et al. 2025 (not their exact metric).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorspeed.parallel import pmap  # noqa: E402  (sets thread env first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from priorspeed import hybrid, ibl_data, models  # noqa: E402

LINES = ["Fmr1", "Cntnap2", "Shank3"]
MODELS = ("action", "bayes", "win+lose", "bayes+action")
FEATURES = ["action:w_a", "action:alpha_a", "bayes:w_b", "bayes:h", "win+lose:w_r", "win+lose:alpha_r",
            "bias_shift_zero", "switch_tau"]
LOG = {"action:alpha_a", "bayes:h", "win+lose:alpha_r", "switch_tau"}
WINDOWS = ("first4", "mid4", "last4", "rand4")
RNG = np.random.default_rng(0)


def experience_index(one, subjects):
    S = one._cache["sessions"].reset_index()
    S = S[S.subject.isin(subjects)].copy()
    S["date"] = pd.to_datetime(S["date"])
    S = S.sort_values(["subject", "date", "number"])
    S["experience"] = S.groupby("subject").cumcount()
    return S.set_index(S["id"].astype(str)).experience


def job(item):
    subject, sessions = item  # list of (eid, experience, raw), date order
    good = []
    for eid, exp, raw in sessions:
        s = models.prepare_session(raw)
        d = models.session_descriptives(s)
        if d["n_valid_trials"] >= 300 and d["acc_high_contrast"] >= 0.8 and (s.pLeft != 0.5).sum() > 100:
            good.append((exp, s, d))
    if len(good) < 4:
        return []
    # NOTE: Python's string hash is salted per process (unless PYTHONHASHSEED is set), so the
    # 'rand4' draw of the reported run cannot be reproduced exactly. Kept unchanged so that the
    # code matches the committed results; use zlib.crc32(subject.encode()) in new analyses.
    rng = np.random.default_rng(abs(hash(subject)) % 2 ** 32)
    win = {"first4": good[:4], "mid4": good[4:8] if len(good) >= 8 else None, "last4": good[-4:],
           "rand4": [good[i] for i in sorted(rng.choice(len(good), 4, replace=False))]}
    rows = []
    for name, g in win.items():
        if g is None:
            continue
        sess = [x[1] for x in g]
        m = hybrid.Mouse(sess)
        row = {"subject": subject, "window": name, "experience_mean": float(np.mean([x[0] for x in g])),
               "bias_shift_zero": float(np.nanmean([x[2]["bias_shift_zero"] for x in g]))}
        for model in MODELS:
            f = hybrid.fit_model(m, model, m.fit_rows)
            for k, v in f.items():
                if k in ("alpha_a", "alpha_r", "h", "w_a", "w_b", "w_r", "alpha_e", "w_e"):
                    row[f"{model}:{k}"] = v
        _, fit = models.switch_curve(sess)
        row["switch_tau"] = fit["tau_mf"]
        rows.append(row)
    return rows


def hedges_g(a, b):
    a, b = np.asarray(a), np.asarray(b)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    j = 1 - 3 / (4 * (len(a) + len(b)) - 9)
    return j * (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def compare(a, b, n_boot=2000, n_perm=5000):
    a, b = np.asarray(a.dropna()), np.asarray(b.dropna())
    if len(a) < 3 or len(b) < 3:
        return {"n": [len(a), len(b)]}
    g = hedges_g(a, b)
    bs = [hedges_g(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(n_boot)]
    pool = np.r_[a, b]
    null = []
    for _ in range(n_perm):
        p = RNG.permutation(pool)
        null.append(hedges_g(p[:len(a)], p[len(a):]))
    return {"n": [len(a), len(b)], "g": round(float(g), 2),
            "ci": [round(float(x), 2) for x in np.nanpercentile(bs, [2.5, 97.5])],
            "p_perm": float((np.sum(np.abs(null) >= abs(g)) + 1) / (n_perm + 1))}


def auc_test(X, y, n_boot=1000, n_perm=1000):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
    s = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    auc = roc_auc_score(y, s)
    idx = np.arange(len(y))
    bs = []
    for _ in range(n_boot):
        i = RNG.choice(idx, len(idx))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], s[i]))
    null = [roc_auc_score(RNG.permutation(y), s) for _ in range(n_perm)]
    return {"auc": round(float(auc), 3), "ci": [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
            "p_perm": float((np.sum(np.array(null) >= auc) + 1) / (n_perm + 1)), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    grp = meta.group.where(meta.group != "asd_model", meta.asd_line)
    mice = set(grp[grp.isin(LINES + ["asd_project_wt"])].index)

    files = sorted({f for pat in args.trials for f in glob.glob(pat)})
    T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["eid", "trial"])
    T = T[T.subject.isin(mice)]
    one = ibl_data.connect(cache_dir=args.cache_dir)
    exp = experience_index(one, mice)
    order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(["subject", "date", "number"])
    by_eid = dict(tuple(T.groupby("eid")))
    items = [(s, [(e, int(exp.get(e, -1)), by_eid[e]) for e in g.index]) for s, g in order.groupby("subject")]
    res = pmap(job, items, desc="genotype windows")
    D = pd.DataFrame([r for x in res for r in x])
    D["group"] = D.subject.map(grp)
    for f in LOG:
        if f in D:
            D[f] = np.log10(D[f])
    D.to_csv(out / "genotype_windows.csv", index=False)

    R = {"n_mice": D.groupby("group").subject.nunique().to_dict(),
         "experience_by_window_group": D.groupby(["window", "group"]).experience_mean.median().round(1)
         .unstack().to_dict()}
    rows = []
    for w in WINDOWS:
        dw = D[D.window == w]
        ctrl = dw[dw.group == "asd_project_wt"]
        for line in LINES + ["all_mutants"]:
            mut = dw[dw.group.isin(LINES)] if line == "all_mutants" else dw[dw.group == line]
            for f in FEATURES:
                rows.append({"window": w, "line": line, "feature": f, **compare(mut[f], ctrl[f])})
        X = dw[dw.group.isin(LINES + ["asd_project_wt"])].dropna(subset=FEATURES)
        if len(X) > 10:
            R[f"auc_{w}"] = auc_test(X[FEATURES].to_numpy(), (X.group != "asd_project_wt").astype(int).to_numpy())
    C = pd.DataFrame(rows)
    # Benjamini-Hochberg over all tests (windows x lines x features)
    p = C.p_perm.to_numpy(float)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    q = np.empty(ok.sum())
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[ok][i] * ok.sum() / rank)
        q[i] = prev
    C.loc[ok, "q_fdr"] = q
    C.to_csv(out / "genotype_effects.csv", index=False)
    R["n_tests"] = int(ok.sum())
    R["effects_p_perm_lt_0.05"] = C[C.p_perm < 0.05][["window", "line", "feature", "g", "ci", "p_perm", "q_fdr"]] \
        .round(4).to_dict(orient="records")
    R["effects_q_lt_0.05"] = C[C.q_fdr < 0.05][["window", "line", "feature", "g", "ci", "q_fdr"]] \
        .to_dict(orient="records")
    (out / "summary_genotype.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_genotype.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
