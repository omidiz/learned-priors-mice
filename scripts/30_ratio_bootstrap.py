"""Bootstrap CI for the difference between the noise-ceiling-corrected reliabilities of
prior weight and update rate (wild-type mice, all sessions).

For each model, mice are resampled with replacement; in each resample the observed
split-half Spearman-Brown reliability and the noise ceiling (mean over simulation reps)
are recomputed for the weight and the rate, and the difference of the two ratios
(observed / ceiling) is stored.

    python scripts/30_ratio_bootstrap.py --n-boot 2000 --out results/step09/summary
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s15", ROOT / "scripts/15_summarize_revision.py")
s15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s15)

PAIRS = {"win+lose": ("w_r", "alpha_r"), "action": ("w_a", "alpha_a"), "bayes": ("w_b", "h")}


def sb(h):
    if len(h) < 10:
        return np.nan
    r = stats.spearmanr(h.h1, h.h2)[0]
    return 2 * r / (1 + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step09/summary")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "results/step03/mouse_meta.csv").set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    rev = s15.read_all([str(ROOT / "results/step09/all")], "revision_fits")
    rev = rev[rev.subject.isin(wt)]
    F = s15.read_all([str(ROOT / "results/step02"), str(ROOT / "results/step03/winlose")], "model_fits")
    F = F.drop_duplicates(["subject", "subset", "model"])
    F = F[F.subject.isin(set(rev.subject))]
    ceil = rev[rev.kind == "ceiling"]
    rng = np.random.default_rng(args.seed)
    out = {}
    for model, (w, a) in PAIRS.items():
        obs = {c: s15.halves(F, model, c) for c in (w, a)}
        sim = {c: [s15.halves(g, model, c) for _, g in ceil.groupby("rep")] for c in (w, a)}
        mice = sorted(set(obs[w].index) & set(obs[a].index))

        def ratio(c, idx):
            o = sb(obs[c].reindex(idx).dropna())
            ce = np.nanmean([sb(s.reindex(idx).dropna()) for s in sim[c]])
            return o / ce

        idx0 = pd.Index(mice)
        d0 = ratio(w, idx0) - ratio(a, idx0)
        boots = []
        for _ in range(args.n_boot):
            idx = pd.Index(rng.choice(mice, len(mice), replace=True))
            boots.append(ratio(w, idx) - ratio(a, idx))
        boots = np.array(boots)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
        out[model] = {"weight": w, "rate": a, "n": len(mice), "diff": round(float(d0), 3),
                      "ci": [round(float(lo), 3), round(float(hi), 3)], "p_two_sided": round(float(p), 3)}
        print(model, out[model])
    od = ROOT / args.out
    od.mkdir(parents=True, exist_ok=True)
    (od / "weight_rate_ratio_bootstrap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
