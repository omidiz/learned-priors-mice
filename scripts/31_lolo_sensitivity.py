"""Leave-one-laboratory-out check of the prior-weight vs sensory-sensitivity relation.

Recomputes, from committed results only, the Spearman correlation between the win+lose prior
weight w_r and logit sensory sensitivity (raw, partial for lapse and unbiased-trial
perseveration, and cross-split), first on all wild-type mice and then with each laboratory
left out in turn. The same is done for sensitivity measured on unbiased trials only.

    python scripts/31_lolo_sensitivity.py --out results/step14/sensitivity_logit
"""
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s26", ROOT / "scripts/26_sensitivity_logit.py")
s26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s26)
spear, partial = s26.spear, s26.partial


def relations(A, H1, H2, W, k):
    c1, c2 = spear(H1[k], W["h2"]), spear(H2[k], W["h1"])
    return {"n": int(A[[k, "w_r"]].dropna().shape[0]),
            "raw": spear(A.w_r, A[k]).get("rho"),
            "partial": partial(A.w_r, A[k], [A.lapse, A.pers]).get("rho"),
            "cross_split": round((c1["rho"] + c2["rho"]) / 2, 3) if "rho" in c1 and "rho" in c2 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default=str(ROOT / "results/step14/sensitivity_logit/sensitivity_logit_measures.csv"))
    ap.add_argument("--fits", default=str(ROOT / "results/step03/winlose/model_fits.csv"))
    ap.add_argument("--revision", default=str(ROOT / "results/step09/all/revision_fits.csv"))
    ap.add_argument("--meta", default=str(ROOT / "results/step03/mouse_meta.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.meta).set_index("subject")
    wt = meta[meta.group == "wt"]
    D = pd.read_csv(args.measures)
    D = D[D.subject.isin(wt.index)]
    F = pd.read_csv(args.fits)
    W = F[(F.model == "win+lose") & F.subject.isin(wt.index)].pivot_table(index="subject", columns="subset",
                                                                          values="w_r")
    rev = pd.read_csv(args.revision)
    pers = rev[(rev.kind == "unbiased") & (rev.subset == "all")].set_index("subject").w_a.rename("pers")
    A = D[D.subset == "all"].set_index("subject").join(W["all"].rename("w_r")).join(pers)
    H1 = D[D.subset == "h1"].set_index("subject")
    H2 = D[D.subset == "h2"].set_index("subject")

    R = {}
    for k in ("s_logit", "s_unbiased"):
        full = relations(A, H1, H2, W, k)
        lolo = {}
        for lab in sorted(wt.lab.unique()):
            keep = wt.index[wt.lab != lab]
            sub = relations(A[A.index.isin(keep)], H1[H1.index.isin(keep)], H2[H2.index.isin(keep)],
                            W[W.index.isin(keep)], k)
            lolo[lab] = sub
        rng = {c: [min(v[c] for v in lolo.values() if v[c] is not None),
                   max(v[c] for v in lolo.values() if v[c] is not None)] for c in ("raw", "partial", "cross_split")}
        R[k] = {"all_labs": full, "leave_one_lab_out_range": rng, "leave_one_lab_out": lolo}
    (out / "lolo_sensitivity.json").write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(k, "all:", v["all_labs"], "LOLO range:", v["leave_one_lab_out_range"])


if __name__ == "__main__":
    main()
