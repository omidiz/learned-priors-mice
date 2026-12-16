"""Brain-wide-map spike data: probe listing and per-trial spike-count extraction.

For every probe insertion of the IBL brain-wide map, only the few files needed are
downloaded straight from the public S3 bucket (no Alyx queries, so no rate
limits), spike counts of the good units are computed in trial-aligned windows,
and the raw files are discarded. Output per probe (a few hundred kB):

  <eid>_<probe>.npz            counts_<window> (units x trials, uint16), trial, cluster_id
  <eid>_<probe>_units.parquet  one row per good unit: region (Beryl atlas), depth, rate
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .ibl_data import _s3_url

SORTER_RE = re.compile(r"^alf/(probe\d\d[a-z]?)/(pykilosort|iblsorter)/(#[^/]+#/)?([^/]+)$")
FILES = ["spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.pqt", "clusters.channels.npy",
         "clusters.depths.npy", "channels.brainLocationIds_ccf_2017.npy"]
REQUIRED = FILES[:3]
# windows (s) relative to stimulus onset; "pre" is the prior window (Findling et al. 2025)
WINDOWS = {"pre": (-0.6, -0.1), "post": (0.0, 0.2)}


def list_probes(one, sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, probe): S3 URL of each needed file and the download size."""
    D = one._cache["datasets"].reset_index()
    D["eid"] = D.eid.astype(str)
    D = D[D.eid.isin(set(sessions.eid.astype(str))) & D.exists.astype(bool)]
    m = D.rel_path.str.extract(SORTER_RE)
    m.columns = ["probe", "sorter", "rev", "name"]
    D = pd.concat([D, m], axis=1).dropna(subset=["probe", "name"])
    D = D[D.name.isin(FILES)].copy()
    D["rev"] = D.rev.fillna("")
    D = D.merge(sessions.assign(eid=sessions.eid.astype(str))[["eid", "lab", "subject", "date", "number"]],
                on="eid")
    rows = []
    for (eid, probe), g in D.groupby(["eid", "probe"]):
        st = g[g.name == "spikes.times.npy"]
        if st.empty:
            continue
        # revision of the spike sorting: the default one, else the latest
        st = st.sort_values(["default_revision", "rev"])
        rev, sorter = st.rev.iloc[-1], st.sorter.iloc[-1]
        row = {"eid": eid, "probe": probe, "sorter": sorter, "revision": rev,
               "subject": g.subject.iloc[0], "lab": g.lab.iloc[0], "size_mb": 0.0}
        for f in FILES:
            c = g[(g.name == f) & (g.sorter == sorter)]
            c = c[c.rev == rev] if (c.rev == rev).any() else c.sort_values(["default_revision", "rev"]).tail(1)
            row[f] = _s3_url(c.iloc[-1]) if len(c) else None
            row["size_mb"] += float(c.file_size.iloc[-1]) / 1e6 if len(c) else 0.0
        rows.append(row)
    P = pd.DataFrame(rows)
    return P[P[REQUIRED].notna().all(axis=1)].reset_index(drop=True)


def _get(http, url):
    r = http.get(url, timeout=300)
    r.raise_for_status()
    return r.content


def extract_probe(row: dict, trials: pd.DataFrame, http, regions) -> tuple[pd.DataFrame, dict]:
    """Download one probe and return (units table, {name: array}) for its good units."""
    times = np.load(io.BytesIO(_get(http, row["spikes.times.npy"])))
    clus = np.load(io.BytesIO(_get(http, row["spikes.clusters.npy"])))
    met = pd.read_parquet(io.BytesIO(_get(http, row["clusters.metrics.pqt"])))
    n_clu = len(met)
    cid = met["cluster_id"].to_numpy() if "cluster_id" in met else np.arange(n_clu)
    good = cid[met["label"].to_numpy() == 1] if "label" in met else cid

    ch = np.load(io.BytesIO(_get(http, row["clusters.channels.npy"]))) if row.get("clusters.channels.npy") else None
    dep = np.load(io.BytesIO(_get(http, row["clusters.depths.npy"]))) if row.get("clusters.depths.npy") else None
    loc = (np.load(io.BytesIO(_get(http, row["channels.brainLocationIds_ccf_2017.npy"])))
           if row.get("channels.brainLocationIds_ccf_2017.npy") else None)

    units = pd.DataFrame({"eid": row["eid"], "probe": row["probe"], "cluster_id": good})
    units["depth"] = dep[good] if dep is not None and len(dep) > good.max(initial=0) else np.nan
    if (ch is not None and loc is not None and len(good) and len(ch) > good.max()
            and len(loc) > ch[good].max()):
        ids = loc[ch[good]]
        units["atlas_id"] = ids
        units["region"] = regions.id2acronym(ids, mapping="Beryl")
    else:
        units["atlas_id"], units["region"] = -1, "unknown"

    # keep only spikes of good units; map cluster id -> row
    keep = np.isin(clus, good)
    t, c = times[keep], clus[keep]
    del times, clus, keep
    lut = np.full(int(max(good.max(initial=0), c.max(initial=0))) + 1, -1)
    lut[good] = np.arange(len(good))
    u = lut[c]
    span = (t[-1] - t[0]) if len(t) > 1 else np.nan
    units["firing_rate"] = np.bincount(u, minlength=len(good)) / span if len(good) else []

    tr = trials.sort_values("trial")
    stim = tr.stimOn_times.to_numpy(float)
    ok = np.isfinite(stim)
    out = {"trial": tr.trial.to_numpy()[ok], "cluster_id": good}
    s = stim[ok]
    order = np.argsort(s)
    for name, (a, b) in WINDOWS.items():
        starts, ends = s[order] + a, s[order] + b
        k = np.searchsorted(starts, t, side="right") - 1
        inw = (k >= 0) & (t < ends[np.clip(k, 0, None)])
        flat = u[inw] * len(s) + order[k[inw]]
        counts = np.bincount(flat, minlength=len(good) * len(s)).reshape(len(good), len(s))
        out[f"counts_{name}"] = counts.astype(np.uint16)
    units["n_trials"] = len(s)
    return units, out
