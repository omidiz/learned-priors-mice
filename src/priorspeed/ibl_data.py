"""Access to IBL behavioural data through the ONE API (public OpenAlyx server)."""
from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

BASE_URL = "https://openalyx.internationalbrainlab.org"
BWM_PROJECT = "ibl_neuropixel_brainwide_01"
# Tasks with the 0.2/0.8 block prior. Opto and fibre-photometry variants are excluded.
PRIOR_TASKS = r"biasedChoiceWorld|ephysChoiceWorld"
EXCLUDE_TASKS = r"opto|FP"
TRIAL_COLS = [
    "contrastLeft", "contrastRight", "choice", "feedbackType", "probabilityLeft",
    "stimOn_times", "firstMovement_times", "response_times", "feedback_times",
]


def connect(cache_dir: str | os.PathLike | None = None):
    """Connect to OpenAlyx.

    Credentials, in order of preference, from environment variables (on Kaggle:
    Add-ons -> Secrets):
      IBL_TOKEN            REST API token from https://openalyx.internationalbrainlab.org/me
      IBL_USER + IBL_PASS  username and password
    Without them the shared public account is used, which IBL says will be retired.
    """
    from one.api import ONE

    cache = str(cache_dir) if cache_dir else None
    token = os.environ.get("IBL_TOKEN")
    if token:
        one = ONE(base_url=BASE_URL, token=token, silent=True, cache_dir=cache)
    else:
        user = os.environ.get("IBL_USER", "intbrainlab")
        pwd = os.environ.get("IBL_PASS", "international")
        one = ONE(base_url=BASE_URL, username=user, password=pwd, silent=True, cache_dir=cache)
    one.load_cache()  # the cache tables are loaded lazily otherwise
    return one


def list_prior_sessions(one) -> pd.DataFrame:
    """All public sessions of tasks with block priors, one row per session."""
    S = one._cache["sessions"].reset_index()
    tp = S["task_protocol"].astype(str)
    keep = tp.str.contains(PRIOR_TASKS) & ~tp.str.contains(EXCLUDE_TASKS, case=False)
    S = S[keep].copy()
    S["task"] = np.where(S.task_protocol.str.contains("ephys"), "ephys", "biased")
    proj = one._cache["sessions"]["projects"].astype(str)
    tp_all = one._cache["sessions"]["task_protocol"].astype(str)
    bwm_subjects = set(one._cache["sessions"].loc[
        proj.str.contains(BWM_PROJECT) & tp_all.str.contains("ephysChoiceWorld"), "subject"])
    S["bwm_subject"] = S.subject.isin(bwm_subjects)
    S = S.rename(columns={"id": "eid"})
    S["eid"] = S["eid"].astype(str)
    S["date"] = pd.to_datetime(S["date"])
    return S.sort_values(["subject", "date", "number"]).reset_index(drop=True)


S3_URL = "https://ibl-brain-wide-map-public.s3.amazonaws.com/data"


def _s3_url(r) -> str:
    stem, ext = r.rel_path.rsplit(".", 1)
    d = pd.Timestamp(r.date).strftime("%Y-%m-%d")
    path = f"{r.lab}/Subjects/{r.subject}/{d}/{int(r.number):03d}/{stem}.{r.id}.{ext}"
    return f"{S3_URL}/{quote(path)}"  # revision folders contain '#', which must be encoded


def trials_urls(one, sessions: pd.DataFrame) -> dict:
    """Direct public-S3 URLs of each session's trials data.

    Returns {eid: url of the trials table} or, for older sessions without a table,
    {eid: {attribute: url of _ibl_trials.<attribute>.npy}}. Files on the public
    IBL bucket carry the dataset UUID before the extension. If a dataset has
    several revisions, the default one (else the latest) is used.
    """
    D = one._cache["datasets"].reset_index()
    D = D[D.exists.astype(bool) & D.rel_path.str.startswith("alf/")].copy()
    D["eid"] = D.eid.astype(str)
    D["name"] = D.rel_path.str.replace(r"^alf/(#[^/]+#/)?", "", regex=True)
    D = D[D.name.str.match(r"^_ibl_trials\.")]
    # prefer the default revision, else the latest revision folder (alf/#YYYY-MM-DD#/), else the original
    D["has_rev"] = D.rel_path.str.contains("#")
    D = D.sort_values(["eid", "name", "default_revision", "has_rev", "rel_path"]).groupby(["eid", "name"]).tail(1)
    S = sessions.assign(eid=sessions.eid.astype(str))[["eid", "lab", "subject", "date", "number"]]
    D = D.merge(S, on="eid")
    D["url"] = [_s3_url(r) for r in D.itertuples()]
    out = {}
    for eid, g in D.groupby("eid"):
        tab = g[g.name == "_ibl_trials.table.pqt"]
        if len(tab):
            out[eid] = tab.url.iloc[0]
        else:
            attrs = {n.split(".")[1]: u for n, u in zip(g.name, g.url) if n.endswith(".npy")}
            if {"choice", "contrastLeft", "contrastRight", "probabilityLeft", "feedbackType"} <= set(attrs):
                out[eid] = {a: u for a, u in attrs.items() if a in TRIAL_COLS}
    return out


def _fetch(http, src, eid: str) -> pd.DataFrame:
    if isinstance(src, str):  # one parquet table
        r = http.get(src, timeout=60)
        r.raise_for_status()
        t = pd.read_parquet(io.BytesIO(r.content))
        df = t[[c for c in TRIAL_COLS if c in t]].reset_index(drop=True)
    else:  # one .npy file per attribute
        cols = {}
        for a, u in src.items():
            r = http.get(u, timeout=60)
            r.raise_for_status()
            cols[a] = np.load(io.BytesIO(r.content)).ravel()
        n = len(cols["choice"])
        df = pd.DataFrame({a: v for a, v in cols.items() if len(v) == n})
    df.insert(0, "trial", np.arange(len(df)))
    df.insert(0, "eid", eid)
    return df


def _load_via_one(one, eid: str) -> pd.DataFrame:
    t = one.load_object(eid, "trials", collection="alf")
    df = pd.DataFrame({c: np.asarray(t[c]) for c in TRIAL_COLS if c in t})
    df.insert(0, "trial", np.arange(len(df)))
    df.insert(0, "eid", eid)
    return df


def download_trials(one, sessions: pd.DataFrame, out_dir: str | os.PathLike,
                    workers: int = 32, retries: int = 4) -> pd.DataFrame:
    """Download each session's trials table to out_dir/<eid>.parquet.

    Uses direct HTTPS from the public S3 bucket (fast, many threads); sessions
    without a single trials table fall back to the slower ONE API. Already
    downloaded sessions are skipped, so re-running resumes after an interruption.
    """
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    urls = trials_urls(one, sessions)
    http = requests.Session()
    http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))

    def job(eid):
        f = out_dir / f"{eid}.parquet"
        if f.exists():
            return eid, "cached", None
        err = None
        # sessions without trials files on S3 get one slow ONE attempt only
        for k in range(retries if eid in urls else 1):
            try:
                df = _fetch(http, urls[eid], eid) if eid in urls else _load_via_one(one, eid)
                df.to_parquet(f)
                return eid, "ok" if eid in urls else "ok_one", None
            except Exception as e:  # noqa: BLE001 - log and continue
                err = f"{type(e).__name__}: {e}"
                time.sleep(2 ** k)
        return eid, "failed", err

    log = []
    eids = sessions["eid"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, e) for e in eids]
        for i, fu in enumerate(as_completed(futs), 1):
            log.append(fu.result())
            if i % 500 == 0 or i == len(eids):
                n_fail = sum(r[1] == "failed" for r in log)
                print(f"{i}/{len(eids)} sessions done ({n_fail} failed)", flush=True)
    return pd.DataFrame(log, columns=["eid", "status", "error"])


def combine_trials(sessions: pd.DataFrame, trials_dir: str | os.PathLike) -> pd.DataFrame:
    """Concatenate per-session files and attach session metadata."""
    trials_dir = Path(trials_dir)
    parts = [pd.read_parquet(trials_dir / f"{e}.parquet")
             for e in sessions.eid if (trials_dir / f"{e}.parquet").exists()]
    T = pd.concat(parts, ignore_index=True)
    meta = sessions[["eid", "subject", "lab", "date", "number", "task", "bwm_subject"]]
    return T.merge(meta, on="eid", how="left")
