"""Uninstructed movements around each trial, from IBL's processed video/wheel/lick data.

Per trial, in the pre-stimulus window used for decoding (-600..-100 ms from stimulus
onset): whisker-pad motion energy (left and right cameras, z-scored per session),
pupil diameter (z-scored), wheel displacement and peak speed, and lick count.
Only small processed files are downloaded (no raw video).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from .ibl_data import _s3_url

WINDOW = (-0.6, -0.1)
FILES = {"me_left": "leftCamera.ROIMotionEnergy.npy", "t_left": "_ibl_leftCamera.times.npy",
         "me_right": "rightCamera.ROIMotionEnergy.npy", "t_right": "_ibl_rightCamera.times.npy",
         "pupil": "_ibl_leftCamera.features.pqt", "wheel_pos": "_ibl_wheel.position.npy",
         "wheel_t": "_ibl_wheel.timestamps.npy", "licks": "licks.times.npy"}
FEATURES = ["me_left", "me_right", "pupil", "wheel_disp", "wheel_speed", "licks"]


def url_table(one, sessions: pd.DataFrame) -> dict:
    """{eid: {key: url}} for the files in FILES (default revision, else the latest)."""
    D = one._cache["datasets"].reset_index()
    D["eid"] = D.eid.astype(str)
    D = D[D.eid.isin(set(sessions.eid)) & D.exists.astype(bool)].copy()
    D["name"] = D.rel_path.str.split("/").str[-1]
    D = D[D.name.isin(set(FILES.values())) & D.rel_path.str.match(r"^alf/(#[^/]+#/)?[^/]+$")]
    D = D.sort_values(["eid", "name", "default_revision", "rel_path"]).groupby(["eid", "name"]).tail(1)
    D = D.merge(sessions[["eid", "lab", "subject", "date", "number"]], on="eid")
    inv = {v: k for k, v in FILES.items()}
    out = {}
    for r in D.itertuples():
        out.setdefault(r.eid, {})[inv[r.name]] = _s3_url(r)
    return out


def _get(http, url):
    r = http.get(url, timeout=300)
    r.raise_for_status()
    return r.content


def _window_mean(t, x, starts, ends):
    """Mean of samples x(t) inside [start, end) for each window (cumulative sums)."""
    cs = np.r_[0, np.cumsum(np.nan_to_num(x))]
    cn = np.r_[0, np.cumsum(np.isfinite(x))]
    i0, i1 = np.searchsorted(t, starts), np.searchsorted(t, ends)
    n = cn[i1] - cn[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[i1] - cs[i0]) / n, np.nan)


def extract_session(urls: dict, trials: pd.DataFrame, http) -> pd.DataFrame:
    tr = trials.sort_values("trial")
    stim = tr.stimOn_times.to_numpy(float)
    starts, ends = stim + WINDOW[0], stim + WINDOW[1]
    out = pd.DataFrame({"eid": tr.eid.to_numpy(), "trial": tr.trial.to_numpy()})
    for side in ("left", "right"):
        if f"me_{side}" in urls and f"t_{side}" in urls:
            me = np.load(io.BytesIO(_get(http, urls[f"me_{side}"]))).astype(float)
            t = np.load(io.BytesIO(_get(http, urls[f"t_{side}"]))).astype(float)
            n = min(len(me), len(t))
            me = (me[:n] - np.nanmean(me[:n])) / (np.nanstd(me[:n]) + 1e-9)
            out[f"me_{side}"] = _window_mean(t[:n], me, starts, ends)
            if side == "left" and "pupil" in urls:
                f = pd.read_parquet(io.BytesIO(_get(http, urls["pupil"])))
                col = "pupilDiameter_smooth" if "pupilDiameter_smooth" in f else f.columns[0]
                pu = f[col].to_numpy(float)[:n]
                pu = (pu - np.nanmean(pu)) / (np.nanstd(pu) + 1e-9)
                out["pupil"] = _window_mean(t[:n], pu, starts, ends)
    if "wheel_pos" in urls and "wheel_t" in urls:
        pos = np.load(io.BytesIO(_get(http, urls["wheel_pos"]))).astype(float)
        t = np.load(io.BytesIO(_get(http, urls["wheel_t"]))).astype(float)
        dpos = np.abs(np.diff(pos, prepend=pos[0]))
        cs = np.r_[0, np.cumsum(dpos)]
        i0, i1 = np.searchsorted(t, starts), np.searchsorted(t, ends)
        out["wheel_disp"] = cs[i1] - cs[i0]
        dt = np.diff(t, prepend=t[0])
        speed = np.where(dt > 0, dpos / np.maximum(dt, 1e-3), 0)
        out["wheel_speed"] = [speed[a:b].max() if b > a else 0.0 for a, b in zip(i0, i1)]
    if "licks" in urls:
        lk = np.sort(np.load(io.BytesIO(_get(http, urls["licks"]))).astype(float))
        out["licks"] = np.searchsorted(lk, ends) - np.searchsorted(lk, starts)
    return out
