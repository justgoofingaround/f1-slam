"""Paths and loading helpers for the onboard-clip dataset.

Two folders, both set with environment variables (the notebook sets them from its first cell):
  F1SLAM_ROOT  working folder. Everything the pipeline writes goes under it: data/frames, data/flow50, data/pix50,
               data/aud, data/emb, runs/, submissions/. Defaults to the repository folder.
  F1SLAM_DATA  the unpacked metadata: train.csv, train_telemetry.csv, sample_submission.csv, tracks/*.csv.
               Defaults to <F1SLAM_ROOT>/data/raw.
The scripts use paths relative to the working folder, so run them with F1SLAM_ROOT as the current directory.
F1SLAM_PROCS sets the number of worker processes and CPU threads (default: all cores).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("F1SLAM_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("F1SLAM_DATA", ROOT / "data" / "raw"))
NPROC = int(os.environ.get("F1SLAM_PROCS", os.cpu_count() or 4))
PATH_TIMES = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])  # fractions of clip duration


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train.csv")


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(DATA / "sample_submission.csv")


def load_telemetry() -> pd.DataFrame:
    """50 Hz telemetry for all train clips. Cached as parquet after the first read (~6.7M rows)."""
    pq = DATA / "train_telemetry.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = pd.read_csv(DATA / "train_telemetry.csv")
    df.to_parquet(pq)
    return df


def load_tel():
    """clip id -> (t_s, speed_mps, heading_deg) arrays, plus the train table. Used to train the speed models."""
    out = {}
    for cid, d in load_telemetry().groupby("clip_id", sort=False):
        out[cid] = (d.t_s.to_numpy(), d.speed_mps.to_numpy(), d.heading_deg.to_numpy())
    return out, load_train()


@lru_cache(maxsize=None)
def load_tracks() -> dict[str, pd.DataFrame]:
    """track id -> 1001-point racing line (fraction, x_m, y_m). Uses the in-file track column."""
    out = {}
    for p in sorted((DATA / "tracks").glob("*.csv")):
        df = pd.read_csv(p)
        out[df["track"].iloc[0]] = df
    return out


def track_length(track: str) -> float:
    xy = load_tracks()[track][["x_m", "y_m"]].to_numpy()
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def gt_path_points(tel_clip: pd.DataFrame) -> np.ndarray:
    """The six (x, y) points at 25..75% of clip duration, interpolated from one clip's telemetry."""
    t = tel_clip["t_s"].to_numpy()
    ts = PATH_TIMES * t[-1]
    return np.stack([np.interp(ts, t, tel_clip["x_m"]), np.interp(ts, t, tel_clip["y_m"])], axis=1)


def tar_index(split: str) -> dict[str, tuple[int, int]]:
    """clip id -> (byte offset, size) of its mp4 inside <split>.tar, from the index files extract_frames.py writes."""
    loc = {}
    for p in (ROOT / "data" / "frames" / split).glob("index_*.csv"):
        for line in open(p):
            c, _, off, size = line.strip().split(",")
            loc[c] = (int(off), int(size))
    return loc


def tar_path(split: str) -> Path:
    """Local copy of the dataset tar for a split: <F1SLAM_TARS>/<split>.tar."""
    d = os.environ.get("F1SLAM_TARS")
    if not d:
        raise SystemExit("set F1SLAM_TARS to the folder that holds train.tar and validation.tar")
    return Path(d) / f"{split}.tar"
