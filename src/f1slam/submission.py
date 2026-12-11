"""Write and check a Kaggle submission CSV."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_sample_submission, load_tracks
from .metric import PATH_COLS

COLS = ["clip_id", "track", "fraction_start", "fraction_end", *PATH_COLS]


def validate(sub: pd.DataFrame) -> None:
    ss = load_sample_submission()
    assert list(sub.columns) == COLS, f"columns must be {COLS}"
    assert len(sub) == len(ss) and set(sub.clip_id) == set(ss.clip_id), "clip ids must match sample_submission"
    bad = set(sub.track) - set(load_tracks())
    assert not bad, f"unknown track ids: {bad}"
    assert sub[COLS[2:]].notna().all().all() and np.isfinite(sub[COLS[2:]].to_numpy(float)).all()
    assert sub.fraction_start.between(0, 1).all() and sub.fraction_end.between(0, 1).all()


def write(sub: pd.DataFrame, path: str) -> None:
    sub = sub[COLS]
    validate(sub)
    sub.to_csv(path, index=False)
