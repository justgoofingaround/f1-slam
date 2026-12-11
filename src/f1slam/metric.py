"""The competition metric, as described in its scoring rules.

Clip score  S = track_ok * (0.10 + 0.25*s_start + 0.15*s_span + 0.50*s_path)
  e_start = L*|start_pred - start_true|                       s_start = max(0, 1 - e_start/100)
  e_span  = L*|(end-start)_pred - (end-start)_true|           s_span  = max(0, 1 - e_span/60)
  e_path  = RMSE after best rotation+uniform scale+translation / true path length (floored at 5 m)
                                                              s_path  = max(0, 1 - e_path/0.20)
L = length of the TRUE track's map. Leaderboard = mean over tracks of the per-track mean clip score.
Assumption: "true path length" = polyline length of the six true points (25%..75% of the clip).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import gt_path_points, load_telemetry, load_train, track_length

PATH_COLS = [f"{a}{i}" for i in range(1, 7) for a in ("x", "y")]


def procrustes_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    """RMSE (gt units) after the best similarity transform maps pred onto gt. No reflections."""
    p = pred - pred.mean(0)
    g = gt - gt.mean(0)
    if np.allclose(p, 0):
        return float(np.sqrt((g ** 2).sum(1).mean()))
    u, s, vt = np.linalg.svd(p.T @ g)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    u[:, -1] *= d
    r = u @ vt
    scale = s.sum() / (p ** 2).sum()
    aligned = scale * p @ r
    return float(np.sqrt(((aligned - g) ** 2).sum(1).mean()))


def clip_scores(pred: pd.DataFrame, truth: pd.DataFrame | None = None,
                telemetry: pd.DataFrame | None = None) -> pd.DataFrame:
    truth = load_train() if truth is None else truth
    tel = load_telemetry() if telemetry is None else telemetry
    df = pred.merge(truth[["clip_id", "track", "fraction_start", "fraction_end"]], on="clip_id",
                    suffixes=("", "_gt"))
    g = tel[tel.clip_id.isin(set(df.clip_id))].groupby("clip_id")
    L = df.track_gt.map({t: track_length(t) for t in df.track_gt.unique()}).to_numpy()
    ok = (df.track == df.track_gt).to_numpy()
    e_start = np.abs(df.fraction_start - df.fraction_start_gt).to_numpy() * L
    e_span = np.abs((df.fraction_end - df.fraction_start)
                    - (df.fraction_end_gt - df.fraction_start_gt)).to_numpy() * L
    e_path = []
    for _, r in df.iterrows():
        gt = gt_path_points(g.get_group(r.clip_id))
        plen = max(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum(), 5.0)
        e_path.append(procrustes_rmse(r[PATH_COLS].to_numpy(float).reshape(6, 2), gt) / plen)
    e_path = np.array(e_path)
    s_start = np.clip(1 - e_start / 100, 0, None)
    s_span = np.clip(1 - e_span / 60, 0, None)
    s_path = np.clip(1 - e_path / 0.20, 0, None)
    S = ok * (0.10 + 0.25 * s_start + 0.15 * s_span + 0.50 * s_path)
    return pd.DataFrame({"clip_id": df.clip_id, "track": df.track_gt, "ok": ok, "e_start": e_start,
                         "e_span": e_span, "e_path": e_path, "s_start": s_start * ok, "s_span": s_span * ok,
                         "s_path": s_path * ok, "S": S})


def score(pred: pd.DataFrame, truth: pd.DataFrame | None = None, telemetry: pd.DataFrame | None = None) -> dict:
    c = clip_scores(pred, truth, telemetry)
    per_track = c.groupby("track").S.mean()
    return {
        "n": len(c),
        "leaderboard": float(per_track.mean()),
        "clip_mean": float(c.S.mean()),
        "track_acc": float(c.ok.mean()),
        "s_start": float(c.s_start.mean()), "s_span": float(c.s_span.mean()), "s_path": float(c.s_path.mean()),
        "e_start_med": float(np.median(c.e_start)), "e_span_med": float(np.median(c.e_span)),
        "e_path_med": float(np.median(c.e_path)),
        "per_track": per_track.round(3).to_dict(),
    }
