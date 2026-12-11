"""Visual place recognition against train frames -> track, lap fractions, path from the track map.

Database: every embedded train frame, labelled with (track, track_fraction) from telemetry.
Query clip: kNN per frame, track by similarity-weighted vote, per-frame fraction by weighted median
of same-track neighbours, robust line fit fraction(t), path = reference map at fitted fractions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import PATH_TIMES, load_telemetry, load_tracks, load_train


@dataclass
class DB:
    emb: torch.Tensor        # (N, D) float16 on device
    track: np.ndarray        # (N,) int
    frac: np.ndarray         # (N,) float
    clip: np.ndarray         # (N,) int, index into clip_ids
    t: np.ndarray            # (N,) float, frame time within its clip (s)
    clip_ids: list
    tracks: list             # track names, index = track id


def _dev():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_db(emb_dir: Path, clip_ids=None, device=None) -> DB:
    train = load_train().set_index("clip_id")
    tel = load_telemetry()
    files = sorted(Path(emb_dir).glob("*.npz"))
    if clip_ids is not None:
        keep = set(clip_ids)
        files = [f for f in files if f.stem in keep]
    ids = [f.stem for f in files]
    tel = tel[tel.clip_id.isin(set(ids))]
    g = dict(tuple(tel.groupby("clip_id")))
    tracks = sorted(load_tracks())
    tix = {t: i for i, t in enumerate(tracks)}
    E, T, F, C, TT = [], [], [], [], []
    for ci, f in enumerate(files):
        z = np.load(f)
        tc = g[f.stem]
        E.append(z["emb"])
        F.append(np.interp(z["t_s"], tc.t_s.to_numpy(), tc.track_fraction.to_numpy()))
        T.append(np.full(len(z["t_s"]), tix[train.at[f.stem, "track"]]))
        C.append(np.full(len(z["t_s"]), ci))
        TT.append(z["t_s"])
    dev = device or _dev()
    return DB(torch.from_numpy(np.concatenate(E)).to(dev), np.concatenate(T), np.concatenate(F),
              np.concatenate(C), np.concatenate(TT), ids, tracks)


def knn(db: DB, q: np.ndarray, k=32, exclude_clip: int | None = None):
    qt = torch.from_numpy(q).to(db.emb.device)
    s = qt @ db.emb.T
    if exclude_clip is not None:
        m = np.isin(db.clip, np.atleast_1d(exclude_clip))
        s[:, torch.from_numpy(np.where(m)[0]).to(s.device)] = -2
    v, i = s.float().topk(k, dim=1)
    return v.cpu().numpy(), i.cpu().numpy()


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def _robust_line(t, f, w, iters=10, c=0.01):
    """Weighted Huber-ish fit f = a + b t with b >= 0."""
    wt = w.copy()
    for _ in range(iters):
        A = np.stack([np.ones_like(t), t], 1) * np.sqrt(wt)[:, None]
        a, b = np.linalg.lstsq(A, f * np.sqrt(wt), rcond=None)[0]
        b = max(b, 0.0)
        r = np.abs(f - a - b * t)
        wt = w * np.where(r < c, 1.0, c / np.maximum(r, 1e-9))
    inl = (np.abs(f - a - b * t) < 3 * c)
    return a, b, inl


def predict_clip(db: DB, emb: np.ndarray, t_s: np.ndarray, duration: float, k=32, tau=0.02,
                 exclude_clip=None, track_lengths=None) -> dict:
    sims, idx = knn(db, emb, k, exclude_clip)
    w = np.exp((sims - sims.max(1, keepdims=True)) / tau)
    tr = db.track[idx]
    votes = np.zeros(len(db.tracks))
    np.add.at(votes, tr.ravel(), w.ravel())
    ti = int(votes.argmax())
    conf_track = votes[ti] / votes.sum()

    fr = db.frac[idx]
    pf, pw = [], []
    for j in range(len(t_s)):
        m = tr[j] == ti
        if m.sum() == 0:
            pf.append(np.nan); pw.append(0.0); continue
        pf.append(_wmedian(fr[j][m], w[j][m]))
        pw.append(w[j][m].sum() / w[j].sum())
    pf, pw = np.array(pf), np.array(pw)
    ok = ~np.isnan(pf)
    if ok.sum() >= 2:
        L = track_lengths[db.tracks[ti]] if track_lengths else 5000.0
        a, b, inl = _robust_line(t_s[ok], pf[ok], pw[ok] + 1e-6, c=30.0 / L)  # ~30 m tolerance
    else:
        a, b, inl = float(np.nanmean(pf)) if ok.any() else 0.5, 60.0 / 5000, np.zeros(1, bool)
    fs, fe = a, a + b * duration
    lo, hi = min(fs, fe), max(fs, fe)
    if lo < 0:
        fs, fe = 0.0, hi - lo
    if hi > 1:
        fs, fe = 1 - (hi - lo), 1.0
    fk = np.clip(fs + (fe - fs) * PATH_TIMES, 0, 1)
    return dict(track=db.tracks[ti], fraction_start=float(np.clip(fs, 0, 1)), fraction_end=float(np.clip(fe, 0, 1)),
                path_fracs=fk, conf_track=float(conf_track), top1=float(sims[:, 0].mean()),
                inlier=float(inl.mean()), votes=votes)


def map_points(track: str, fracs: np.ndarray) -> np.ndarray:
    m = load_tracks()[track]
    f = m.fraction.to_numpy()
    return np.stack([np.interp(fracs, f, m.x_m), np.interp(fracs, f, m.y_m)], 1)
