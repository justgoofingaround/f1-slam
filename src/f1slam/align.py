"""Fine temporal alignment of a query clip against matched train clips -> lap fraction as a function of time.

For each candidate train clip c, fit u = a + b*t (query time t -> candidate time u) maximising mean frame
similarity, then read c's telemetry track_fraction at u (extrapolating with c's local fraction rate near its
ends). Combine candidates by weighted median at the requested query times.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import PATH_TIMES
from .retrieval import DB


class ClipIndex:
    """Per-clip views into a DB plus each clip's fraction(t) from telemetry."""

    def __init__(self, db: DB, telemetry):
        self.db = db
        order = np.argsort(db.clip, kind="stable")
        self.bounds = np.searchsorted(db.clip[order], np.arange(len(db.clip_ids) + 1))
        self.order = order
        g = telemetry[telemetry.clip_id.isin(set(db.clip_ids))].groupby("clip_id")
        self.tel = {cid: (d.t_s.to_numpy(), d.track_fraction.to_numpy()) for cid, d in g}

    def frames(self, ci):
        return self.order[self.bounds[ci]:self.bounds[ci + 1]]


def align_pair(Sq: np.ndarray, tq: np.ndarray, tc: np.ndarray, bs=np.linspace(0.8, 1.25, 10), step=0.05):
    """Sq: (n, m) similarity between query frames (times tq) and candidate frames (times tc).
    Returns best (a, b, score, coverage)."""
    best = (0.0, 1.0, -1.0, 0.0)
    dc = tc[-1]
    for b in bs:
        a_grid = np.arange(-tq[-1] * b, dc + step, step)
        U = a_grid[:, None] + b * tq[None, :]                    # (A, n)
        valid = (U >= tc[0]) & (U <= dc)
        j = np.clip(np.searchsorted(tc, U), 0, len(tc) - 1)
        jm = np.clip(j - 1, 0, len(tc) - 1)
        j = np.where(np.abs(tc[jm] - U) < np.abs(tc[j] - U), jm, j)
        s = Sq[np.arange(len(tq))[None, :], j]                    # (A, n)
        cov = valid.mean(1)
        sc = np.where(valid, s, 0).sum(1) / np.maximum(valid.sum(1), 1)
        sc = np.where(valid.sum(1) >= max(2, 0.3 * len(tq)), sc, -1)
        k = int(sc.argmax())
        if sc[k] > best[2]:
            best = (float(a_grid[k]), float(b), float(sc[k]), float(cov[k]))
    return best


def _interp_score(Sq, tq, tc, a, b):
    """Mean similarity along u = a + b t with linear interpolation between candidate frames (sub-frame resolution)."""
    U = a + b * tq
    valid = (U >= tc[0]) & (U <= tc[-1])
    if valid.sum() < max(2, 0.3 * len(tq)):
        return -1.0, 0.0
    j = np.clip(np.searchsorted(tc, U), 1, len(tc) - 1)
    w = np.clip((U - tc[j - 1]) / np.maximum(tc[j] - tc[j - 1], 1e-6), 0, 1)
    r = np.arange(len(tq))
    s = (1 - w) * Sq[r, j - 1] + w * Sq[r, j]
    return float(s[valid].mean()), float(valid.mean())


def refine_pair(Sq, tq, tc, a0, b0, da=0.3, db=0.06, na=25, nb=13):
    """Local search around (a0, b0) with interpolated similarity."""
    best = (a0, b0) + _interp_score(Sq, tq, tc, a0, b0)
    tm = tq.mean()
    for b in np.linspace(b0 - db, b0 + db, nb):
        for a in np.linspace(-da, da, na) + a0 + (b0 - b) * tm:      # keep the clip centre fixed when b changes
            sc, cov = _interp_score(Sq, tq, tc, a, b)
            if sc > best[2]:
                best = (float(a), float(b), sc, cov)
    return best


def frac_at(tel, u):
    t, f = tel
    out = np.interp(u, t, f)
    # linear extrapolation using the fraction rate over the last/first second
    lo, hi = u < t[0], u > t[-1]
    if lo.any():
        k = min(len(t) - 1, 50)
        rate = (f[k] - f[0]) / max(t[k] - t[0], 1e-6)
        out[lo] = f[0] + rate * (u[lo] - t[0])
    if hi.any():
        k = max(0, len(t) - 51)
        rate = (f[-1] - f[k]) / max(t[-1] - t[k], 1e-6)
        out[hi] = f[-1] + rate * (u[hi] - t[-1])
    return out


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def predict_aligned(ix: ClipIndex, emb: np.ndarray, tq: np.ndarray, duration: float, track: str,
                    n_cand=12, exclude=None, temp=0.01, bs=None, step=0.05, refine=False):
    """Returns dict(fraction_start, fraction_end, path_fracs, n_used, score) or None if no usable candidate."""
    db = ix.db
    ti = db.tracks.index(track)
    q = torch.from_numpy(emb).to(db.emb.device)
    on = np.where(db.track == ti)[0]
    if exclude is not None:
        on = on[~np.isin(db.clip[on], np.atleast_1d(exclude))]
    if len(on) == 0:
        return None
    S = (q @ db.emb[torch.from_numpy(on).to(q.device)].T).float().cpu().numpy()   # (n, N_track)
    clips = db.clip[on]
    # candidate score: mean over query frames of max sim within the clip
    uc, cs = _clip_scores(S, clips)
    cand = uc[np.argsort(-cs)[:n_cand]]
    times_q = np.concatenate([[0.0, duration], PATH_TIMES * duration])
    ests, ws = [], []
    for ci in cand:
        cols = np.where(clips == ci)[0]
        tc = db_t_of(db, on[cols])
        o = np.argsort(tc)
        a, b, sc, cov = align_pair(S[:, cols[o]], tq, tc[o], step=step) if bs is None else align_pair(S[:, cols[o]], tq, tc[o], bs, step)
        if refine and sc >= 0:
            a, b, sc, cov = refine_pair(S[:, cols[o]], tq, tc[o], a, b)
        if sc < 0:
            continue
        cid = db.clip_ids[ci]
        ests.append(frac_at(ix.tel[cid], a + b * times_q))
        ws.append(np.exp((sc - 1) / temp) * (0.5 + cov))
    if not ests:
        return None
    E, W = np.array(ests), np.array(ws)
    f = np.array([_wmedian(E[:, k], W) for k in range(E.shape[1])])
    f = np.clip(f, 0, 1)
    fs, fe = f[0], max(f[1], f[0])
    return dict(fraction_start=float(fs), fraction_end=float(fe), path_fracs=np.clip(f[2:], 0, 1),
                n_used=len(ests), score=float(W.max()), ests=E, ws=W)


def _clip_scores(S, clips):
    """Per clip: mean over query frames of the best similarity to any of the clip's frames."""
    so = np.argsort(clips, kind="stable")
    uc, st = np.unique(clips[so], return_index=True)
    return uc, np.maximum.reduceat(S[:, so], st, axis=1).mean(0)


def db_t_of(db, idx):
    return db.t[idx]
