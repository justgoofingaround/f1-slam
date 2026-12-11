"""Map matching for one clip, and helpers shared by the placement scripts.

KT are the eight scored times of a clip as fractions of its duration: start, end, then the six path times.
"""
from __future__ import annotations

import os

import numpy as np

from . import dr
from .data import PATH_TIMES

KT = np.concatenate([[0.0, 1.0], PATH_TIMES])
SCALES = np.linspace(0.7, 1.3, 25)
TD = np.linspace(0, 1, 21)


def own_fracs(G, mp, sigma=0.04, prior=None):
    """Map matching alone: lap fractions at KT from the clip's heading profile and distance.
    F1SLAM_SCALE_SD is the prior width on the speed scale (default 0.15; tighter when the speed comes from engine sound)."""
    r = dr.localize(G, mp, sigma, prior=prior, scales=SCALES, scale_sd=float(os.environ.get("F1SLAM_SCALE_SD", 0.15)))
    f = mp.frac(np.clip(r["s0"] + r["scale"] * np.interp(KT * G["dur"], G["tt"], G["dist"]), 0, mp.L))
    return f, r


def densify(G, mp, f, dur):
    """Fractions at the 8 key times -> fractions at TD * dur, shaped between the key times by ego-motion distance."""
    tk = KT * dur; o = np.argsort(tk); s8 = mp.s_of_frac(np.asarray(f, float))
    A = lambda t: np.stack([np.ones(len(t)), np.interp(t, G["tt"], G["dist"]), t], 1)
    co = np.linalg.lstsq(A(tk), s8, rcond=None)[0]
    res = s8 - A(tk) @ co; td = TD * dur
    s = np.maximum.accumulate(A(td) @ co + np.interp(td, tk[o], res[o]))
    return mp.frac(np.clip(s, 0, mp.L))
