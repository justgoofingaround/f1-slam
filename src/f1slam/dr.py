"""Dead reckoning from ego-motion predictions, and matching the heading profile against a track map.

Turns and speed come from the video (and sound). The map is encoded as its tangent heading along the lap, and the
clip's heading profile is template-matched against it over start points and speed scales.
"""
from __future__ import annotations

import numpy as np

from .data import load_tracks


class Pred:
    """runs/<name>/pred_<split>.npz -> per-clip (t, v, w, dur)."""

    def __init__(self, path):
        z = np.load(path)
        self.names = [str(n) for n in z["names"]]
        self.ix = {n: i for i, n in enumerate(self.names)}
        self.offs, self.t, self.v, self.w, self.dur = z["offs"], z["t"], z["v"], z["w"], z["dur"]

    def get(self, cid):
        i = self.ix[cid]
        s = slice(self.offs[i], self.offs[i + 1])
        return self.t[s], self.v[s], self.w[s], float(self.dur[i])


def smooth(x, k):
    if k <= 1 or len(x) < k:
        return x
    p = np.pad(x, k // 2, mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")[:len(x)]


def integrate(t, v, w, dur, dt=0.02, sm_v=5, sm_w=3):
    """Returns dict of fine-grid arrays: tt, dist (m), head (rad, positive left), xy (m; +x forward at t=0)."""
    tt = np.arange(0, dur + dt / 2, dt)
    vv = np.interp(tt, t, smooth(np.clip(v, 0, 110), sm_v))
    ww = np.radians(np.interp(tt, t, smooth(w, sm_w)))
    head = np.concatenate([[0], np.cumsum((ww[1:] + ww[:-1]) / 2 * dt)])
    dist = np.concatenate([[0], np.cumsum((vv[1:] + vv[:-1]) / 2 * dt)])
    dx, dy = vv * np.cos(head), vv * np.sin(head)
    x = np.concatenate([[0], np.cumsum((dx[1:] + dx[:-1]) / 2 * dt)])
    y = np.concatenate([[0], np.cumsum((dy[1:] + dy[:-1]) / 2 * dt)])
    return dict(tt=tt, dist=dist, head=head, xy=np.stack([x, y], 1), dur=dur)


class Map:
    """Track map resampled every 'step' metres: arc length s, unwrapped tangent heading, fraction."""

    def __init__(self, track, step=1.0):
        m = load_tracks()[track]
        xy = m[["x_m", "y_m"]].to_numpy()
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.L = float(s[-1])
        self.frac_s = (s, m.fraction.to_numpy())
        th = np.unwrap(np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])))
        sm = (s[1:] + s[:-1]) / 2
        self.step = step
        self.s = np.arange(0, self.L, step)
        closed = np.linalg.norm(xy[0] - xy[-1]) < 30
        self.head = np.interp(self.s, sm, th)
        self.turn_lap = float(np.round((th[-1] - th[0]) / (2 * np.pi)) * 2 * np.pi) if closed else 0.0
        self.x = np.interp(self.s, s, xy[:, 0]); self.y = np.interp(self.s, s, xy[:, 1])

    def frac(self, s):
        return np.interp(s, *self.frac_s)

    def s_of_frac(self, f):
        return np.interp(f, self.frac_s[1], self.frac_s[0])

    def xy_at(self, s):
        return np.stack([np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)], 1)


def match_cost(g, mp: Map, scales=np.linspace(0.9, 1.1, 9), dstep=5.0, pstep=2.0, fit="mean"):
    """RMS heading mismatch (rad) for every start position p (m, grid pstep) and speed scale.
    Returns (starts (P,), cost (P, S)). Starts are limited so the clip stays inside one lap."""
    D = g["dist"][-1]
    d = np.arange(0, D + 1e-6, dstep)
    h = np.interp(d, g["dist"], g["head"])
    starts = np.arange(0, mp.L, pstep)
    cost = np.full((len(starts), len(scales)), np.inf)
    for j, a in enumerate(scales):
        pos = starts[:, None] + a * d[None, :]
        ok = pos[:, -1] <= mp.L
        hm = np.interp(pos[ok].ravel(), mp.s, mp.head).reshape(-1, len(d))
        if fit == "gain":            # also fit a gain on the clip heading (yaw scale error), limited to 0.8..1.25
            hc = h - h.mean(); hmc = hm - hm.mean(1, keepdims=True)
            gam = np.clip((hmc @ hc) / max(hc @ hc, 1e-6), 0.8, 1.25)
            r = gam[:, None] * hc[None, :] - hmc
        elif fit == "lin":           # also remove a linear drift (yaw-rate bias), limited to +-0.15 rad over the clip
            hc = h - h.mean(); hmc = hm - hm.mean(1, keepdims=True); dc = (d - d.mean()) / max(d[-1], 1.0)
            r0 = hc[None, :] - hmc
            b = np.clip((r0 @ dc) / max(dc @ dc, 1e-6), -0.15, 0.15)
            r = r0 - b[:, None] * dc[None, :]
        else:
            r = h[None, :] - hm
            r = r - r.mean(1, keepdims=True)
        cost[ok, j] = np.sqrt((r ** 2).mean(1))
    return starts, cost


def localize(g, mp: Map, sigma=0.06, prior=None, scales=np.linspace(0.88, 1.12, 13), scale_sd=0.06, fit="mean"):
    """Best start position on the map for one clip.
    prior: optional (centre_m, sd_m, floor) from visual retrieval. Returns dict(s0, scale, s1, cost, conf, post, starts)."""
    starts, cost = match_cost(g, mp, scales, fit=fit)
    ll = -0.5 * (cost / sigma) ** 2 - 0.5 * ((scales[None, :] - 1) / scale_sd) ** 2
    if prior is not None:
        c, sd, floor = prior
        ll = ll + np.log(floor + np.exp(-0.5 * ((starts[:, None] - c) / sd) ** 2))
    ll[~np.isfinite(cost)] = -np.inf
    k, j = np.unravel_index(int(np.argmax(ll)), ll.shape)
    m = ll.max(1)
    post = np.exp(m - m.max()); post /= post.sum()
    conf = float(post[np.abs(starts - starts[k]) < 40].sum())
    D = g["dist"][-1]
    return dict(s0=float(starts[k]), scale=float(scales[j]), s1=float(min(starts[k] + scales[j] * D, mp.L)), cost=float(cost[k, j]),
                conf=conf, post=post, starts=starts)


def traj_cost(g, mp: Map, s_at, times, n=60):
    """RMS heading mismatch (rad) of the clip against the map along a proposed trajectory s(times) (metres)."""
    t = np.linspace(0, g["dur"], n)
    s = np.interp(t, times, s_at)
    r = np.interp(t, g["tt"], g["head"]) - np.interp(s, mp.s, mp.head)
    return float(np.sqrt(((r - r.mean()) ** 2).mean()))
