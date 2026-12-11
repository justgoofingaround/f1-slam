"""Per-circuit position classifier on frozen frame embeddings, and whole-clip decoding.

The classifier maps one frame embedding to a distribution over 5 m bins of the lap. A clip is then placed by trying
start positions and speed scales: the trajectory s(t) = s0 + k * ego_distance(t) that collects the most log-probability
wins, optionally together with the heading fit against the map (dr.traj_cost).
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from . import dr

BIN = 5.0
SCALES = np.linspace(0.7, 1.3, 25)


def train_clf(X: torch.Tensor, S: np.ndarray, L: float, epochs=40, width=1024, seed=0, noise=0.03):
    torch.manual_seed(seed)
    nb = int(np.ceil(L / BIN)) + 1
    net = nn.Sequential(nn.Linear(X.shape[1], width), nn.GELU(), nn.Dropout(0.2), nn.Linear(width, width), nn.GELU(), nn.Dropout(0.2), nn.Linear(width, nb))
    N = len(X); steps = max(epochs * (N // 512), 200)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    bt = torch.from_numpy(np.asarray(S) / BIN).float(); ar = torch.arange(nb).float()
    for _ in range(steps):
        b = torch.randint(0, N, (512,)); x = X[b] + noise * torch.randn(512, X.shape[1])
        tgt = torch.exp(-0.5 * ((ar[None] - bt[b][:, None]) / 1.5) ** 2); tgt = tgt / tgt.sum(1, keepdim=True)
        loss = -(tgt * torch.log_softmax(net(x), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()


@torch.no_grad()
def logprob(net, emb: np.ndarray):
    return torch.log_softmax(net(torch.from_numpy(np.asarray(emb, np.float32))), 1).numpy()


def decode(LP, t_frames, G, mp: dr.Map, head_w=1.0, sigma=0.04, n_eff_div=5.0, scale_sd=float(os.environ.get("F1SLAM_SCALE_SD", 0.15)), floor=-8.0, top=3):
    """LP (n, nb) log-probabilities of the clip's frames. Returns dict(s0, scale, vis, cost, margin)."""
    LP = np.maximum(LP, floor); n, nb = LP.shape
    d = np.interp(t_frames, G["tt"], G["dist"]); rows = np.arange(n)[None, :]
    cands = []
    for k in SCALES:
        off = np.rint(k * d / BIN).astype(int); m = nb - off[-1] - 1
        if m < 2: continue
        sc = LP[rows, np.arange(m)[:, None] + off[None, :]].mean(1)
        for i in np.argsort(-sc)[:top]:
            lo, hi = max(i - 2, 0), min(i + 3, m); w = np.exp((sc[lo:hi] - sc[i]) * n / n_eff_div)        # sub-bin start
            cands.append((float((np.arange(lo, hi) * w).sum() / w.sum() * BIN), float(k), float(sc[i])))
    if not cands:
        return None
    c = np.array(cands); neff = n / n_eff_div
    tot = c[:, 2] * neff - 0.5 * ((c[:, 1] - 1) / scale_sd) ** 2
    cost = np.zeros(len(c))
    if head_w:
        tt = G["tt"]
        cost = np.array([dr.traj_cost(G, mp, np.clip(s0 + k * G["dist"], 0, mp.L), tt) for s0, k, _ in c])
        tot = tot - head_w * 0.5 * (cost / sigma) ** 2
    o = np.argsort(-tot); b = o[0]
    far = [j for j in o[1:] if abs(c[j, 0] - c[b, 0]) > 50]
    return dict(s0=c[b, 0], scale=c[b, 1], vis=c[b, 2], cost=float(cost[b]), margin=float(tot[b] - tot[far[0]]) if far else 99.0)


def decode_local(LP, t_frames, G, mp: dr.Map, r, times, half=2.0, reach=40.0, dk=(-0.08, -0.04, 0.0, 0.04, 0.08), floor=-8.0, n_eff_div=5.0):
    """Refine a whole-clip decode r (from decode): for each time in 'times' (s), re-locate the car using only the frames
    within +-half seconds, searching +-reach metres around the whole-clip trajectory and a small local speed change.
    Returns positions in metres, one per time."""
    LP = np.maximum(LP, floor); n, nb = LP.shape
    d = np.interp(t_frames, G["tt"], G["dist"]); out = []
    steps = np.arange(-reach, reach + 1e-6, BIN / 2)
    for tau in times:
        dt = float(np.interp(tau, G["tt"], G["dist"])); s_c = r["s0"] + r["scale"] * dt
        lo, hi = tau - half, tau + half
        if lo < t_frames[0]: lo, hi = t_frames[0], t_frames[0] + 2 * half
        if hi > t_frames[-1]: lo, hi = t_frames[-1] - 2 * half, t_frames[-1]
        m = (t_frames >= lo - 1e-6) & (t_frames <= hi + 1e-6)
        if m.sum() < 5:
            out.append(s_c); continue
        rows = np.where(m)[0]; best = None
        for k in dk:
            rel = (r["scale"] * (1 + k)) * (d[m] - dt)
            idx = np.clip(np.rint((s_c + steps[:, None] + rel[None, :]) / BIN).astype(int), 0, nb - 1)
            sc = LP[rows[None, :], idx].mean(1)
            if best is None or sc.max() > best[0].max(): best = (sc, k)
        sc = best[0]; w = np.exp((sc - sc.max()) * m.sum() / n_eff_div)
        out.append(s_c + float((steps * w).sum() / w.sum()))
    return np.array(out)


def hmm(LP, t, g, mp, r, times, tau=0.4, sig=1.2, R=80):
    """Forward-backward smoothing after a whole-clip decode r: state = offset u (1 m grid, +-R) from the trajectory
    s0 + scale*dist(t); emissions = tempered frame log-probabilities; the offset random-walks with sd sig*(0.3 + step/5 m).
    Returns the posterior mean position (m) at 'times'."""
    LP = np.maximum(LP, -8.0); n, nb = LP.shape; d = np.interp(t, g["tt"], g["dist"]); base = r["s0"] + r["scale"] * d; u = np.arange(-R, R + 1.0)
    pos = (base[:, None] + u[None, :]) / BIN; i0 = np.clip(np.floor(pos).astype(int), 0, nb - 1); i1 = np.clip(i0 + 1, 0, nb - 1); w = np.clip(pos - i0, 0, 1); rows = np.arange(n)[:, None]
    E = tau * ((1 - w) * LP[rows, i0] + w * LP[rows, i1]); E = np.exp(E - E.max(1, keepdims=True))
    step = np.diff(d) * r["scale"]; al = np.zeros_like(E); be = np.ones_like(E); al[0] = E[0] / E[0].sum(); K = {}

    def ker(s):
        sd = max(sig * (0.3 + s / 5.0), 0.15); key = round(sd, 2)
        if key not in K:
            h = int(np.ceil(4 * sd)); kk = np.exp(-0.5 * (np.arange(-h, h + 1) / sd) ** 2); K[key] = kk / kk.sum()
        return K[key]
    for i in range(1, n):
        x = np.convolve(al[i - 1], ker(step[i - 1]), mode="same") * E[i]; al[i] = x / max(x.sum(), 1e-300)
    for i in range(n - 2, -1, -1):
        x = np.convolve(be[i + 1] * E[i + 1], ker(step[i]), mode="same"); be[i] = x / max(x.sum(), 1e-300)
    p = al * be; p = p / p.sum(1, keepdims=True); s = base + (p * u[None, :]).sum(1)
    times = np.asarray(times, float); out = np.interp(times, t, s); lo = times < t[0]; hi = times > t[-1]; D = lambda x: np.interp(x, g["tt"], g["dist"])
    out[lo] = s[0] - r["scale"] * (D(t[0]) - D(times[lo])); out[hi] = s[-1] + r["scale"] * (D(times[hi]) - D(t[-1]))
    return out


def build_prof(tel_track, mp):
    """Circuit speed profile from train telemetry: per 5 m bin the median speed and its relative spread over laps."""
    import pandas as pd
    b = (tel_track.track_fraction.to_numpy() * mp.L / 5).astype(int); nb = int(mp.L / 5) + 2; g = pd.Series(tel_track.speed_mps.to_numpy()).groupby(b)
    med = g.median().reindex(range(nb)).interpolate(limit_direction="both").to_numpy()
    rs = ((g.quantile(0.84) - g.quantile(0.16)).reindex(range(nb)) / 2 / med).interpolate(limit_direction="both").fillna(0.3).to_numpy().copy()
    rs[g.size().reindex(range(nb), fill_value=0).to_numpy() < 30] = 0.3
    return med, rs


def profdist(g, mp, r, prof, sig_e=0.04):
    """Ego-motion distance re-shaped by the circuit speed profile along the decoded trajectory r. The profile gets weight
    sig_e^2 / (sig_e^2 + spread^2), so it counts where laps are alike and the flow speed counts elsewhere. Returns a copy of g."""
    med, rs = prof; tt = g["tt"]; s = np.clip(r["s0"] + r["scale"] * g["dist"], 0, mp.L); i = np.clip((s / 5).astype(int), 0, len(med) - 1)
    vp = np.maximum(med[i], 3.0); ve = np.maximum(np.gradient(g["dist"], tt) * r["scale"], 1.0); k = float(np.median(ve / vp))
    w = sig_e ** 2 / (sig_e ** 2 + rs[i] ** 2); v2 = (1 - w) * ve + w * k * vp
    return dict(g, dist=np.concatenate([[0], np.cumsum((v2[1:] + v2[:-1]) / 2 * np.diff(tt))]))


def decode_prof(LP, t, g, mp, prof, times, sig_e=0.04, tau=0.4, sig=1.2):
    """decode -> two rounds of speed-profile re-shaping -> hmm. Returns (positions at times, first decode) or (None, None)."""
    r = decode(LP, t, g, mp)
    if r is None: return None, None
    g2 = g; r2 = r
    if prof is not None:
        g2 = profdist(g, mp, r, prof, sig_e); r2 = decode(LP, t, g2, mp) or r
        if r2 is not r:
            g3 = profdist(g, mp, dict(r2, scale=r2["scale"] * g2["dist"][-1] / max(g["dist"][-1], 1.0)), prof, sig_e); r3 = decode(LP, t, g3, mp)
            if r3 is not None: g2, r2 = g3, r3
        else: g2 = g
    return hmm(LP, t, g2, mp, r2, times, tau, sig), r
