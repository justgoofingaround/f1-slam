"""Label transfer for validation clips that share frames with a training clip (found by overlap50.py).
Every validation frame that is also a frame of a training clip takes that clip's telemetry; the link is passed on through
validation clips that overlap each other. Times of a clip that stay uncovered keep the base prediction, shifted to join the exact part.
    python scripts/predict_overlap.py --base submissions/seen_decoded.csv --fracs submissions/seen_decoded.fracs.npz --ov runs/ov50 --out submissions/seen_overlap.csv
Also writes <out>.overlap.csv (one row per touched clip) and <out>.fracs.npz."""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, submission
from f1slam.data import load_telemetry, load_train
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--fracs", nargs="+"); ap.add_argument("--ov", default="runs/ov50"); ap.add_argument("--out"); ap.add_argument("--ver", type=float, default=0.985); ap.add_argument("--vv", type=int, default=1)
a = ap.parse_args(); out = pd.read_csv(a.base).set_index("clip_id"); base = out.copy(); FR = {}
for p in a.fracs:
    z = np.load(p); FR.update(dict(zip([str(c) for c in z["clip_id"]], z["fracs"])))
train = load_train().set_index("clip_id"); tel = load_telemetry(); KT = fuse.KT; order = np.argsort(KT); FO = {}; stats = []
for f in sorted(glob.glob(f"{a.ov}/*_vt.csv")):
    tk = Path(f).name[:-7]; vt = pd.read_csv(f); vt = vt[vt.sim >= a.ver].sort_values("n", ascending=False)
    vvp = Path(f.replace("_vt.csv", "_vv.csv")); vv = pd.read_csv(vvp) if a.vv and vvp.exists() else pd.DataFrame(columns=vt.columns); vv = vv[vv.sim >= a.ver]
    if not len(vt): continue
    MP = dr.Map(tk); g = {c: x for c, x in tel[tel.clip_id.isin(set(vt.r))].groupby("clip_id")}; rid = {c: i for i, c in enumerate(sorted(g))}; rname = sorted(g)
    nq = dict(zip(vt.q, vt.nq)); nq.update(dict(zip(vv.q, vv.nq))); nq.update(dict(zip(vv.r, vv.nr))); SRC = {c: np.full(n, -1, np.int32) for c, n in nq.items()}; TT = {c: np.zeros(n, np.float32) for c, n in nq.items()}
    for r in vt.itertuples():                                   # frames of q lo..hi-1 are frames lo+d..hi+d-1 of train clip r
        i = np.arange(r.lo, r.hi); t = (i + r.d) / 50.0; ok = (SRC[r.q][i] < 0) & (t <= g[r.r].t_s.iloc[-1] + 1e-6); SRC[r.q][i[ok]] = rid[r.r]; TT[r.q][i[ok]] = t[ok]
    direct = {c for c in SRC if (SRC[c] >= 0).any()}
    for _ in range(6):                                          # pass the link on through validation clips that overlap each other
        ch = 0
        for r in vv.itertuples():
            i = np.arange(r.lo, r.hi); j = i + r.d
            for A, ia, B, ib in ((r.q, i, r.r, j), (r.r, j, r.q, i)):
                m = (SRC[A][ia] < 0) & (SRC[B][ib] >= 0); SRC[A][ia[m]] = SRC[B][ib[m]]; TT[A][ia[m]] = TT[B][ib[m]]; ch += int(m.sum())
        if not ch: break
    for c in SRC:
        if c not in out.index or not (SRC[c] >= 0).any(): continue
        # the telemetry has one row more than the frames that decode (85% of training clips), so the clip ends one frame after the last decoded one
        S_ = np.append(SRC[c], SRC[c][-1]); T_ = np.append(TT[c], TT[c][-1] + 0.02); n = len(S_); x = KT * (n - 1); i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, n - 1); w = x - i0; cov = (S_[i0] >= 0) & (S_[i1] == S_[i0])
        if not cov.any(): continue
        tr = (1 - w) * T_[i0] + w * T_[i1]; ex = np.full(8, np.nan)
        for k in np.where(cov)[0]:
            gg = g[rname[S_[i0[k]]]]; ex[k] = np.interp(tr[k], gg.t_s.to_numpy(), gg.track_fraction.to_numpy())
        same = out.at[c, "track"] == tk; s = MP.s_of_frac(FR[c]) if (same and c in FR) else None; se = MP.s_of_frac(ex)
        if s is None:
            if not cov.all(): continue                          # label differs from the training clip and no base trajectory on this map: only take full cover
            s = se.copy()
        sp = s.copy(); tq = KT * (n - 1) / 50.0
        for k in np.where(~cov)[0]:
            j = np.where(cov)[0][np.argmin(np.abs(tq[cov] - tq[k]))]; s[k] = sp[k] + (se[j] - sp[j])
        s[cov] = se[cov]; s = np.clip(s, 0, MP.L); s[order] = np.maximum.accumulate(s[order]); fr = MP.frac(s); xy = MP.xy_at(s[2:])
        if cov[2:].all() and len(set(S_[i0[2:]])) == 1:      # all six path points inside one training clip: its own driven path
            gg = g[rname[S_[i0[2]]]]; xy = np.stack([np.interp(tr[2:], gg.t_s.to_numpy(), gg.x_m.to_numpy()), np.interp(tr[2:], gg.t_s.to_numpy(), gg.y_m.to_numpy())], 1)
        stats.append(dict(track=tk, clip=c, direct=c in direct, ncov=int(cov.sum()), start=bool(cov[0]), end=bool(cov[1]), path=bool(cov[2:].all()), relabel=not same,
                          d0=(se[0] - sp[0]) if cov[0] and same else np.nan, d1=(se[1] - sp[1]) if cov[1] and same else np.nan))
        out.at[c, "track"] = tk; out.loc[c, ["fraction_start", "fraction_end"]] = [float(fr[0]), float(max(fr[1], fr[0]))]; out.loc[c, metric.PATH_COLS] = xy.ravel(); FO[c] = fr
    y = pd.DataFrame([r for r in stats if r["track"] == tk]); nv = int((base.track == tk).sum())
    if len(y): print(f"{tk}: {nv} validation clips | touched {len(y)} ({len(y) / nv:.3f}), via another validation clip {int((~y.direct).sum())} | all 8 times exact {int((y.ncov == 8).sum())} | start exact {int(y.start.sum())} end exact {int(y.end.sum())} path exact {int(y.path.sum())} | relabelled {int(y.relabel.sum())} | exact minus base, m: start median {y.d0.median():.1f} abs median {y.d0.abs().median():.1f} 90% {y.d0.abs().quantile(.9):.1f} | end median {y.d1.median():.1f} abs median {y.d1.abs().median():.1f} 90% {y.d1.abs().quantile(.9):.1f}", flush=True)
y = pd.DataFrame(stats); y.to_csv(Path(a.out).with_suffix(".overlap.csv"), index=False); seen = base.track.isin(set(y.track))
print(f"ALL: touched {len(y)} of {int(seen.sum())} clips on these circuits ({len(y) / max(int(seen.sum()), 1):.3f}) | all exact {int((y.ncov == 8).sum())} | start {int(y.start.sum())} end {int(y.end.sum())} path {int(y.path.sum())} | |exact - base| start: abs median {y.d0.abs().median():.1f} m, mean {y.d0.abs().mean():.1f}, >30 m {(y.d0.abs() > 30).mean():.3f}; end: abs median {y.d1.abs().median():.1f}, mean {y.d1.abs().mean():.1f}")
submission.write(out.reset_index(), a.out); np.savez(Path(a.out).with_suffix(".fracs.npz"), clip_id=np.array(list(FO)), fracs=np.array(list(FO.values()))); print("wrote", a.out, "PREDICT_DONE")
