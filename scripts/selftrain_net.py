"""Placement on the circuits that have no training clips (Miami, Sao Paulo, Dutch), by self-training.
    --mode val --stage pos --mm 1 --base <labels.csv> --pred <ego file> --dir runs/stn_val
        map matching of every clip, then one cross-fitted round of the per-circuit MLP position classifier trained on those
        placements -> runs/stn_val/pos.npz (f0 map matching, f1 after the MLP round, dense = f1 at 21 times)
    [5 folds: python -m f1slam.posnet pseudo --split validation --pos runs/stn_val/pos.npz --fold k --out runs/stn_val/lp]
    --mode val --stage decode --dir runs/stn_val --pred <ego file> --base <csv> --pairs runs/ov50 --pick E --out <csv>
        decode the image model's log-probabilities; rows of the three circuits in --base are overwritten
--mode sim runs the same steps on three train circuits held out from the ego-motion model and scores them (it needs an
ego-motion model trained without those circuits, passed with --pred; not part of the submission path).
The speed-scale prior is read from F1SLAM_SCALE_SD (0.025 was used with the sound speed model).
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, posclf, submission
from f1slam.data import NPROC

ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="sim"); ap.add_argument("--stage", default="pos"); ap.add_argument("--pred", default=""); ap.add_argument("--tracks", default="")
ap.add_argument("--fracs", default="", help="val without --mm: starting fractions (.fracs.npz)"); ap.add_argument("--base", default="submissions/labels_final.csv"); ap.add_argument("--out", default="submissions/unseen_decoded.csv")
ap.add_argument("--dir", default=""); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--prof", type=float, nargs="*", default=[], help="decode with a speed profile built from the placements; values = sig_e (sim: all scored, val: the first is used)"); ap.add_argument("--pairs", default="", help="directory of overlap50.py tables: clips that share frames are placed consistently"); ap.add_argument("--pick", default="A", help="val: E end-time fix only, A longest clip wins, B mean of the clips covering a frame"); ap.add_argument("--hmm", type=int, default=0, help="1: use posclf.hmm instead of decode_local; 2: only score it (sim)"); ap.add_argument("--mm", type=int, default=0, help="val: redo map matching + MLP round from the labels in --base")
a = ap.parse_args(); SIM = a.mode == "sim"; D = Path(a.dir or f"runs/stn_{a.mode}"); D.mkdir(parents=True, exist_ok=True)
P = dr.Pred(a.pred or ("runs/f50a/pred_train_ho.npz" if SIM else "runs/f50b/pred_validation.npz")); EMB = Path("data/emb/train_e1_280x56_b40" if SIM else "data/emb/validation_e1_280x56_b40")
TRACKS = (a.tracks or ("2025_spanish,2025_hungarian,2025_azerbaijan" if SIM else "2025_miami,2025_são_paulo,2025_dutch")).split(","); KT = fuse.KT
Z, G, LPD = {}, {}, {}; MP = None
if SIM:
    from f1slam.data import gt_path_points, load_telemetry, load_train
    train = load_train().set_index("clip_id")
def own(c):
    torch.set_num_threads(1); return fuse.own_fracs(G[c], MP)[0]
def dec(x):
    c, LP = x; r = posclf.decode(LP, Z[c][1], G[c], MP)
    return None if r is None else MP.frac(np.clip(r["s0"] + r["scale"] * np.interp(KT * Z[c][2], G[c]["tt"], G[c]["dist"]), 0, MP.L))
def dec2(c):
    z = np.load(D / "lp" / f"{c}.npz"); LP = z["lp"].astype(np.float32); t = z["t_s"]; r = posclf.decode(LP, t, G[c], MP)
    if r is None: return None, None, None
    f = MP.frac(np.clip(r["s0"] + r["scale"] * np.interp(KT * Z[c][2], G[c]["tt"], G[c]["dist"]), 0, MP.L))
    fl = MP.frac(np.clip(posclf.decode_local(LP, t, G[c], MP, r, KT * Z[c][2], half=2.0, reach=25.0), 0, MP.L)); fl[1] = max(fl[1], fl[0])
    if a.hmm:
        fh = MP.frac(np.clip(posclf.hmm(LP, t, G[c], MP, r, KT * Z[c][2]), 0, MP.L)); fh[1] = max(fh[1], fh[0]); return f, (fh if a.hmm == 1 else fl), fh
    return f, fl, fl
PROF = None; SE = 0.04
def dense(c):
    z = np.load(D / "lp" / f"{c}.npz"); LP = z["lp"].astype(np.float32); t = z["t_s"]; r = posclf.decode(LP, t, G[c], MP)
    return None if r is None else (t, posclf.hmm(LP, t, G[c], MP, r, t))
def pseudo_prof(dn, mp, k=5):
    """Circuit speed profile from the placements themselves: per 5 m bin the median over clips of the placed speed and its relative spread."""
    B, V = [], []
    for r in dn:
        if r is None or len(r[0]) <= k: continue
        t, s = r; B.append(((s[k:] + s[:-k]) / 2 / 5).astype(int)); V.append((s[k:] - s[:-k]) / (t[k:] - t[:-k]))
    b = np.clip(np.concatenate(B), 0, int(mp.L / 5) + 1); nb = int(mp.L / 5) + 2; gg = pd.Series(np.concatenate(V)).groupby(b)
    med = gg.median().reindex(range(nb)).interpolate(limit_direction="both").to_numpy().copy(); med = np.maximum(np.convolve(np.pad(med, 2, mode="edge"), np.ones(5) / 5, mode="valid"), 3.0)
    rs = ((gg.quantile(0.84) - gg.quantile(0.16)).reindex(range(nb)) / 2 / med).interpolate(limit_direction="both").fillna(0.3).to_numpy().copy(); rs[gg.size().reindex(range(nb), fill_value=0).to_numpy() < 10] = 0.3
    return med, rs
def dec3(c):
    z = np.load(D / "lp" / f"{c}.npz"); s, _ = posclf.decode_prof(z["lp"].astype(np.float32), z["t_s"], G[c], MP, PROF, KT * Z[c][2], SE)
    if s is None: return None
    f = MP.frac(np.clip(s, 0, MP.L)); f[1] = max(f[1], f[0]); return f
def dense50(x):
    c, n = x; z = np.load(D / "lp" / f"{c}.npz"); LP = z["lp"].astype(np.float32); t = z["t_s"]; r = posclf.decode(LP, t, G[c], MP)
    return None if r is None else posclf.hmm(LP, t, G[c], MP, r, np.arange(n + 1) / 50.0)      # one position per 50 fps frame, plus the frame after the last decoded one
def score(ids, g, F):
    rows = []
    for c in ids:
        f = F[c]; gt = gt_path_points(g[c]); plen = max(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum(), 5.0)
        e_path = metric.procrustes_rmse(MP.xy_at(MP.s_of_frac(f[2:])), gt) / plen; e_start = abs(f[0] - train.at[c, "fraction_start"]) * MP.L
        e_span = abs((f[1] - f[0]) - (train.at[c, "fraction_end"] - train.at[c, "fraction_start"])) * MP.L
        s = (max(0, 1 - e_start / 100), max(0, 1 - e_span / 60), max(0, 1 - e_path / 0.2)); rows.append(dict(S=0.10 + 0.25 * s[0] + 0.15 * s[1] + 0.5 * s[2], s_start=s[0], s_span=s[1], s_path=s[2], e_start=e_start))
    d = pd.DataFrame(rows); return json.dumps({k: round(float(d[k].mean()), 4) for k in ["S", "s_start", "s_span", "s_path"]} | {"e_start_med": round(float(d.e_start.median()), 1), "gt100": round(float((d.e_start > 100).mean()), 3)})
def load(track, ids):
    Z.clear(); G.clear()
    for c in ids:
        z = np.load(EMB / f"{c}.npz"); Z[c] = (z["emb"].astype(np.float32), z["t_s"], float(z["duration"])); t, v, w, d_ = P.get(c); G[c] = dr.integrate(t, v, w, d_)
if __name__ == "__main__":
    __import__("multiprocessing").set_start_method("fork", force=True)      # the workers read globals set below
    if a.stage == "pos":
        O = dict(clip_id=[], track=[], dense=[], dur=[], f0=[], f1=[])
        if not SIM:
            base = pd.read_csv(a.base).set_index("clip_id"); FR = {}
            if not a.mm: z = np.load(a.fracs); FR = dict(zip(z["clip_id"], z["fracs"]))
        for track in TRACKS:
            MP = dr.Map(track)
            if SIM or a.mm:
                ids = [c for c in P.names if train.at[c, "track"] == track and (EMB / f"{c}.npz").exists()] if SIM else [c for c in base.index[base.track == track] if c in P.ix and (EMB / f"{c}.npz").exists()]; load(track, ids)
                with Pool(NPROC) as p: F0 = dict(zip(ids, p.map(own, ids, chunksize=8)))
                pos = {c: MP.L * np.interp(Z[c][1], fuse.TD * Z[c][2], fuse.densify(G[c], MP, F0[c], Z[c][2])) for c in ids}; LPs = {}; torch.set_num_threads(NPROC)
                fold = np.random.default_rng(0).integers(0, a.folds, len(ids))
                for k in range(a.folds):
                    tr = [c for c, f in zip(ids, fold) if f != k]
                    net = posclf.train_clf(torch.from_numpy(np.concatenate([Z[c][0] for c in tr])), np.concatenate([pos[c] for c in tr]), MP.L, epochs=a.epochs)
                    for c, f in zip(ids, fold):
                        if f == k: LPs[c] = posclf.logprob(net, Z[c][0])
                with Pool(NPROC) as p: res = p.map(dec, [(c, LPs[c]) for c in ids], chunksize=8)
                F1 = {c: (F0[c] if o is None else o) for c, o in zip(ids, res)}
            else:
                ids = [c for c in base.index[base.track == track] if c in FR and c in P.ix and (EMB / f"{c}.npz").exists()]; load(track, ids); F0 = F1 = {c: FR[c] for c in ids}
            for c in ids:
                O["clip_id"].append(c); O["track"].append(track); O["dense"].append(fuse.densify(G[c], MP, F1[c], Z[c][2])); O["dur"].append(Z[c][2]); O["f0"].append(F0[c]); O["f1"].append(F1[c])
            print(track, len(ids), "clips", flush=True)
        np.savez(D / "pos.npz", **{k: np.array(v) for k, v in O.items()}); print("POS_DONE", flush=True); sys.exit()
    z = np.load(D / "pos.npz", allow_pickle=True); trk = np.array([str(t) for t in z["track"]]); cid = np.array([str(c) for c in z["clip_id"]])
    if SIM: tel = load_telemetry()
    else: out = pd.read_csv(a.base).set_index("clip_id")
    FO = {}
    for track in TRACKS:
        MP = dr.Map(track); m = trk == track; ids = list(cid[m]); F0 = dict(zip(ids, z["f0"][m])); F1 = dict(zip(ids, z["f1"][m])); load(track, ids)
        have = [c for c in ids if (D / "lp" / f"{c}.npz").exists()]
        with Pool(NPROC) as p: res = p.map(dec2, have, chunksize=8)
        FN = dict(F1); FL = dict(F1); FH = dict(F1)
        for c, (f, fl, fh) in zip(have, res):
            if f is not None: FN[c] = f; FL[c] = fl; FH[c] = fh
        FP = {}
        if a.prof:
            with Pool(NPROC) as p: dn = p.map(dense, have, chunksize=8)
            PROF = pseudo_prof(dn, MP); print("    profile: median speed", round(float(np.median(PROF[0])), 1), "m/s | median relative spread", round(float(np.median(PROF[1])), 3), flush=True)
            for se in a.prof:
                SE = se
                with Pool(NPROC) as p: r3 = p.map(dec3, have, chunksize=8)
                FP[se] = dict(FH); FP[se].update({c: f for c, f in zip(have, r3) if f is not None})
            if not SIM: FL = FP[a.prof[0]]
        FE = FA = FB = None
        if a.pairs:
            split = "train" if SIM else "validation"; NF = {c: len(np.load(f"data/pix50/{split}/{c}.npz")["desc"]) for c in have}; od = np.argsort(KT)
            with Pool(NPROC) as p: ds = p.map(dense50, [(c, NF[c]) for c in have], chunksize=8)
            DS = {c: x for c, x in zip(have, ds) if x is not None}; pf = Path(a.pairs) / f"{track}_{'tt' if SIM else 'vv'}.csv"; pr = pd.read_csv(pf) if pf.exists() else pd.DataFrame(columns=["q", "r", "d", "lo", "hi", "sim"]); pr = pr[(pr.sim >= 0.985) & pr.q.isin(DS) & pr.r.isin(DS)]; PQ = {}
            for r_ in pr.itertuples(): PQ.setdefault(r_.q, set()).add((r_.r, int(r_.d), int(r_.lo), int(r_.hi))); PQ.setdefault(r_.r, set()).add((r_.q, -int(r_.d), int(r_.lo + r_.d), int(r_.hi + r_.d)))
            FE, FA, FB = dict(FH), dict(FH), dict(FH); nA = 0
            for c, own in DS.items():
                n = len(own) - 1; x = KT * n; i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, n); w = x - i0; so = (1 - w) * own[i0] + w * own[i1]; R = np.full(n + 1, np.nan); SUM = own.copy(); CNT = np.ones(n + 1)
                for r2, d, lo, hi in sorted(PQ.get(c, ()), key=lambda p_: -len(DS[p_[0]])):
                    o2 = DS[r2]; i = np.arange(max(lo, 0), min(hi + 1, n + 1)); i = i[(i + d >= 0) & (i + d < len(o2))]; SUM[i] += o2[i + d]; CNT[i] += 1
                    if len(o2) > len(own) or (len(o2) == len(own) and r2 < c): m = np.isnan(R[i]); R[i[m]] = o2[i[m] + d]
                M_ = SUM / CNT; sb = (1 - w) * M_[i0] + w * M_[i1]; cov = ~np.isnan(R[i0]) & ~np.isnan(R[i1]); sa = so.copy()
                if cov.any():
                    ra = (1 - w) * np.nan_to_num(R[i0]) + w * np.nan_to_num(R[i1]); nA += 1
                    for k in np.where(~cov)[0]:
                        j = np.where(cov)[0][np.argmin(np.abs(x[cov] - x[k]))]; sa[k] = so[k] + (ra[j] - so[j])
                    sa[cov] = ra[cov]
                for Fd, s_ in ((FE, so), (FA, sa), (FB, sb)):
                    s_ = np.clip(s_, 0, MP.L); s_[od] = np.maximum.accumulate(s_[od]); Fd[c] = MP.frac(s_)
            print("    pairs:", len(pr), "links |", len(PQ), "clips with a partner |", nA, "clips take a longer clip's placement", flush=True)
            if not SIM: FL = {"E": FE, "A": FA, "B": FB}[a.pick]
        mv = np.array([abs(float(MP.s_of_frac(FL[c][0]) - MP.s_of_frac(F1[c][0]))) for c in ids])
        print(track, len(ids), "clips,", len(have), "with predictions | start moved median", round(float(np.median(mv)), 1), "m, >50 m:", round(float((mv > 50).mean()), 3), flush=True)
        if SIM:
            g = dict(tuple(tel[tel.clip_id.isin(set(ids))].groupby("clip_id")))
            for name, F in (("map matching", F0), ("mlp round", F1), ("net", FN), ("net_loc", FL), ("net_hmm", FH), *([("hmm + end time", FE), ("pair: longest", FA), ("pair: mean", FB)] if a.pairs else []), *[(f"net_prof se{se:g}", FP[se]) for se in a.prof], ("net_loc+mlp avg", {c: (FL[c] + F1[c]) / 2 if abs(float(MP.s_of_frac(FL[c][0]) - MP.s_of_frac(F1[c][0]))) < 40 else FL[c] for c in ids})):
                print("   ", name.ljust(16), score(ids, g, F), flush=True)
        else:
            for c in ids:
                f = np.clip(FL[c], 0, 1); FO[c] = f; out.loc[c, ["fraction_start", "fraction_end"]] = [float(f[0]), float(max(f[1], f[0]))]
                out.loc[c, metric.PATH_COLS] = MP.xy_at(MP.s_of_frac(f[2:])).ravel()
    if not SIM:
        submission.write(out.reset_index(), a.out); np.savez(Path(a.out).with_suffix(".fracs.npz"), clip_id=np.array(list(FO)), fracs=np.array(list(FO.values()))); print("wrote", a.out)
    print("DECODE_DONE", flush=True)
