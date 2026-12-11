"""Validation predictions on seen circuits with the position classifier (f1slam/posclf.py).
    python scripts/predict_clf.py --base submissions/labels_first.csv --tracks a,b --tag _a     # writes runs/clfval/net_<track>.pt and fracs_a.npz
The final pipeline uses the saved classifiers and the fit value "vis" of each clip (relabel.py, relabel2.py).
--merge writes the placements into a submission file; that file is not used further.
"""
import argparse, glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, posclf, submission
from f1slam.data import NPROC, load_telemetry, load_train

ap = argparse.ArgumentParser(); ap.add_argument("--tracks", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--merge", action="store_true")
ap.add_argument("--base", default="submissions/labels_first.csv"); ap.add_argument("--out", default="submissions/clf.csv"); ap.add_argument("--pred", default="runs/f50b/pred_validation.npz")
ap.add_argument("--lp-dir", default="", help="posnet log-probabilities per clip"); ap.add_argument("--mix", type=float, default=0.5, help="weight of posnet against the MLP")
ap.add_argument("--local", action="store_true", help="re-locate each scored time from the frames around it (posclf.decode_local)")
ap.add_argument("--head-w", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--dir", default="runs/clfval")
ap.add_argument("--train-emb", default="data/emb/train_e1_280x56_b40"); ap.add_argument("--val-emb", default="data/emb/validation_e1_280x56_b40")
a = ap.parse_args(); base = pd.read_csv(a.base).set_index("clip_id"); Path(a.dir).mkdir(parents=True, exist_ok=True)
if a.merge:
    out = base.copy(); n = 0; info = []; MAPS = {}
    for f in sorted(glob.glob(f"{a.dir}/fracs_*.npz")):
        z = np.load(f, allow_pickle=True)
        for c, fr, mg, vis in zip(z["clip_id"], z["fracs"], z["margin"], z["vis"]):
            trk = base.at[c, "track"]
            if trk not in MAPS: MAPS[trk] = dr.Map(trk)
            mp = MAPS[trk]
            fr = np.clip(fr, 0, 1); old = float(base.at[c, "fraction_start"])
            out.loc[c, ["fraction_start", "fraction_end"]] = [float(fr[0]), float(max(fr[1], fr[0]))]
            out.loc[c, metric.PATH_COLS] = mp.xy_at(mp.s_of_frac(fr[2:])).ravel(); n += 1
            info.append(dict(track=base.at[c, "track"], moved=abs(fr[0] - old) * mp.L, margin=mg, vis=vis))
    submission.write(out.reset_index(), a.out); d = pd.DataFrame(info)
    print("replaced", n, "clips; wrote", a.out)
    print(d.groupby("track").agg(n=("moved", "size"), moved_med=("moved", "median"), moved_gt50=("moved", lambda x: (x > 50).mean()), margin_med=("margin", "median"), vis=("vis", "median")).round(3).to_string())
    sys.exit()
torch.set_num_threads(NPROC); train = load_train(); tel = load_telemetry(); P = dr.Pred(a.pred); t0 = time.time()
ids_o, fr_o, mg_o, vis_o = [], [], [], []
for track in a.tracks.split(","):
    mp = dr.Map(track); ids = train.clip_id[train.track == track].to_numpy(); g = dict(tuple(tel[tel.clip_id.isin(set(ids))].groupby("clip_id"))); em, pos = [], []
    for c in ids:
        z = np.load(Path(a.train_emb) / f"{c}.npz"); em.append(z["emb"].astype(np.float32)); pos.append(mp.s_of_frac(np.interp(z["t_s"], g[c].t_s.to_numpy(), g[c].track_fraction.to_numpy())))
    net = posclf.train_clf(torch.from_numpy(np.concatenate(em)), np.concatenate(pos), mp.L, epochs=a.epochs); torch.save(net, f"{a.dir}/net_{track}.pt")
    k = 0; nmix = 0
    for c in base.index[base.track == track]:
        f = Path(a.val_emb) / f"{c}.npz"
        if not f.exists() or c not in P.ix: continue
        z = np.load(f); t, v, w, d_ = P.get(c); G = dr.integrate(t, v, w, d_); dur = float(z["duration"])
        LP = posclf.logprob(net, z["emb"]); f2 = Path(a.lp_dir) / f"{c}.npz" if a.lp_dir else None
        if f2 is not None and f2.exists():
            LN = np.load(f2)["lp"].astype(np.float32)
            if LN.shape == LP.shape: LP = a.mix * LN + (1 - a.mix) * LP; nmix += 1
        r = posclf.decode(LP, z["t_s"], G, mp, head_w=a.head_w)
        if r is None: continue
        fr = mp.frac(np.clip(r["s0"] + r["scale"] * np.interp(fuse.KT * dur, G["tt"], G["dist"]), 0, mp.L))
        if a.local:
            fr = mp.frac(np.clip(posclf.decode_local(LP, z["t_s"], G, mp, r, fuse.KT * dur, half=2.0, reach=25.0), 0, mp.L)); fr[1] = max(fr[1], fr[0])
        ids_o.append(c); fr_o.append(fr); mg_o.append(r["margin"]); vis_o.append(r["vis"]); k += 1
    print(track, len(ids), "train clips,", k, "validation clips,", nmix, "with posnet,", f"{time.time()-t0:.0f}s", flush=True)
np.savez(f"{a.dir}/fracs{a.tag}.npz", clip_id=np.array(ids_o), fracs=np.array(fr_o), margin=np.array(mg_o), vis=np.array(vis_o))
