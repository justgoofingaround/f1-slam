"""Second label pass, for the clips that still fit their own circuit's classifier badly after relabel.py.
Such a clip moves to the circuit whose map its heading profile fits best (all 24 maps are tried), if that fit is clearly
better than on its current circuit and the circuit is also among the classifier's top two or among its neighbours' labels.
    python scripts/relabel2.py --before submissions/labels_first.csv --base submissions/labels_relabel1.csv --out submissions/labels_relabel2.csv
"""
import argparse, glob, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, posclf, submission
from f1slam.data import NPROC, load_tracks, load_train
ap = argparse.ArgumentParser(); ap.add_argument("--before", help="labels before relabel.py"); ap.add_argument("--base", help="labels after relabel.py"); ap.add_argument("--out")
ap.add_argument("--pred", default="runs/f50b/pred_validation.npz"); ap.add_argument("--val-emb", default="data/emb/validation_e1_280x56_b40"); ap.add_argument("--bad", type=float, default=-3.2)
a = ap.parse_args(); base = pd.read_csv(a.base).set_index("clip_id"); old = pd.read_csv(a.before).set_index("clip_id"); P = dr.Pred(a.pred); vis0 = {}
for f in glob.glob("runs/clfval/fracs_?.npz"):
    z = np.load(f, allow_pickle=True); vis0.update(dict(zip(z["clip_id"], z["vis"])))
# low-fit clips that relabel.py left alone
low = [c for c in base.index if c in vis0 and vis0[c] < a.bad and base.at[c, "track"] == old.at[c, "track"] and c in P.ix]
ALL = sorted(load_tracks()); seen = sorted(load_train().track.unique()); MAPS = {t: dr.Map(t) for t in ALL}; NETS = {t: torch.load(f"runs/clfval/net_{t}.pt", weights_only=False) for t in seen}
nb = np.load("runs/val_nbrs.npz", allow_pickle=True); pos = {c: i for i, c in enumerate(nb["clip_id"])}; lab = base.track.reindex(nb["clip_id"]).to_numpy()
def f(c):
    torch.set_num_threads(1); t, v, w, d_ = P.get(c); G = dr.integrate(t, v, w, d_); z = np.load(Path(a.val_emb) / f"{c}.npz")
    own = {trk: fuse.own_fracs(G, MAPS[trk]) for trk in ALL}; vis = {}
    for trk in seen:
        r = posclf.decode(posclf.logprob(NETS[trk], z["emb"]), z["t_s"], G, MAPS[trk]); vis[trk] = r["vis"] if r else -99
    return {k: (v[1]["cost"], v[0]) for k, v in own.items()}, vis
if __name__ == "__main__":
    __import__("multiprocessing").set_start_method("fork", force=True)      # the workers read globals set below
    print("unresolved low-fit clips", len(low))
    with Pool(NPROC) as p: R = p.map(f, low, chunksize=2)
    out = base.copy(); mv = []
    for c, (own, vis) in zip(low, R):
        cur = base.at[c, "track"]; best = min(own, key=lambda k: own[k][0]); top2 = sorted(vis, key=lambda k: -vis[k])[:2]
        nl = set(lab[nb["idx"][pos[c], :5]][nb["sim"][pos[c], :5] > 0.80])
        if best != cur and own[best][0] < own[cur][0] - 0.03 and own[best][0] < 0.12 and (best in top2 or best in nl):
            mp = MAPS[best]; fr = np.clip(own[best][1], 0, 1); mv.append((cur, best))
            out.at[c, "track"] = best; out.loc[c, ["fraction_start", "fraction_end"]] = [float(fr[0]), float(max(fr[1], fr[0]))]; out.loc[c, metric.PATH_COLS] = mp.xy_at(mp.s_of_frac(fr[2:])).ravel()
    print("second pass relabelled", len(mv))
    if mv: print(pd.Series(mv).value_counts().to_string())
    submission.write(out.reset_index(), a.out); print("wrote", a.out, "| labels changed against --before:", int((out.track != old.track.reindex(out.index)).sum()))
