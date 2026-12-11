"""Fix circuit labels using the position classifiers. A clip that fits its own circuit's classifier badly (low mean
log-probability along the best trajectory) or whose nearest validation clips carry another label is re-tested against all
20 seen-circuit classifiers. Clear winners are relabelled; clips that fit no seen circuit go to the unseen circuit whose
map their ego-motion fits best (or that their neighbours carry).
    python scripts/relabel.py --base submissions/labels_first.csv --out submissions/labels_relabel1.csv
Needs runs/clfval (predict_clf.py) and runs/val_nbrs.npz (val_neighbours.py).
"""
import argparse, glob, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, posclf, submission
from f1slam.data import NPROC, load_train
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--out"); ap.add_argument("--pred", default="runs/f50b/pred_validation.npz")
ap.add_argument("--val-emb", default="data/emb/validation_e1_280x56_b40"); ap.add_argument("--bad", type=float, default=-3.2); ap.add_argument("--good", type=float, default=-2.6)
a = ap.parse_args(); base = pd.read_csv(a.base).set_index("clip_id"); P = dr.Pred(a.pred); seen = sorted(load_train().track.unique()); UNSEEN = ["2025_miami", "2025_são_paulo", "2025_dutch"]
vis = {}
for f in glob.glob("runs/clfval/fracs_?.npz"):
    z = np.load(f, allow_pickle=True); vis.update(dict(zip(z["clip_id"], z["vis"])))
nb = np.load("runs/val_nbrs.npz", allow_pickle=True); ids = nb["clip_id"]; lab = base.track.reindex(ids).to_numpy(); pos = {c: i for i, c in enumerate(ids)}
ok = nb["sim"][:, :5] > 0.80; same = (lab[nb["idx"][:, :5]] == lab[:, None]) & ok; dis = (ok.sum(1) >= 2) & (same.sum(1) < ok.sum(1) / 2)
sus = [c for c in ids if c in P.ix and ((c in vis and vis[c] < a.bad) or dis[pos[c]])]
print("suspects", len(sus), "| low fit", sum(1 for c in sus if c in vis and vis[c] < a.bad), "| neighbour disagreement", int(sum(dis[pos[c]] for c in sus)), flush=True)
MAPS = {t: dr.Map(t) for t in seen + UNSEEN}; NETS = {t: torch.load(f"runs/clfval/net_{t}.pt", weights_only=False) for t in seen}
def test(c):
    torch.set_num_threads(1); z = np.load(Path(a.val_emb) / f"{c}.npz"); t, v, w, d_ = P.get(c); G = dr.integrate(t, v, w, d_); dur = float(z["duration"]); res = {}
    for trk in seen:
        r = posclf.decode(posclf.logprob(NETS[trk], z["emb"]), z["t_s"], G, MAPS[trk])
        if r: res[trk] = (r["vis"], MAPS[trk].frac(np.clip(r["s0"] + r["scale"] * np.interp(fuse.KT * dur, G["tt"], G["dist"]), 0, MAPS[trk].L)))
    un = {}
    for trk in UNSEEN:
        f, r = fuse.own_fracs(G, MAPS[trk]); un[trk] = (r["cost"], f)
    return res, un
if __name__ == "__main__":
    __import__("multiprocessing").set_start_method("fork", force=True)      # the workers read globals set below
    with Pool(NPROC) as p: R = p.map(test, sus, chunksize=4)
    out = base.copy(); moves = []
    for c, (res, un) in zip(sus, R):
        cur = base.at[c, "track"]; best = max(res, key=lambda k: res[k][0]); bv = res[best][0]; cv = res[cur][0] if cur in res else None
        nl = lab[nb["idx"][pos[c], :5]][nb["sim"][pos[c], :5] > 0.80]; maj = pd.Series(nl).mode()[0] if len(nl) else None
        new = None
        if best != cur and bv > a.good and (cv is None or bv > cv + 0.6) and (cur in seen or maj == best):
            new, fr = best, res[best][1]
        elif cur in seen and cv < -3.5 and bv < -3.0:
            new = maj if maj in UNSEEN else min(un, key=lambda k: un[k][0]); fr = un[new][1]
        if new is None: continue
        moves.append(dict(clip=c, old=cur, new=new, cur_fit=cv, best_seen_fit=bv, nbr=maj)); mp = MAPS[new]; fr = np.clip(fr, 0, 1)
        out.at[c, "track"] = new; out.loc[c, ["fraction_start", "fraction_end"]] = [float(fr[0]), float(max(fr[1], fr[0]))]; out.loc[c, metric.PATH_COLS] = mp.xy_at(mp.s_of_frac(fr[2:])).ravel()
    m = pd.DataFrame(moves); print("relabelled", len(m)); print(m.groupby(["old", "new"]).size().sort_values(ascending=False).to_string())
    print("agrees with neighbours' label:", round(float((m.new == m.nbr).mean()), 3), "| neighbours had the old label:", round(float((m.old == m.nbr).mean()), 3))
    m.to_csv(Path(a.out).with_suffix(".relabel.csv"), index=False); submission.write(out.reset_index(), a.out); print("wrote", a.out)
