"""Write a submission from a self-training position file: the three circuits without training clips take the placements
stored under --key in the position file, everything else stays as in --base.
--shift <circuit>=<seconds> moves every clip of that circuit along the lap by that time x the clip's own local speed.
--add <x.fracs.npz> first stores the fractions of that file in the position file under --key (clips it does not hold keep f1).
    python scripts/pos2sub.py --base submissions/seen_final.csv --pos runs/stn_val/pos.npz --add submissions/unseen_decoded.fracs.npz --key fc --shift 2025_miami=0.3 --out submissions/submission.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, submission
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--pos"); ap.add_argument("--key", default="f1"); ap.add_argument("--shift", nargs="*", default=[]); ap.add_argument("--add", default=""); ap.add_argument("--out")
a = ap.parse_args(); out = pd.read_csv(a.base).set_index("clip_id"); z = np.load(a.pos, allow_pickle=True); z = {k: z[k] for k in z.files}
if a.add:
    f = np.load(a.add, allow_pickle=True); FC = dict(zip([str(c) for c in f["clip_id"]], f["fracs"])); z[a.key] = np.array([FC.get(str(c), z["f1"][i]) for i, c in enumerate(z["clip_id"])])
KT = fuse.KT; o = np.argsort(KT); SH = {s.split("=")[0]: float(s.split("=")[1]) for s in a.shift}
cid = np.array([str(c) for c in z["clip_id"]]); trk = np.array([str(t) for t in z["track"]]); FR = {}
for track in sorted(set(trk)):
    MP = dr.Map(track); m = trk == track; dt = SH.get(track, 0.0); mv = []; d0 = []; dsp = []
    for c, f, dur in zip(cid[m], z[a.key][m], z["dur"][m]):
        assert out.at[c, "track"] == track
        s = MP.s_of_frac(np.asarray(f, float))
        if dt:
            v = np.empty(8); v[o] = np.clip(np.gradient(s[o], KT[o] * float(dur)), 5, 110); s = np.clip(s + dt * v, 0, MP.L); mv.append(float(np.median(dt * v)))
        f2 = MP.frac(s); f2[1] = max(f2[1], f2[0]); FR[c] = f2
        d0.append((f2[0] - out.at[c, "fraction_start"]) * MP.L); dsp.append(((f2[1] - f2[0]) - (out.at[c, "fraction_end"] - out.at[c, "fraction_start"])) * MP.L)
        out.loc[c, ["fraction_start", "fraction_end"]] = [float(f2[0]), float(f2[1])]; out.loc[c, metric.PATH_COLS] = MP.xy_at(MP.s_of_frac(f2[2:])).ravel()
    d0 = np.array(d0); dsp = np.array(dsp)
    print(track, int(m.sum()), "of", int((out.track == track).sum()), "clips | shift s", dt, "| vs base: start moved median", round(float(np.median(d0)), 1), "abs median", round(float(np.median(np.abs(d0))), 1), ">50 m", round(float((np.abs(d0) > 50).mean()), 3), "| span change median", round(float(np.median(dsp)), 1), "abs", round(float(np.median(np.abs(dsp))), 1), flush=True)
submission.write(out.reset_index(), a.out); np.savez(a.out.replace(".csv", ".fracs.npz"), clip_id=np.array(list(FR)), fracs=np.array(list(FR.values()))); print("wrote", a.out)
