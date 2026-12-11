"""Label fixes from the image position model used as a circuit classifier.
posnet.py circuits gives, per validation clip, the mean log-probability of each of the 20 train circuits. A clip moves to
another train circuit when that circuit's value is above --conf (a typical clip of a train circuit sits near -0.002, a
typical clip of a circuit without training clips near -2.2, with almost nothing in between).
    python scripts/circuit_relabel.py --circuits runs/pnfull/val_circuits.npz --base submissions/labels_relabel2.csv --out submissions/labels_circuit.csv
The position columns of moved clips are left as they are; every row is placed again later.
"""
import argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--circuits"); ap.add_argument("--base"); ap.add_argument("--out"); ap.add_argument("--conf", type=float, default=-0.05)
a = ap.parse_args(); z = np.load(a.circuits, allow_pickle=True); T = [str(t) for t in z["tracks"]]; lp = z["logp"]; ids = [str(c) for c in z["clip_id"]]
b = pd.read_csv(a.base).set_index("clip_id"); lab = b.track.reindex(ids).to_numpy()
d = pd.DataFrame(dict(lab=lab, best=np.array(T)[lp.argmax(1)], conf=lp.max(1)), index=ids); seen = np.isin(lab, T)
print("clips labelled with a train circuit:", int(seen.sum()), "| model agrees with the label:", round(float((d.best[seen] == d.lab[seen]).mean()), 4))
ch = d[(d.conf > a.conf) & (d.best != d.lab)]
print("label changes", len(ch))
if len(ch): print(ch.groupby(["lab", "best"]).size().sort_values(ascending=False).to_string())
b.loc[ch.index, "track"] = ch.best.values; b.reset_index().to_csv(a.out, index=False); print("wrote", a.out)
