"""Re-check which circuit each validation clip labelled Miami, Sao Paulo or Dutch (no training clips) belongs to.
Seeds = clips whose ego-motion heading profile clearly fits one unseen map (runs/mapfit_unseen.csv); a linear classifier on the
frozen frame embeddings is trained on the seeds (5-fold by clip for the seeds themselves) and applied to every unseen-labelled clip.
Map fit of the non-seed clips is the independent check. Writes runs/unseen_relabel.csv.
With --base and --labels-out it also writes the corrected labels: only the three kinds of move that the map fit supports
(Sao Paulo -> Dutch, Miami -> Sao Paulo, Dutch -> Sao Paulo) are applied.
    python scripts/unseen_relabel.py --base submissions/labels_circuit.csv --labels-out submissions/labels_final.csv"""
import argparse, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import NPROC
ap = argparse.ArgumentParser(); ap.add_argument("--base", default=""); ap.add_argument("--labels-out", default=""); ap.add_argument("--emb", default="data/emb/validation_e1_280x56_b40"); ap.add_argument("--own", type=float, default=0.09); ap.add_argument("--gap", type=float, default=0.04)
ap.add_argument("--agree", type=int, default=1); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--conf", type=float, default=0.95); ap.add_argument("--out", default="runs/unseen_relabel.csv")
a = ap.parse_args(); torch.manual_seed(0); torch.set_num_threads(NPROC)
U = ["2025_miami", "2025_são_paulo", "2025_dutch"]; C = ["c_" + u for u in U]
d = pd.read_csv("runs/mapfit_unseen.csv"); d = d[d.lab.isin(U)].reset_index(drop=True); cost = d[C].to_numpy(); y0 = d.lab.map({u: i for i, u in enumerate(U)}).to_numpy()
srt = np.sort(cost, 1); fit = cost.argmin(1); seed = (srt[:, 0] < a.own) & (srt[:, 1] - srt[:, 0] > a.gap) & (d.c_2025_saudi_arabian.to_numpy() - srt[:, 0] > a.gap)
if a.agree: seed = (fit == y0) & (seed | (y0 == 2))
print("clips", len(d), "| seeds by map fit:", {u: int((seed & (fit == i)).sum()) for i, u in enumerate(U)}, "| seeds agreeing with current label:", round(float((fit == y0)[seed].mean()), 3), flush=True)
print("seed map vs current label:"); print(pd.crosstab(pd.Series(np.array(U)[fit[seed]], name="map fit"), pd.Series(d.lab[seed].to_numpy(), name="label")).to_string(), flush=True)
E, CI = [], []
for i, c in enumerate(d["clip"]):
    e = np.load(Path(a.emb) / f"{c}.npz")["emb"].astype(np.float32)[::2]; E.append(e); CI.append(np.full(len(e), i))
X = torch.from_numpy(np.concatenate(E)); CI = np.concatenate(CI); X = X / X.norm(dim=1, keepdim=True); n = len(d); fold = np.array([zlib.crc32(c.encode()) % 5 for c in d["clip"]])
def train(mask, lab):
    fm = torch.from_numpy(mask[CI]); x = X[fm]; y = torch.from_numpy(lab[CI])[fm]; w = 1.0 / torch.bincount(y, minlength=3).float().clamp(min=1); w = w / w.sum() * 3
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    for ep in range(12):
        net.train(); p = torch.randperm(len(x))
        for s in range(0, len(x), 1024):
            i = p[s:s + 1024]; loss = torch.nn.functional.cross_entropy(net(x[i]), y[i], weight=w); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
def clipprob(net, mask):
    with torch.no_grad(): lp = torch.log_softmax(net(X), 1).numpy()
    s = np.zeros((n, 3)); np.add.at(s, CI, lp); s = s / np.bincount(CI, minlength=n)[:, None]; s = s * 8.0; p = np.exp(s - s.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
lab = fit.copy(); sd = seed.copy()
for r in range(a.rounds + 1):
    Pm = np.zeros((n, 3))
    for k in range(5):
        net = train(sd & (fold != k), lab); p = clipprob(net, None); Pm[fold == k] = p[fold == k]
    pred = Pm.argmax(1); conf = Pm.max(1)
    print(f"round {r}: seeds {int(sd.sum())} {np.bincount(lab[sd], minlength=3).tolist()} | cross-fitted accuracy on seeds {float((pred == lab)[sd].mean()):.4f} | on original map-fit seeds {float((pred == fit)[seed].mean()):.4f} | predicted counts {np.bincount(pred, minlength=3).tolist()} | changed vs current label {int((pred != y0).sum())}", flush=True)
    if r < a.rounds: sd = seed | (conf > a.conf); lab = np.where(seed, fit, pred)
d["pred"] = np.array(U)[pred]; d["conf"] = conf
for i, u in enumerate(U): d["p_" + u] = Pm[:, i]
d["seed"] = seed
z = np.load("runs/val_nbrs.npz", allow_pickle=True); vid = [str(c) for c in z["clip_id"]]; pos = {c: i for i, c in enumerate(vid)}; row = {c: i for i, c in enumerate(d["clip"])}; dsm = np.zeros(n); nn_ = np.zeros(n, int)
for i, c in enumerate(d["clip"]):
    o, nw = int(y0[i]), int(pred[i]); js = [i] + [row[vid[j]] for j, s in zip(z["idx"][pos[c]], z["sim"][pos[c]]) if s > 0.8 and vid[j] in row]; dsm[i] = float(np.mean(cost[js, nw] - cost[js, o])); nn_[i] = len(js)
    if o == nw:
        alt = [k for k in range(3) if k != o]; dsm[i] = float(np.mean(cost[js, o] - cost[js][:, alt].min(1)))
d["dsm"] = dsm; d["nn"] = nn_; d.to_csv(a.out, index=False)
for (l, p_), x in d[d.pred != d.lab].groupby(["lab", "pred"]): print(f"  {l} -> {p_}: {len(x)} | neighbour-averaged cost new minus old: median {x.dsm.median():.3f}, share < 0: {float((x.dsm < 0).mean()):.2f}, share < -0.02: {float((x.dsm < -0.02).mean()):.2f}")
for u in U: x = d[(d.pred == d.lab) & (d.lab == u)]; print(f"  kept {u}: {len(x)} | neighbour-averaged cost own minus best other: median {x.dsm.median():.3f}, share < 0: {float((x.dsm < 0).mean()):.2f}")
print("current label x classifier:"); print(pd.crosstab(d.lab, d.pred).to_string())
ch = d[(d.pred != d.lab)]; print("changed", len(ch), "| conf quantiles", ch.conf.quantile([.1, .25, .5]).round(3).tolist())
ns = d[~d.seed]
for (l, p_), x in ns[ns.pred != ns.lab].groupby(["lab", "pred"]):
    print(f"  non-seed clips {l} -> {p_}: {len(x)} | median map cost on old map {x['c_' + l].median():.3f}, on new map {x['c_' + p_].median():.3f} | new map fits better: {float((x['c_' + p_] < x['c_' + l]).mean()):.2f}")
for u in U:
    x = ns[(ns.pred == ns.lab) & (ns.lab == u)]; o = [v for v in U if v != u]
    print(f"  non-seed clips kept {u}: {len(x)} | median cost own {x['c_' + u].median():.3f} | own fits better than both others: {float((x['c_' + u] < x[['c_' + v for v in o]].min(axis=1)).mean()):.2f}")
if a.base and a.labels_out:
    b = pd.read_csv(a.base).set_index("clip_id"); ok = {("2025_são_paulo", "2025_dutch"), ("2025_miami", "2025_são_paulo"), ("2025_dutch", "2025_são_paulo")}; n = 0
    for c, l, p_ in zip(d["clip"], d.lab, d.pred):
        if (l, p_) in ok:
            assert b.at[c, "track"] == l; b.at[c, "track"] = p_; n += 1
    b.reset_index().to_csv(a.labels_out, index=False); print("moved", n, "| counts", b.track.value_counts().reindex(U, fill_value=0).to_dict(), "| wrote", a.labels_out)
print("RELABEL_DONE")
