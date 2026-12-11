"""Move the end position of clips on circuits with training clips forward by a fixed distance.
Clips that share frames with a training clip give exact positions (predict_overlap.py); against those, the decoded end
positions were about 1.4 m short at the median. Clips that predict_overlap.py touched are left alone, and so are the three
circuits without training clips.
    python scripts/end_shift.py --base submissions/seen_overlap.csv --overlap submissions/seen_overlap.overlap.csv --metres 1.5 --out submissions/seen_final.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, submission
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--overlap"); ap.add_argument("--metres", type=float, default=1.5); ap.add_argument("--out")
a = ap.parse_args(); y = pd.read_csv(a.overlap); c = pd.read_csv(a.base).set_index("clip_id")
print("exact minus decoded, m | end median", round(float(y.d1.median()), 2), "| start median", round(float(y.d0.median()), 2))
U = ["2025_miami", "2025_são_paulo", "2025_dutch"]; touched = set(y["clip"]); n = 0
for tk in c.track.unique():
    if tk in U: continue
    L = dr.Map(tk).L; m = (c.track == tk) & ~c.index.isin(touched); c.loc[m, "fraction_end"] = np.minimum(c.loc[m, "fraction_end"] + a.metres / L, 1.0); n += int(m.sum())
submission.write(c.reset_index(), a.out); print("end moved +", a.metres, "m on", n, "clips | wrote", a.out)
