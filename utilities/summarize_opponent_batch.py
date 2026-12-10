"""Aggregate a batch of opponent races: collisions / overtakes per configuration (mean ± std over runs).
usage: python utilities/summarize_opponent_batch.py LOG_DIR
LOG_DIR holds captured run.py stdout files named <config>_s<seed>.log."""
import glob, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utilities.plot_opponent_race_comparison import analyse

rows = defaultdict(list)
for log in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    m = re.search(r"Recording started to \./(\S+)\.csv", open(log).read())
    if not m or not os.path.exists(m.group(1) + "_opponent_lut.npz"):
        print("skip (no output):", log); continue
    r = analyse(m.group(1))
    hours = r["t"][-1] / 3600.0
    rows[re.sub(r"_s\d+\.log$", "", os.path.basename(log))].append(
        (len(r["crashes"]), len(r["overt"]), r["kinds"].count("side"), r["kinds"].count("rear"), r["kinds"].count("hit"), hours))
print(f"{'config':16s} runs  collisions/run      overtakes/run   (side/rear/hit totals)")
for cfg, v in sorted(rows.items()):
    a = np.array(v)
    print(f"{cfg:16s} {len(a):4d}  {a[:,0].mean():5.1f} ± {a[:,0].std(ddof=1) if len(a)>1 else 0:4.1f}  {str(a[:,0].astype(int).tolist()):10s}"
          f"  {a[:,1].mean():5.1f} ± {a[:,1].std(ddof=1) if len(a)>1 else 0:4.1f}   ({int(a[:,2].sum())}/{int(a[:,3].sum())}/{int(a[:,4].sum())})")
