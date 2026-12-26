# IPZ20: same drawing as grid4.py, from the IPZ20 map (map_server pgm) and the joined recording
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from scipy import ndimage
import numpy as np
import ipz20_rec
rec20, _ = ipz20_rec.load()
rec = {k: rec20[k] for k in ("x", "y")}
MAPD = os.path.join("..", "..", "AnalyseData", "PhysicalData", "2026_01_16", "IPZ20")
pgm = plt.imread(os.path.join(MAPD, "IPZ20.pgm")).astype(float)
pgm = pgm / pgm.max() if pgm.max() > 1 else pgm
occ = np.flipud(np.where(np.abs(pgm - 205 / 255) < 0.02, -1, (1 - pgm) * 100))   # row 0 = lowest y, as bag map_data
grid, res, (ox, oy) = occ, 0.05, (-7.67, -1.19)
HE = 50
starts = np.array([int(round(float(os.environ["DATA_LOOP_T0"]) / 0.04)) + k * HE for k in range(4)])
wall = ndimage.binary_closing(grid >= 65, structure=np.ones((3, 3)))
lab, nl = ndimage.label(wall, structure=np.ones((3, 3)))
wall = np.isin(lab, 1 + np.flatnonzero(ndimage.sum(wall, lab, range(1, nl + 1)) >= 12))
UP = 4
wall_s = ndimage.zoom(ndimage.gaussian_filter(wall.astype(float), 1.0), UP, order=1)
free = (grid >= 0) & (grid <= 25) & ~wall
lab_f, _ = ndimage.label(free)
i0 = int(starts[0])
track = ndimage.binary_closing(lab_f == lab_f[int((rec["y"][i0] - oy) / res), int((rec["x"][i0] - ox) / res)], iterations=2)
track_s = ndimage.zoom(ndimage.gaussian_filter(track.astype(float), 1.2), UP, order=1)
gx = ox + (np.arange(wall_s.shape[1]) + 0.5) * res / UP
gy = oy + (np.arange(wall_s.shape[0]) + 0.5) * res / UP
race = pd.read_csv(os.path.join(MAPD, "IPZ20_wp.csv"))
race.columns = [c.strip().lstrip("#").strip() for c in race.columns]
e0 = int(starts[-1]) + HE
ext = np.arange(e0, min(e0 + 50, len(rec["x"]) - 1))
e1 = int(ext[np.argmin(np.hypot(rec["x"][ext] - rec["x"][i0], rec["y"][ext] - rec["y"][i0]))])
tt = np.arange(i0, e1 + 1)
rr, cc = np.nonzero(track | (wall & ndimage.binary_dilation(track, iterations=8)))
xl = (ox + cc.min() * res - 0.3, ox + cc.max() * res + 0.3)
yl = (oy + rr.min() * res - 0.3, oy + rr.max() * res + 0.3)
WALL, FLOOR, UNKNOWN = "#3d4750", "#ffffff", "#e4e7ea"
REC, PAC, MOD, RACE = "#111111", "#d1495b", "#2a78b5", "#9aa5ad"
