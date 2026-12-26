# Track generator

**base map** (`../base_maps/<class>/<name>/`) → random modifications (`modifiers.py`, `obstacles.py`) → checks (`validate.py`: one closed road, wide
enough, a slow car gets around) → **map instance**. Instances that fail a check are redrawn, so every returned map is drivable.

## Use

```bash
python -m RandomizedSimulator.track_generator.sampler --n 1000 --workers 8 --out DIR [--spec my_tracks.yaml] [--seed 0]
```
```python
from RandomizedSimulator.track_generator.sampler import Sampler
s = Sampler("RandomizedSimulator/config/tracks.yaml", workers=8)
maps = s.sample(1000, seed=0)                    # TrackMap objects: .grid (occupancy), .C (centerline), .obstacles, .meta
infos = s.sample(1000, seed=0, out_dir="DIR")    # gym map folders: <name>.png/.yaml, centerline.csv, <name>_wp.csv, meta.json
```
The same seed and config give the same maps. `meta["params"]` says which modifications a map got.

## Configure: `../config/tracks.yaml`

| section | what it sets |
|---|---|
| `base.sources` | **distribution over the base map classes** (share per class, 0 = never); `exclude` holds maps out for testing |
| `scale` | target length and road width of the maps |
| `affine`, `reverse_p` | stretch, rotation, mirroring; driving direction |
| `widths` | width changes along the road: `width_profile`, `bottleneck`, `open_area`, `funnel` |
| `raster` | changes of the walls: `corner_rounding`, `elastic` (warp), `roughness`, `wall_wobble`, `twist` |
| `walls` | doorways and niches |
| `obstacles` | probability, number, types and sizes |
| `constraints` | smallest passage, length limits |

`p` is the probability of a modification, `[lo, hi]` the range its strength is drawn from. `../config/tracks_training.yaml` is an example of a broader
distribution (additional `tight` and `broad` regimes).

See what a config does:
```bash
python -m RandomizedSimulator.track_generator.contact_sheet sample --n 48 --spec my_tracks.yaml sheet.png    # random instances
python -m RandomizedSimulator.track_generator.contact_sheet base base.png                                   # all base maps
python -m RandomizedSimulator.track_generator.preview_transforms --n 12 --only elastic,box                   # one modification at a time
```

## Base maps

Classes: `real` (scanned race tracks), `circuit` (race circuits), `claude` (hand-designed, `drawn/claude/*.png`), and generated ones (`generators.py`):
`oai`, `spline`, `pieces`, `rectilinear`, `maze`, `treewrap`, `spiral`, `twisted`, `blob`, `compact`.

**Add your own map**: draw it black (wall) on white (road) as `drawn/<name>.png`, or put a gym map folder into `utilities/maps`, then rebuild:
```bash
python -m RandomizedSimulator.track_generator.build_base --quota 100 --out my_base_maps
```
and use it with `base.root: my_base_maps` in the config (or `--root`). `build_base` recreates every class. The downloaded sources (race circuits, maps of
other repositories, see `../base_maps/SOURCES.md`) are not part of this repository; put them into `track_generator/external/` if they should be included.
