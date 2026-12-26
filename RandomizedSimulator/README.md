# RandomizedSimulator: random maps, random cars, realistic state estimates

The parts of the thesis that make the simulation varied and close to the physical car. Three independent packages:

| folder | what it does | config |
|---|---|---|
| `track_generator/` | takes a base map and modifies it (stretch, bottlenecks, warping, wall noise, obstacles, ...): new, checked, drivable maps | `config/tracks.yaml` |
| `vehicle_model/` | batched JAX car model: Pacejka plus delay, servo, motor, friction and tire disturbances (`disturbances.yaml`), and what the car's state estimate and lidar report (`observation.yaml`) | `config/disturbances.yaml`, `config/observation.yaml` |
| `identification/` | fits the car model to recordings of the physical car (how the ranges in `config/` were found) | – |

`base_maps/` holds 134 base maps (`index.json` lists them), `config/` everything that is meant to be changed. The files in `config/` are the ones used
in the thesis; copy one, change it, and pass its path instead of editing the original.

Run everything from the repository root, with an environment that has numpy, scipy, numba, opencv, shapely, scikit-image, pillow, pyyaml, matplotlib
and (car model) jax:

```bash
# 100 random maps as gym map folders
python -m RandomizedSimulator.track_generator.sampler --n 100 --workers 8 --out RandomizedSimulator/maps
# 64 randomly disturbed cars driving the same commands for 10 s
python -m RandomizedSimulator.vehicle_model.simulate --n 64 --seconds 10 --out episodes.npz --plot episodes.png
```

A map in `RandomizedSimulator/maps` can be driven in the gym directly: `python run.py --MAP_NAME inst_1226144109`.

Details: [track_generator/README.md](track_generator/README.md), [vehicle_model/README.md](vehicle_model/README.md),
[identification/README.md](identification/README.md). Origin and licenses of the base maps: [base_maps/SOURCES.md](base_maps/SOURCES.md).
