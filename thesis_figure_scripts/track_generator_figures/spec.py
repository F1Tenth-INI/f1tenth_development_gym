"""The sampling config of the figure: RandomizedSimulator/config/tracks.yaml with only chosen modifications on."""
import copy

from RandomizedSimulator.track_generator.sampler import load_spec

SPEC = load_spec(None)


def spec_with(on):
    """Default spec with exactly the modifications in ``on`` switched on (probability 1)."""
    s = copy.deepcopy(SPEC)
    s["reverse_p"] = 0.0
    s["affine"].update(p=0.0, rotate=False, reflect_p=0.0)
    for g in ("widths", "raster", "walls"):
        for k in s.get(g, {}):
            s[g][k]["p"] = 1.0 if k in on else 0.0
    s["obstacles"]["p"] = 1.0 if "obstacles" in on else 0.0
    if "affine" in on:
        s["affine"].update(p=1.0, rotate=True, reflect_p=0.5)
    return s
