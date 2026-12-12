# Migrating SpatialMap spike maps

New `SpatialMap` instances with spike trains smooth spike counts and
occupancy separately, then divide. Bins with more observation time carry
more weight. A bin with no direct observations can receive an estimate
from its neighbors. Without any support in the smoothing window, the rate
is zero at the default background floor.

| Spike map option | Previous | New |
| --- | ---: | ---: |
| `s_binsize` | 3 | 3 |
| `tuning_curve_sigma` | 3 | 5 |
| `smooth_before_division` | False | True |
| `min_duration` (seconds) | 0.05 | 0 |
| `interpolate_dwell` | False | False |
| `mask_after_smoothing` | False | False |

Bin size and Gaussian sigma use the position coordinates' units. Set
per-axis widths for mixed units or categorical axes. For example, use
`tuning_curve_sigma=[5, 0, 0]` for position, direction and trial number.
Continuous signals retain the previous defaults. Direct calls to
`NDimensionalBinner.create_nd_tuning_curve` also retain their previous defaults.

## Reproduce previous results

Keep any settings you already specified. For omitted arguments, explicitly
supply the old values when reproducing prior analyses.

```python
from neuro_py.tuning.maps import SpatialMap

previous = SpatialMap(
    pos, st, tuning_curve_sigma=3, min_duration=0.05, smooth_before_division=False
)
```

Recompute derived fields, spatial information and shuffle statistics together
when switching estimators. The smoothing change can affect significance.
Stored maps keep their original settings.

## Inspect spatial support

- `occupancy` gives unsmoothed dwell in seconds.
- `occupancy_mask` identifies directly occupied bins meeting the raw dwell cutoff.
- `smoothed_occupancy` gives local dwell after applying the configured kernel.
  It is the denominator of the new default estimate. Small values indicate
  limited support. They are not confidence intervals.

Setting a positive `min_duration` with the new smoothing order applies the raw
dwell cutoff after division. This can remove predictions in bins that have
nearby support. To omit unvisited bins in a plot without changing the rates,
use `np.where(spatial.occupancy_mask, spatial.ratemap, np.nan)`.
To zero invalid outputs even with a positive background floor, pass
`mask_after_smoothing=True`.

## Why these defaults

Three-block temporal cross-validation on 18 behavioral epochs across eight
animals compared 1,920 settings. The mean held-out Poisson log-likelihood
gain over a constant rate rose from 0.531 to 0.677 bits per spike. The best
grid point scored 0.680 with 1 cm bins, interpolated dwell and 5 cm sigma.
The new defaults keep the existing 3 cm resolution and sampled dwell.

The gains varied by environment. Linear tracks showed little average change,
and decoding improvements were modest. The sweep tested 1D and 2D hippocampal
recordings. Check widths for other systems and for mazes where Euclidean
smoothing can cross barriers.

Run `python tools/benchmark_spatial_map_defaults.py` from an installed checkout
for a seeded comparison, or supply an epoch NPZ as described in the script.
It compares the two estimators on held-out time blocks using a common
0.01 Hz scoring floor. The original recordings are not bundled.
