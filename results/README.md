# Placement controls

Peak temperature rise (K, sublayered solver) at +4% wirelength over the wirelength-only baseline, linearly interpolated
between runs. 25 mm, 300 W package; ISPD circuits use synthetic module power (pattern 1; adaptec1 is the mean of patterns 1-4),
JPEG uses OpenROAD's per-gate estimate.

| Design | Baseline | Spreading | Area-plus-power charge | Power-only inflation | Thermal inflation |
|---|---|---|---|---|---|
| adaptec1 | 51.8 | 46.3 | 41.9 | 37.9 | 36.7 |
| adaptec2 | 56.6 | 52.3 | 45.9 | 46.2 | 47.2 |
| adaptec3 | 52.6 | 49.7 | 42.9 | 44.6 | 43.2 |
| adaptec4 | 55.7 | 49.7 | 46.1 | 45.0 | 42.4 |
| bigblue1 | 60.1 | 56.7 | 50.6 | 40.7 | 39.7 |
| bigblue2 | 51.1 | 46.9 | 41.0 | 38.8 | 36.7 |
| JPEG, 50% full | 38.7 | 36.9 | 36.5 | 35.6 | 34.6 |

- Thermal minus power-only over the six ISPD circuits: -1.2 K (standard error 0.5), thermal ahead on five.
- Repeats with other placer seeds move a peak by 0.15 K (standard deviation), so circuits differ far more than runs do.
- An earlier version of this table had the two level. Its thermal runs mostly cost over 5% wirelength, so the value at +4% was
  a straight line from the baseline. Three milder settings per map fixed that.
- Not run: bigblue3 and bigblue4.

## Uneven cooling and lidless packages

Same measure at +4% wirelength, mean of adaptec1 (patterns 1-4 averaged), adaptec2 and bigblue1 (`uneven_cooling.csv`,
cases in `thermal_op/cooling.py`). The local control inflates by power density times each bin's own cooling resistance: it knows the
cooling but not sideways heat flow.

| Case | Baseline | Spreading | Area-plus-power charge | Power-only | Local control | Thermal |
|---|---|---|---|---|---|---|
| Lid, even cooling | 56.2 | 51.8 | 46.1 | 41.6 | - | 41.2 |
| Lid, interface 4x worse on the left 40% | 62.1 | 56.2 | 51.2 | 47.6 | 46.2 | 44.0 |
| No lid, even cooling | 49.9 | 44.4 | 38.5 | 33.0 | 33.0 | 32.5 |
| No lid, coolant warming 15 K left to right | 60.1 | 54.9 | 49.1 | 44.2 | 43.1 | 41.5 |

adaptec2 is the exception under uneven cooling: thermal does not beat power-only there at +4%. The thermal map is given the exact cooling.
The trained operator cannot represent uneven cooling; these runs use the solver.

Two settings that spoiled the first version of these results:
- Three inflation rounds need more than DREAMPlace's 1000 iterations; `--inflate` now allows 3000.
- JPEG needs a 256 x 256 density grid. At 512 x 512 the bins are smaller than the cells and spreading never converges.

`placement_controls.csv` holds every run (`status` marks the six that did not converge and are left out);
`analysis/` holds the run list, the queue and the scripts. They read DREAMPlace run directories, not the CSV.
