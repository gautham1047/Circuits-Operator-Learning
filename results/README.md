# Placement controls

Peak temperature rise (K, sublayered solver) at +4% wirelength over the wirelength-only baseline, linearly interpolated
between runs. 25 mm, 300 W package; ISPD circuits use synthetic module power (pattern 1; adaptec1 is the mean of patterns 1-4),
JPEG uses OpenROAD's per-gate estimate.

| Design | Baseline | Spreading | Area-plus-power charge | Power-only inflation | Thermal inflation |
|---|---|---|---|---|---|
| adaptec1 | 51.8 | 46.3 | 41.9 | 38.7 | 38.0 |
| adaptec2 | 56.6 | 52.3 | 45.9 | 49.2 | 49.9 |
| adaptec3 | 52.6 | 49.7 | 42.9 | 45.7 | 46.5 |
| adaptec4 | 55.7 | 49.7 | 46.1 | 45.8 | 47.0 |
| bigblue1 | 60.1 | 56.7 | 50.6 | 42.4 | 45.1 |
| bigblue2 | 51.1 | 46.9 | 41.0 | 38.9 | 37.9 |
| JPEG, 50% full | 38.7 | 36.9 | 36.5 | 35.6 | 34.6 |

- Thermal minus power-only over the six ISPD circuits: +0.6 K (standard error 0.6), thermal ahead on two.
- Repeats with other placer seeds move a peak by 0.15 K (standard deviation), so circuits differ far more than runs do.
- Power-only got one or two extra settings on adaptec1-3 and bigblue1, and 8 on JPEG, which favours it slightly.
- Not run: bigblue3 and bigblue4.

Two settings that spoiled the first version of these results:
- Three inflation rounds need more than DREAMPlace's 1000 iterations; `--inflate` now allows 3000.
- JPEG needs a 256 x 256 density grid. At 512 x 512 the bins are smaller than the cells and spreading never converges.

`placement_controls.csv` holds every run (`status` marks four that did not converge and are left out of the table);
`analysis/` holds the run list, the queue and the scripts. They read DREAMPlace run directories, not the CSV.
