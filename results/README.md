# Placement controls

`placement_controls.csv`: every DREAMPlace run of the control experiment (HPWL and peak temperature rise in K, scored with the
sublayered solver). One run per setting. adaptec1 uses synthetic module power, pattern 0 was used for tuning and patterns 1-4
for confirmation. JPEG uses OpenROAD's estimated per-gate power, stretched to the same 25 mm package.

`equal_wirelength.py`: helper that interpolates each method's lowest peak at a given extra wirelength over the baseline
(reads DREAMPlace run directories, not the CSV).

JPEG power-only inflation had 8 extra settings tuned on JPEG itself.
