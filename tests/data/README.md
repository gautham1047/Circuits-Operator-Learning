# Test fixtures from HotSpot

- `ev6.flp`: the EV6 floorplan from HotSpot's `examples/example1`.
- `ev6_gcc_mean.ptrace`: the mean of the 100 power rows in `examples/example1/gcc.ptrace`.
- `hotspot_ev6_die_64.npy`: HotSpot's steady die-layer temperatures (kelvin, 64x64,
  row 0 = bottom of the die) from:

      hotspot -c example.config -f ev6.flp -p ev6_gcc_mean.ptrace \
              -materials_file example.materials -model_type grid \
              -grid_rows 64 -grid_cols 64 -grid_steady_file avg.grid.steady

  built from https://github.com/uvahotspot/HotSpot (master, December 2026).

HotSpot is Copyright (c) 2003-2015 University of Virginia, distributed under
the license in its repository; these files are derived from its examples.
