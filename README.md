# Circuits-Operator-Learning

A neural-operator thermal model for chip placement. The operator maps a die's
power map, material map and heat-sink map to its temperature field, so a
placer can minimize peak temperature with a fast, differentiable model instead
of an FEM solve at every step.

## The operator

Training data comes from a multi-layer package model (die, TIM, copper
spreader, copper sink, then convection to ambient) that matches HotSpot's grid
model on its EV6 example to 0.34 K max error (`scripts/compare_hotspot.py`).
An earlier single-sheet model with an `h` map was off by up to 13 K even with
the best-fit `h`, so it is kept only as a legacy option (`--model sheet`).

| Input | Meaning | Units |
|---|---|---|
| `q(x,y)` | die power density (from a placement or floorplan) | W/m^2 |
| `side` | die side length | m |
| `t_die`, `k_die` | die thickness and conductivity | m, W/(m K) |
| `t_tim`, `k_tim` | thermal interface material | m, W/(m K) |
| `t_spr`, `side_spr` | copper heat spreader | m |
| `t_sink`, `side_sink` | copper heat-sink base | m |
| `r_convec` | sink-to-ambient resistance | K/W |

**Network input**, an `(11, N, N)` tensor: `Q = q / (100 W/cm^2)`, then the ten
package scalars as `log(value / reference)` broadcast to constant planes (also
returned as a separate `(10,)` vector). **Network output**, `(1, N, N)`: die
temperature rise / 10 K. The physics is linear in power, so the loader divides
`Q` and the target by the same per-sample scale `mean(Q)` and predictions are
mapped back exactly. Details are in `thermal_op/package.py`.

## Layout

    thermal_op/
      constants.py        material library and fixed reference scales
      representation.py   ThermalProblem / ThermalSolution, network tensors, normalizer
      layouts.py          random dies: floorplan macros, standard-cell placements,
                          material inclusions and oxide trenches, heat-sink maps, cut-outs
      solver.py           solve(problem, scheme="fvm" | "fem")
      fvm.py              default: cell-centred finite volumes, harmonic-mean conductances
                          (the "heat as a circuit" resistor grid, as in HotSpot)
      fem.py              scikit-fem P1 solver, kept as an independent cross-check
      stack.py            multi-layer package model (die, TIM, spreader, sink), matches
                          HotSpot's grid model; exact adjoint gradients of peak temperature
      package.py          package problems, network tensors, data generation (default)
      real_maps.py        power maps from real placed designs (OpenROAD), multi-block die composition
      placement.py        thermal placement objective: differentiable power raster, exact-solver and
                          FNO backends, block placer (WA wirelength, overlap, legalizer, swap refinement)
      dreamplace_thermal.py  DREAMPlace hooks: thermal-driven cell inflation (recommended) and a
                          thermal objective term; synthetic per-cell power for benchmarks
      soc.py              industry-size dies (10-32 mm): GPU / CPU / accelerator / slicing floorplans
                          with per-tile workloads
      models.py           FNO and U-Net operators (PyTorch)
      train.py            training with checkpoint/resume, kelvin metrics, speed benchmark, export
      gradients.py        exact adjoint gradients as training targets (derivative-informed loss)
      dataset.py          legacy single-sheet dataset generation and loading
    openroad/
      run_designs.sh      place ORFS example designs and dump per-cell power (run in WSL/Ubuntu)
      dump_power.tcl      OpenROAD/OpenSTA script: cell positions + per-cell power -> CSV
    scripts/
      generate_data.py    CLI for dataset generation
      visualize_samples.py
      fem_walkthrough.py  one die through mesh -> solve -> network tensors, as a figure
      compare_hotspot.py  our stack model vs HotSpot on the same floorplan and package
      visualize_real.py   real placed designs and dies composed from them
      train_operator.py   CLI: train, evaluate on held-out sets, benchmark
      add_gradients.py    add adjoint-gradient targets to a dataset (for --grad-weight)
      build_dreamplace.sh build DREAMPlace against current PyTorch / NumPy (patches applied)
      dreamplace_thermal.py  run DREAMPlace (baseline / thermal) and score it with the exact solver
      orfs_power.tcl      per-gate power + placed DEF from an OpenROAD-flow-scripts design (OpenSTA)
      thermal_place_demo.py  thermal-aware block placement on a 25 mm GPU-like die, both backends
    notebooks/
      train_operator.ipynb  Colab: clone, generate data to Drive, train (resumable), push model
      train_gradient.ipynb  Colab: fine-tune on temperatures + exact gradients, before/after table
      train_large_dies.ipynb  Colab: generate industry-size dies, fine-tune on them plus the old data
      train_operator_kaggle.ipynb  the same on Kaggle (output carried between versions)
    tests/test_solver.py  analytic, convergence, energy balance, FVM-vs-FEM and scaling checks
    tests/test_stack.py   HotSpot regression, energy balance, adjoint vs finite differences
    tests/test_package.py dataset round trip, exact power normalization, linearity
    tests/test_real_maps.py OpenROAD dump loading, power conservation, die composition
    tests/test_soc.py     industry-size floorplans, large-die packages
    tests/test_dreamplace_thermal.py adapter tests with a stand-in placement database
    tests/test_placement.py raster, backend gradients vs finite differences, legalizer, swaps

## Setup (Windows, venv)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    pytest -q

## Generate data

    python scripts/generate_data.py --out data/pkg_smoke --n 8 --res 32
    python scripts/generate_data.py --out data/pkg_64 --n 1000 --maps-per-package 8 --res 64

`--n` counts packages. Each package is factored once (about 0.4 s at 64x64)
and then solves `--maps-per-package` power maps in about 15 ms each. Every
sample is reproducible from its package seed and map index.

Load for training:

```python
from thermal_op.package import make_package_torch_dataset
ds = make_package_torch_dataset("data/pkg_64")   # (x, y, scale, params) tuples
```

## Real power maps (OpenROAD)

Build [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
in WSL/Ubuntu (or use the `openroad/orfs` Docker image), then place the example
designs and dump per-cell power:

    ORFS_DIR=~/OpenROAD-flow-scripts OUT=$PWD/data/orfs_maps \
      bash openroad/run_designs.sh nangate45/aes nangate45/ibex nangate45/jpeg nangate45/picorv32
    python scripts/visualize_real.py data/orfs_maps --save real_maps.png
    python scripts/generate_data.py --out data/real_64 --n 500 --maps-per-package 4 --source data/orfs_maps

Each design runs synthesis, floorplan and global + detailed placement (no CTS or
routing). Power is OpenSTA's vectorless estimate (inputs toggle 0.1 per cycle),
so clock-tree power is not included. Switching power is spread over the cells on
each net instead of booked on the driver, which otherwise puts a few percent of
a design's power on one pre-buffering cell. Open designs are single blocks
(0.04 to 0.4 mm on a side), so `--source` composes dies from several of them at
true physical size, rotated and mirrored, plus a leakage floor.

## Train the operator (Colab)

Open `notebooks/train_operator.ipynb` in Colab (File > Open notebook > GitHub),
pick a T4 GPU runtime, add a `GITHUB_TOKEN` secret, and Run all. Data,
checkpoints and results go to `MyDrive/thermal_operator`; rerunning resumes
from the last checkpoint. The last cell pushes `models/<model>/` (weights,
results, plots) to the `trained/<model>` branch.

**Kaggle** (`notebooks/train_operator_kaggle.ipynb`): import it with File > Import
Notebook, set Accelerator to GPU T4 x2 (not P100) and Internet on, add a
`GITHUB_TOKEN` secret, then Save Version > Save & Run All. Data and checkpoints go
to `/kaggle/working/thermal_operator`, which is saved as the version's output; to
continue, add this notebook's own output as an input and run again. Setup steps
are in the notebook's first cell.

**Gradient-aware fine-tune** (`notebooks/train_gradient.ipynb`): a placer follows
the gradient of the smooth peak temperature, so the loss also matches the model's
gradient to the solver's exact adjoint gradient (one extra back-substitution per
die, `scripts/add_gradients.py`). Gradients are taken through the power
normalization, as a placer would see them. Works from another Google account
through a My Drive shortcut to the shared `thermal_operator` folder.

    python scripts/add_gradients.py data/pkg_64 data/pkg_test
    python scripts/train_operator.py --train data/pkg_64 --test syn=data/pkg_test --out runs/fno_grad \
        --init-from runs/fno/best.pt --grad-weight 1.0 --lr 3e-4 --epochs 30

**Industry-size dies** (`notebooks/train_large_dies.ipynb`): the open designs are
at most a few mm across, so 10 to 32 mm dies (a big GPU is about 24 x 31 mm) are
generated as floorplans: GPU tile arrays with an L2 band and edge PHYs, server
CPUs with core/cache tiles, accelerators with large MAC arrays, and random slicing
floorplans. Each compute tile gets an activity (all on, partly idle, a hot cluster,
random throttling), and the die average is 20 to 150 W/cm^2 with the hottest cell
capped at 500 W/cm^2. `--package large` samples lidded packages with solder or
liquid-metal TIM and cooling down to a liquid cold plate (r_convec 0.015 K/W).
At these sizes the 64 x 64 grid (0.15 to 0.5 mm cells) is within 0.6 K of a
128 x 128 solve at the peak, so the grid stays at 64.

    python scripts/generate_data.py --out data/soc_train --n 4000 --maps-per-package 10 --family soc --package large
    python scripts/add_gradients.py data/soc_train

Locally (CPU is slow):

    python scripts/train_operator.py --train data/pkg_64 --out runs/fno --model fno \
        --test real=data/real_64 --epochs 100

## Thermal-aware placement (prototype)

`thermal_op/placement.py` turns block or cell positions into a peak-temperature
objective a placer can add to its loss:

    positions, sizes, powers --PowerRaster--> q (64 x 64) --backend--> theta --> J = logsumexp(beta theta) / beta

`PowerRaster` spreads each cell's power over the bins its footprint overlaps (as
DREAMPlace's density op does), stretching sub-bin cells so gradients are smooth.
The backends are interchangeable: `SolverThermal` (exact; backward is one more
solve because the power-to-temperature operator is symmetric) and
`OperatorThermal` (the trained FNO, through the same power normalization as in
training). Gradients with respect to x, y match finite differences, and the
operator's position gradients are within 2% of the exact ones (cos 0.9999).

`scripts/thermal_place_demo.py` places a 25 mm, ~420 W GPU-like design (36
compute tiles, L2 slices, front end, fixed edge PHYs): wirelength-driven global
placement, legalization, then thermal swap refinement, with every result
checked by the exact solver. Over three seeds the swaps lower the peak rise
from 35.7-36.8 K to 32.8-33.1 K, and wirelength drops too (3-6%); the operator
picks swaps as good as the exact solver's.

    python scripts/thermal_place_demo.py --model models/fno/model.pt --seeds 0 1 2 --save place.png

### In DREAMPlace: thermal-driven density

`thermal_op/dreamplace_thermal.py` plugs the thermal model into DREAMPlace's
routability-driven cell inflation: once global placement has spread, the
temperature map (exact solver or FNO) replaces the routing-congestion map, cells
in bins hotter than a chosen percentile of the map are inflated by
(T / T_pct)^exponent (capped), fillers shrink to keep the total area, and the
density schedule restarts. DREAMPlace's own density force then makes whitespace
where it is hot. (An extra objective term is also available, `--ratio`, but it
lost to plain spreading: the density weight grows by ~10^4 during placement.)

**Update, Dec 29:** the adaptec1 figures below stopped at DREAMPlace's 1000-iteration limit before the third inflation
round finished, so they understate inflation. `results/README.md` has converged runs on six ISPD 2005 circuits. There,
inflating by temperature beats inflating by raw power density by about 1 K, and by about 3 K when cooling is uneven.

On ISPD 2005 adaptec1 (211k cells) mapped to a 25 mm, 300 W die with synthetic
module-level power, against plain spreading (lowering the target density), every
inflation run lies below the spreading trade-off curve in three power patterns:
for example 45.9 -> 35.0 K at +11% HPWL, where spreading reaches 38.4 K at +14%.
The FNO backend gives the same placements' quality as the exact solver (35.0 vs
35.0 K). Each run takes about a minute on 4 CPU cores.

    scripts/build_dreamplace.sh ~/DREAMPlace
    python scripts/dreamplace_thermal.py --dreamplace ~/DREAMPlace/install \
        --config ~/DREAMPlace/install/test/ispd2005/adaptec1.json --out runs/dp/inflate \
        --ratio 0 --inflate --inflate-percentile 75 --inflate-exponent 3 --inflate-max 4 \
        --module-cells 20000 --activity 0.05 10 [--model models/fno/model.pt]

Bookshelf benchmarks go in `~/DREAMPlace/install/benchmarks/ispd2005/` (the
download script's host may be blocked; the files are mirrored in several public
GitHub repositories).

#### Real per-gate power (OpenROAD + OpenSTA)

`scripts/orfs_power.tcl` takes a design placed by OpenROAD-flow-scripts, runs
OpenSTA's vectorless power analysis (input activity propagated through the
logic, placement parasitics) and writes every instance's power plus the placed
DEF; `--power-csv` feeds that to the DREAMPlace run instead of synthetic power.
On the nangate45 JPEG encoder (58k gates), mapped to the same 25 mm, 300 W die:

| Floorplan | Wirelength only | Best spreading at similar HPWL | Thermal inflation |
|---|---|---|---|
| 83% utilization | 30.8 K | 28.6 K at +6.4% HPWL | 28.1 K at +2.6% |
| 50% utilization | 36.6 K | 34.2 K at +5.9% | 31.6 K at +5.9% (FNO: 31.5 K) |

These JPEG numbers used a 512 x 512 density grid, whose bins are smaller than the cells. Below target density 1 that
leaves an overflow that spreading cannot remove, so wirelength keeps climbing until the iteration limit and the
spreading column looks worse than it is. Use `num_bins_x = num_bins_y = 256` for a design this size
(`results/README.md` has the corrected comparison).

The design is physically 0.3-0.4 mm wide, so only its per-gate power pattern is
real; its size and total power are scaled to the large-die case. Vectorless
activity is fairly even across the design, so the hotspots are milder than with
module-level workloads; simulation activity (VCD/SAIF) from a testbench would
sharpen them.

    docker run -d -v $PWD/orfs:/work openroad/orfs:latest bash -c 'source /OpenROAD-flow-scripts/env.sh; \
        cd /OpenROAD-flow-scripts/flow; make WORK_HOME=/work/jpeg DESIGN_CONFIG=designs/nangate45/jpeg/config.mk place'
    cp scripts/orfs_power.tcl orfs/ && docker run --rm -v $PWD/orfs:/work openroad/orfs:latest bash -c \
        'source /OpenROAD-flow-scripts/env.sh; cd /work; \
         ODB=jpeg/results/nangate45/jpeg/base/3_place.odb OUT=jpeg openroad -exit orfs_power.tcl'
    # DREAMPlace config: lef_input = the nangate45 tech + macro LEFs, def_input = orfs/jpeg_place.def
    python scripts/dreamplace_thermal.py ... --config orfs_jpeg.json --power-csv orfs/jpeg_power.csv \
        --ratio 0 --inflate --inflate-percentile 75 --inflate-exponent 3 --inflate-max 4


## Heat instead of density (experiment)

`scripts/dreamplace_thermal.py --arm ...` changes what DREAMPlace's spreading term acts on
(`thermal_op/charge_density.py`; spectra in `thermal_op/kernels.py`). Each cell's charge can be its
area (`density`, stock), its power (`power`, `heat`) or both (`mixed`), and the kernel can be Poisson or
the package's thermal response (solver, or the FNO with `--model`).

adaptec1, 25 mm, 300 W, mean of three synthetic power patterns. Peaks rescored with the sublayered solver
from branch `placement-controls`; the single-node-per-layer solver this script uses reads 4-10% lower.

| arm | HPWL | peak |
|---|---|---|
| density | 0% | 53.6 K |
| spreading (`--target-density 0.65`) | +14% | 42.2 K |
| thermal inflation (p75, exp 3, max 4; stopped at the 1000-iteration limit) | +12% | 40.5 K |
| heat, solver / FNO | +69% / +68% | 37.6 / 37.3 K |
| mixed, `--whitespace 0.8` | +16% | 33.8 K |

Heat alone lets low-power cells overlap: its force vanishes once power is even, whatever the area.
`mixed` uses cell power only, not the temperature map.
