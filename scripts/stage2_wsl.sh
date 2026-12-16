#!/bin/bash
# Stage 2 end to end in WSL/Ubuntu: tests -> place real designs with OpenROAD ->
# real-design dataset -> figure -> git commit of the code.
#
# Run from the repo root:
#   bash scripts/stage2_wsl.sh            # everything
#   SKIP_ORFS=1 bash scripts/stage2_wsl.sh  # reuse data/orfs_maps (e.g. unpacked orfs_maps.tgz)
#   NO_COMMIT=1 bash scripts/stage2_wsl.sh  # don't commit
#
# Env: VENV (default ~/venvs/col), ORFS_DIR (default ~/OpenROAD-flow-scripts),
#      DESIGNS (space-separated platform/design list), N_PACKAGES (default 500).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
VENV=${VENV:-$HOME/venvs/col}
ORFS_DIR=${ORFS_DIR:-$HOME/OpenROAD-flow-scripts}
MAPS=$REPO/data/orfs_maps
N_PACKAGES=${N_PACKAGES:-500}
DESIGNS=${DESIGNS:-"nangate45/gcd nangate45/aes nangate45/ibex nangate45/jpeg nangate45/picorv32 \
nangate45/tinyRocket nangate45/dynamic_node nangate45/swerv sky130hd/gcd sky130hd/aes sky130hd/ibex \
sky130hd/jpeg sky130hd/riscv32i"}

step() { echo; echo "=== $* ($(date +%T))"; }

step "Python environment ($VENV)"
if [ ! -d "$VENV" ]; then python3 -m venv "$VENV"; fi
source "$VENV/bin/activate"
pip install -q -r requirements.txt

step "Tests"
python -m pytest -q tests

if [ -z "${SKIP_ORFS:-}" ]; then
  step "Place designs with OpenROAD and dump per-cell power -> $MAPS"
  [ -f "$ORFS_DIR/env.sh" ] || { echo "OpenROAD-flow-scripts not found at $ORFS_DIR (set ORFS_DIR or SKIP_ORFS=1)"; exit 1; }
  ORFS_DIR=$ORFS_DIR OUT=$MAPS bash openroad/run_designs.sh $DESIGNS
else
  step "Skipping OpenROAD; using $MAPS"
fi
ls "$MAPS"/*/design.json >/dev/null 2>&1 || { echo "no designs in $MAPS"; exit 1; }

step "Real-design dataset ($N_PACKAGES packages x 4 maps)"
OUT_DS=$REPO/data/real_64
if [ -e "$OUT_DS/dataset.json" ]; then OUT_DS=$REPO/data/real_64_$(date +%Y%m%d_%H%M%S); fi
python scripts/generate_data.py --out "$OUT_DS" --n "$N_PACKAGES" --maps-per-package 4 --res 64 --source "$MAPS"

step "Figure -> real_maps.png"
python scripts/visualize_real.py "$MAPS" --dies 4 --save real_maps.png

if [ -z "${NO_COMMIT:-}" ]; then
  step "Commit code (data/ and *.png are gitignored)"
  if ! git config user.email >/dev/null; then
    echo "git user not set: run  git config --global user.name 'Your Name'; git config --global user.email you@example.com"
    exit 1
  fi
  git add .gitignore README.md requirements.txt conftest.py thermal_op scripts tests openroad
  git status --short
  if git diff --cached --quiet; then
    echo "nothing to commit"
  else
    git commit -q -F - <<'MSG'
Multi-layer package model, HotSpot validation, real power maps from OpenROAD

- thermal_op/stack.py: die/TIM/spreader/sink FVM model, matches HotSpot 6 grid
  model on EV6 to 0.34 K; exact adjoint gradients of smooth peak temperature
- thermal_op/package.py: package sampling, 11-channel network tensors, datasets
- thermal_op/real_maps.py + openroad/: place ORFS designs, per-cell OpenSTA
  power, compose multi-block dies at true scale
- tests: HotSpot regression, adjoint vs finite differences, dataset round trips

MSG
    git log --oneline -1
    echo "Committed locally. Push with: git push origin main"
  fi
fi
step "Done"
