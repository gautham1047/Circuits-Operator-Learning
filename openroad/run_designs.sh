#!/bin/bash
# Place ORFS example designs and dump per-cell power for thermal power maps.
#
# Usage (WSL / Ubuntu, after building OpenROAD-flow-scripts):
#   ORFS_DIR=~/OpenROAD-flow-scripts OUT=$PWD/data/orfs_maps \
#     bash openroad/run_designs.sh nangate45/aes nangate45/ibex nangate45/jpeg
#
# Each design runs synth -> floorplan -> place (no CTS / routing), then
# dump_power.tcl writes OUT/<platform>_<design>/{instances.csv,design.json}.
# ACTIVITY (default 0.1) sets the vectorless input toggle rate.
set -u
ORFS_DIR=${ORFS_DIR:-$HOME/OpenROAD-flow-scripts}
OUT=${OUT:-$PWD/data/orfs_maps}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/logs"
cd "$ORFS_DIR/flow" && source ../env.sh >/dev/null 2>&1
for pd in "$@"; do
  p=${pd%/*}; d=${pd#*/}
  cfg=./designs/$p/$d/config.mk
  echo "=== $pd start $(date +%T)"
  if make DESIGN_CONFIG=$cfg place > "$OUT/logs/${p}_${d}.txt" 2>&1; then
    nick=$(grep -oP 'DESIGN_NICKNAME\s*=\s*\K\S+' $cfg || echo $d)
    r=results/$p/$nick/base
    libs=$(make DESIGN_CONFIG=$cfg print-LIB_FILES 2>/dev/null | sed -n 's/^LIB_FILES: //p')
    ODB=$r/3_place.odb SDC=$r/3_place.sdc LIBS="$libs" RC=platforms/$p/setRC.tcl OUT=$OUT/${p}_${d} \
      openroad -no_init -exit "$HERE/dump_power.tcl" 2>&1 | tail -1
  else
    echo "FAILED $pd (see $OUT/logs/${p}_${d}.txt)"
  fi
  echo "=== $pd end $(date +%T)"
done
