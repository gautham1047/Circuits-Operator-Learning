# Per-gate power of a placed OpenROAD-flow-scripts design, for thermal placement.
#
# Reads a placed .odb, estimates placement parasitics, runs OpenSTA's
# vectorless power analysis (primary-input activity propagated through the
# logic) and writes, for every instance, a CSV line
#     name,xmin,ymin,xmax,ymax,master,total_power_w
# plus the placed DEF that DREAMPlace reads. Run inside the openroad/orfs image:
#
#   docker run --rm -v $PWD/orfs:/work openroad/orfs:latest bash -c \
#     'source /OpenROAD-flow-scripts/env.sh; cd /work; \
#      ODB=jpeg/results/nangate45/jpeg/base/3_place.odb OUT=jpeg openroad -exit orfs_power.tcl'
#
# Env: ODB (placed odb; its .sdc is read from the same path), OUT (prefix of
# OUT_power.csv and OUT_place.def), PLATFORM (default nangate45), ACTIVITY
# (input toggle activity, default 0.2). Extra LEF/liberty for macros: LEFS, LIBS.

set plat_name [expr {[info exists ::env(PLATFORM)] ? $::env(PLATFORM) : "nangate45"}]
set plat /OpenROAD-flow-scripts/flow/platforms/$plat_name
set activity [expr {[info exists ::env(ACTIVITY)] ? $::env(ACTIVITY) : 0.2}]
set odb $::env(ODB)
set out $::env(OUT)

if {$plat_name eq "nangate45"} {
  read_lef $plat/lef/NangateOpenCellLibrary.tech.lef
  read_lef $plat/lef/NangateOpenCellLibrary.macro.mod.lef
  read_liberty $plat/lib/NangateOpenCellLibrary_typical.lib
}
if {[info exists ::env(LEFS)]} { foreach l $::env(LEFS) { read_lef $l } }
if {[info exists ::env(LIBS)]} { foreach l $::env(LIBS) { read_liberty $l } }
read_db $odb
read_sdc [file rootname $odb].sdc

set_power_activity -input -activity $activity
estimate_parasitics -placement
report_power

set block [ord::get_db_block]
set die [$block getDieArea]
set scene [sta::cmd_scene]
set f [open ${out}_power.csv w]
puts $f "# die [$die xMin] [$die yMin] [$die xMax] [$die yMax] dbu [$block getDefUnits] activity $activity"
foreach inst [$block getInsts] {
  set name [$inst getName]
  set bb [$inst getBBox]
  set p 0.0
  set si [sta::find_instance $name]
  if {$si ne "NULL"} { set p [lindex [sta::instance_power $si $scene] 3] }
  puts $f "$name,[$bb xMin],[$bb yMin],[$bb xMax],[$bb yMax],[[$inst getMaster] getName],$p"
}
close $f
write_def ${out}_place.def
