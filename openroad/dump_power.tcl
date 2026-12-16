# Dump per-instance placement and power from an ORFS placed design.
#
# Usage (inside ORFS, env.sh sourced, from the flow/ directory):
#   ODB=... SDC=... LIBS="a.lib b.lib" RC=platforms/<p>/setRC.tcl OUT=out_dir \
#   ACTIVITY=0.1 openroad -no_init -exit dump_power.tcl
#
# Writes OUT/instances.csv   name,master,x_um,y_um,w_um,h_um,internal_w,switching_w,leakage_w,total_w,spread_w
#        OUT/design.json     die and core boxes in um, total power, activity
# Activity is vectorless: every primary input toggles ACTIVITY times per clock and
# OpenSTA propagates it through the logic. The clock net is ideal before CTS, so
# clock-tree power is not included.
#
# spread_w is the power to use for heat maps. Switching power charges a net's
# wire and input pins, which are spread over the net, but OpenSTA books it all
# on the driver. Before CTS / buffering a high-fanout net can put a few percent
# of the design's power on one cell, so spread_w = internal + leakage of the
# cell plus an equal share of the switching power of every net it is on.

foreach lib $::env(LIBS) { read_liberty $lib }
read_db $::env(ODB)
read_sdc $::env(SDC)
source $::env(RC)
estimate_parasitics -placement
set act [expr {[info exists ::env(ACTIVITY)] ? $::env(ACTIVITY) : 0.1}]
set_power_activity -input -activity $act

set block [ord::get_db_block]
set dbu [expr {double([$block getDefUnits])}]
set scene [sta::cmd_scene]
file mkdir $::env(OUT)
set names {}
array set own {}
array set share {}
set tot 0.0
foreach inst [$block getInsts] {
  set name [$inst getName]
  set sinst [sta::find_instance $name]
  if {$sinst == "NULL" || $sinst == ""} { continue }
  set p [sta::instance_power $sinst $scene]
  lappend names $name
  set own($name) $p
  set share($name) 0.0
  set tot [expr {$tot + [lindex $p 3]}]
}
# distribute each driver's switching power over the instances on its output nets
foreach name $names {
  set sw [lindex $own($name) 1]
  if {$sw <= 0} { continue }
  set inst [$block findInst $name]
  set members {}
  foreach it [$inst getITerms] {
    if {![$it isOutputSignal]} { continue }
    set net [$it getNet]
    if {$net == "NULL" || $net == ""} { continue }
    foreach jt [$net getITerms] {
      set m [[$jt getInst] getName]
      if {[info exists share($m)]} { lappend members $m }
    }
  }
  if {[llength $members] == 0} { set members [list $name] }
  set part [expr {$sw / [llength $members]}]
  foreach m $members { set share($m) [expr {$share($m) + $part}] }
}
set f [open "$::env(OUT)/instances.csv" w]
puts $f "name,master,x_um,y_um,w_um,h_um,internal_w,switching_w,leakage_w,total_w,spread_w"
foreach name $names {
  set inst [$block findInst $name]
  set p $own($name)
  set bb [$inst getBBox]
  set x [expr {([$bb xMin] + [$bb xMax]) / 2.0 / $dbu}]
  set y [expr {([$bb yMin] + [$bb yMax]) / 2.0 / $dbu}]
  set w [expr {([$bb xMax] - [$bb xMin]) / $dbu}]
  set h [expr {([$bb yMax] - [$bb yMin]) / $dbu}]
  set spread [expr {[lindex $p 0] + [lindex $p 2] + $share($name)}]
  puts $f [format "%s,%s,%.4f,%.4f,%.4f,%.4f,%.6e,%.6e,%.6e,%.6e,%.6e" $name [[$inst getMaster] getName] \
           $x $y $w $h {*}$p $spread]
}
close $f
set die [$block getDieArea]
set core [$block getCoreArea]
set j [open "$::env(OUT)/design.json" w]
puts $j [format {{"die_um": [%.4f, %.4f, %.4f, %.4f], "core_um": [%.4f, %.4f, %.4f, %.4f], "total_power_w": %.6e, "input_activity": %s}} \
  [expr {[$die xMin]/$dbu}] [expr {[$die yMin]/$dbu}] [expr {[$die xMax]/$dbu}] [expr {[$die yMax]/$dbu}] \
  [expr {[$core xMin]/$dbu}] [expr {[$core yMin]/$dbu}] [expr {[$core xMax]/$dbu}] [expr {[$core yMax]/$dbu}] $tot $act]
close $j
puts "wrote [llength [$block getInsts]] instances, total [format %.4e $tot] W"
