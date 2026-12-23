#!/bin/bash
# gpu_log.sh [interval_s] > log.csv : sample the Intel GPU (xe driver sysfs) until killed.
# Columns: seconds, actual MHz, package and VRAM temperature (C), fan rpm, card power (W, from the energy counter), throttle reasons.
I=${1:-2}
C=$(for c in /sys/class/drm/card*; do [ "$(cat $c/device/vendor 2>/dev/null)" = 0x8086 ] && echo $c && break; done)
T=$C/device/tile0/gt0/freq0
H=$(ls -d $C/device/hwmon/hwmon* | head -1)
echo "t,mhz,pkg_c,vram_c,fan_rpm,power_w,throttle"
t0=$(date +%s.%N); e0=$(cat $H/energy1_input); s0=$t0
while sleep $I; do
  now=$(date +%s.%N); e=$(cat $H/energy1_input)
  w=$(awk -v a=$e0 -v b=$e -v s=$s0 -v n=$now 'BEGIN{printf "%.0f", (b-a)/1e6/(n-s)}'); e0=$e; s0=$now
  thr=$(for r in $T/throttle/reason_*; do [ "$(cat $r)" = 1 ] && printf "%s " $(basename $r | sed s/reason_//); done)
  printf "%.0f,%s,%d,%d,%s,%s,%s\n" $(awk -v a=$t0 -v b=$now 'BEGIN{print b-a}') $(cat $T/act_freq) \
    $(($(cat $H/temp2_input)/1000)) $(($(cat $H/temp3_input)/1000)) $(cat $H/fan1_input) $w "$thr"
done
