#!/bin/sh
# Synthesize each block on Nangate45 and print cell area (um^2).
LIB=${LIB:-/home/claude/ext/nangate/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib}
for top in fp32_add bf16_mul pe_mac swati_lane swati_ctrl; do
  yosys -q -p "read_verilog fp.v ctrl.v; synth -flatten -top $top; dfflibmap -liberty $LIB; abc -liberty $LIB; opt_clean; tee -o area_$top.txt stat -liberty $LIB" >/dev/null 2>&1
  printf "%-12s %s\n" "$top" "$(grep -i 'Chip area' area_$top.txt | awk '{print $NF}')"
done
