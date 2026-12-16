#!/bin/sh
# SCALE-Sim 3.0.0 calls int(max(numpy_array)), which fails on NumPy >= 2.
# Patch the three call sites in the installed package.
D=$(python3 -c "import scalesim, os; print(os.path.dirname(scalesim.__file__))")
sed -i 's/int(max(response_cycles_arr))/int(np.max(response_cycles_arr))/' "$D/memory/read_buffer.py"
sed -i 's/int(max(ifmap_stalls\[0\], filter_stalls\[0\], ofmap_stalls\[0\]))/int(np.max([np.max(ifmap_stalls[0]), np.max(filter_stalls[0]), np.max(ofmap_stalls[0])]))/; s/int(max(ofmap_serviced_cycles))/int(np.max(ofmap_serviced_cycles))/' "$D/memory/double_buffered_scratchpad_mem.py"
echo "patched $D"
