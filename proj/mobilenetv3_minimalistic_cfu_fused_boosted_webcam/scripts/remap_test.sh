#!/bin/sh
# usage: scripts/remap_test.sh "<gen_remap args>" [slots words group]
set -e
D=build_tb/remap_$(echo "$1" | tr -c 'A-Za-z0-9' '_')
mkdir -p $D
python3 tools/gen_remap.py --outdir $D $1 | head -1
gcc -O1 -DDSC_CFU_STUB -DDSC_WAIT_BLOCKING -Isrc -I$D -o $D/block_test sim/block_test.c src/dsc_driver.c
./$D/block_test log $D $2 $3 $4 > /dev/null
./build_tb/obj_dir/simv +dir=$D | grep -E "TIMEOUT" || true
./$D/block_test check $D $2 $3 $4
