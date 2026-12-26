# mobilenetv3_minimalistic_cfu_fused_boosted_webcam

The webcam version of `mobilenetv3_minimalistic_cfu_fused_boosted`. A PC webcam takes pictures, each one is sent to the
running firmware, and **MobileNetV3-small-minimalistic INT8** classifies it on the fused Expansion -> Depthwise -> Projection
CFU, including the layer remapping (stem, first block, head). Nothing is rebuilt per picture.

**The fused architecture is unchanged.** `cfu.v`, the driver, the fused and remap code, the fusion plan, the TFLM hooks and
the model are byte-identical to the original project: `sh scripts/check_fused_intact.sh`.
What was changed and why: `docs/GUIDE.md`.

## Run in Renode (no board)
Put this folder in `CFU-mobilenetV2-base/proj/`, next to the other projects, then in the cfu-common environment:
```
pip install -r pc/requirements.txt
cd proj/mobilenetv3_minimalistic_cfu_fused_boosted_webcam
make renode-webcam                 # then press 3
```
5 pictures, one every 2 minutes. Change it with `make renode-webcam WEBCAM_ARGS="--count 3 --interval 30"`.
Without a camera: `WEBCAM_ARGS="--image /full/path/photo.jpg --count 1"`. All options: `docs/RENODE_WEBCAM.md`.

## Run on the board
```
make prog TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200   # skip if the boosted project's bitstream is loaded
make load TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200   # press 3, wait for @@READY, then Ctrl-C
cd pc && python3 webcam_classifier.py --port /dev/ttyUSB2            # one picture per minute
```
`cfu.v` is the same file, so the bitstream of the boosted project (same target and options) also fits this one.
Close litex_term before starting the PC program: only one program can use the serial port.

## Run modes (delete `build/` when switching)
| option | effect |
|---|---|
| none | fused blocks + layer remapping |
| `NO_REMAP=1` | fused blocks only |
| `CPU_ONLY=1` | everything on the CPU |

Example: `make renode-webcam NO_REMAP=1`.

## What is printed and saved
Each picture prints the class, top-5, cycle counts and a **fused check**: `OK` only if 10/10 blocks and 3/3 remapped layers
ran on the CFU with exactly the expected cycle counts (2,664,689 for the blocks, 3,821,867 with the remapped layers).
`captures/` gets `<stamp>.jpg/.dat/.h/.json` and one line in `results.csv`. The `.h` can replace `src/cat_image.h` of the
embedded-image projects, but those builds regenerate it from `src/cat_image.dat`, so copy the `.dat` there as well.

**Renode's whole-model cycles are not performance numbers** (Renode does not model CFU time). Use board measurements.

## Tests (PC)
```
sh scripts/check_fused_intact.sh [../mobilenetv3_minimalistic_cfu_fused_boosted]
sh scripts/run_host_test.sh       # real TFLM + real cfu.v (Verilator): fused == plain; build this first
sh scripts/test_pc_pipeline.sh    # PC program against that simulation
sh scripts/test_renode_flow.sh    # Renode program against stand-ins (no Renode needed)
sh scripts/rtl_tests.sh           # 25 RTL block tests; afterwards scripts/remap_test.sh works too
```

## If the build cannot find the model
If the compiler reports `mobilenetv3_small_minimalistic_int8.h: No such file`, copy
`model/mobilenetv3_small_minimalistic_int8.tflite` to `common/src/models/mnv2/` and build again.

## Not in this folder
The model-building files (`tools/weights/`, `model_original/`, calibration scripts) stay in the original project.
