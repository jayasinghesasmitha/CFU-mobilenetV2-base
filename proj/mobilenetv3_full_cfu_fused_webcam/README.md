# mobilenetv3_full_cfu_fused_webcam

The webcam version of `mobilenetv3_full_cfu_fused`. A PC webcam takes pictures, each one is sent to the running firmware,
and the **full MobileNetV3-small INT8** (5x5 depthwise, hard-swish, squeeze-and-excite) classifies it on the fused
Expansion -> Depthwise -> Projection CFU. Nothing is rebuilt per picture.

**The fused architecture is unchanged.** `cfu.v`, the driver, the fused code, the fusion plan, the TFLM hooks and the model
are byte-identical to the original project: `sh scripts/check_fused_intact.sh`.
What was changed and why: `docs/GUIDE.md`.

## Run in Renode (no board)
Put this folder in `CFU-mobilenetV2-base/proj/`, next to the other projects, then in the cfu-common environment:
```
cd proj/mobilenetv3_full_cfu_fused_webcam
pip install -r pc/requirements.txt
make renode-webcam                 # then press 3
```
5 pictures, one every 2 minutes. Change it with `make renode-webcam WEBCAM_ARGS="--count 3 --interval 30"`.
Without a camera: `WEBCAM_ARGS="--image /full/path/photo.jpg --count 1"`. All options: `docs/RENODE_WEBCAM.md`.

## Run on the board
```
make prog TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200   # skip if mobilenetv3_full_cfu_fused's bitstream is loaded
make load TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200   # press 3, wait for @@READY, then Ctrl-C
cd pc && python3 webcam_classifier.py --port /dev/ttyUSB2            # one picture per minute
```
**Do not reuse the bitstream of the V2 or V3-minimalistic projects:** this `cfu.v` is a different file.
Close litex_term before starting the PC program: only one program can use the serial port.

## What is printed and saved
Each picture prints the class, top-5, cycle counts and a **fused check**: `OK` only if 10/10 blocks (8 with 5x5 depthwise,
8 with squeeze-and-excite) ran on the CFU in exactly 10,024,685 CFU cycles.
`captures/` gets `<stamp>.jpg/.dat/.h/.json` and one line in `results.csv`.

**Renode's whole-model cycles are not performance numbers** (Renode does not model CFU time). Use board measurements.

## Tests (PC)
```
sh scripts/check_fused_intact.sh [../mobilenetv3_full_cfu_fused]
sh scripts/run_host_test.sh       # real TFLM + real cfu.v (Verilator): fused == plain; build this first
sh scripts/test_pc_pipeline.sh    # PC program against that simulation
sh scripts/test_renode_flow.sh    # Renode program against stand-ins (no Renode needed)
sh scripts/rtl_tests.sh           # 25 RTL block tests
```
`FUSED_VERIFY=1` from the original project is kept, but it was not run with the webcam version.

## If the build cannot find the model
If the compiler reports `mobilenetv3_small_full_int8.h: No such file`, copy
`model/mobilenetv3_small_full_int8.tflite` to `common/src/models/mnv2/` and build again.

## Not in this folder
The model-building files (`model_original/`, calibration and quantization scripts) stay in the original project.
