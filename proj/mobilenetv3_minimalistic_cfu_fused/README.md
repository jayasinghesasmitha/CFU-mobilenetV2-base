# mobilenetv3_minimalistic_cfu_fused

**MobileNetV3-small-minimalistic** (ImageNet, 224x224, width 1.0) on VexRiscv/LiteX/CFU-Playground with the **fused
Expansion -> Depthwise -> Projection CFU**. This is the MobileNetV3 variant that matches the MobileNetV2 projects: **ReLU only,
3x3 depthwise only, no squeeze-and-excite, no hard-swish** - the same block type the Yildirim & Ozturk CFU was designed for.
Same layout, embedded image and printed output format as the other fused projects, so `tools/compare_runs.py` can compare any of them.

10 inverted-residual blocks run on the CFU (**all 10 of the model's expansion blocks, all 3x3**). Stem, the first block (it has no
expansion conv), the residual adds, input rescale, global pooling, head and softmax stay on the CPU.

## The model

| | |
|---|---|
| source | pretrained TensorFlow checkpoint `MobileNetV3-Small-minimalistic 1.0 / 224` (ImageNet), as ported in the timm project (`tf_mobilenetv3_small_minimal_100`, file kept in `tools/weights/`) |
| built by | `tools/build_minimalistic_model.py`: Keras model with the checkpoint weights, cross-checked against the reference implementation (20/20 same top-1, max probability difference 2e-6), converted to full-integer int8 with percentile calibration |
| operators | 10 x (1x1 expansion, 3x3 depthwise, 1x1 projection, ReLU), stem, 1 depthwise-separable first block, 1x1 576 conv, pool, 1x1 1024 conv, 1x1 1000 conv, softmax |
| size | 2.29 MB int8 (about 2.0 M parameters) |
| input / output | int8 input (the firmware's uint8 - 128, the model rescales itself), int8 softmax scale 1/256, zero point -128 |

Accuracy on 500 held-out ImageNet sample photos (not used for calibration):

| model | top-1 | top-5 |
|---|---|---|
| float | 64.4% | 86.2% |
| int8, converter default ranges (`model_original/`) | 47.0% | 68.8% |
| **int8, percentile 99.97 (`model/`)** | **58.0%** | **82.4%** |
| same model under TFLM (vendored reference kernels, 300 photos) | 58.7% | 83.0% |

The converter's default min/max int8 ranges lose 17 points because ReLU activations have long outliers; clipping each tensor at a
high percentile (the same method used for the full MobileNetV3) recovers most of it. Details: `docs/MODEL_QUALITY.md`.
The embedded snake image classifies as `green_mamba` (0.598), top-5 all snakes/reptiles.

## Why this model is comparable with the MobileNetV2 projects
Same block structure (expand 1x1 -> depthwise 3x3 -> project 1x1, residual add when stride 1 and equal width), same operator set
(CONV_2D, DEPTHWISE_CONV_2D, ADD, MEAN, SOFTMAX), same CFU modes (no table, no squeeze pass), same input size and 1000 classes.
The differences are only the sizes of the 10 blocks and a 1024-wide head.

## Layout
```
mobilenetv3_minimalistic_cfu_fused/
  Makefile  cfu.v  model/  model_original/  inputs/
  src/    mnv3_app.cc  dsc_driver.c/.h  dsc_ref.c  fused_dsc.h/.cc  fused_plan.h (GENERATED)  cat_image.h  software_cfu.cc
          tensorflow/.../integer_ops/{conv.h,conv.cc,depthwise_conv.h}  tensorflow/lite/micro/kernels/{pad,hard_swish,reduce_common,mul}.cc
  tools/  build_minimalistic_model.py  percentile_calibrate.py  requantize_from_int8.py  eval_model.py  check_int8_model.py
          gen_fused_plan.py  make_test_model.py  gen_vectors.py  compare_runs.py  image_to_header.py  get_calibration_images.sh
          weights/tf_mobilenetv3_small_minimal_100-922a7843.pth
  sim/    host_mnv2.cpp  Makefile.host  tb_replay.v  block_test.c  test_models/  expected_host_output.txt
  scripts/ run_host_test.sh  rtl_tests.sh  block_test.sh
  docs/   MODEL_QUALITY.md  DESIGN_5x5_HSWISH_SE.md (design of the extra RTL modes; not used by this model)
```
`cfu.v` is the same RTL as in the full MobileNetV3 project. It runs this model in its plain 3x3 mode (CFG 24 = 3, CFG 25 = 0, CFG 26 = 0).

## Build and run (board)
```
CFU-mobilenetV3-base/proj/mobilenetv3_minimalistic_cfu_fused/        <- place the folder next to the other projects
conda activate cfu-common
cd proj/mobilenetv3_minimalistic_cfu_fused
make clean
make prog TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200      # long (Vivado)
make load TARGET=digilent_nexys4ddr USE_VIVADO=1 UART_SPEED=115200      # prints the report
```
The model is picked up like in the other projects (the Makefile defines the model includes the same way). If your base repo does not
convert `model/*.tflite` automatically, copy `model/mobilenetv3_small_minimalistic_int8.tflite` to `common/src/models/mnv2/`:
the build turns every `.tflite` there into `models/mnv2/<name>.h`, which `src/mnv3_app.cc` includes.
`make load ... FUSED_VERIFY=1` also cross-checks every fused block against a C reference (slower, big static buffers).
Renode (`make renode`) is for correctness only (it does not count CFU time).
Compare with another project: `python3 tools/compare_runs.py other.log mobilenetv3_minimalistic_cfu_fused.log`.
Reference output for the embedded image: `sim/expected_host_output.txt` (top-1 class 64 green_mamba, score 597656 x10^-6).

### Rebuilding the model
```
sh tools/get_calibration_images.sh          # 1000 ImageNet sample photos (or use your own, 200+ varied)
python3 tools/build_minimalistic_model.py --weights tools/weights/tf_mobilenetv3_small_minimal_100-922a7843.pth \
        --images calibration_photos/imagenet-sample-images --out model/mobilenetv3_small_minimalistic_int8.tflite
python3 tools/gen_fused_plan.py model/mobilenetv3_small_minimalistic_int8.tflite src/fused_plan.h
```
(needs `pip install tensorflow torch timm pillow numpy tflite ai-edge-litert`). If `get_calibration_images.sh` cannot download the zip,
`git clone https://github.com/EliSchwartz/imagenet-sample-images` gives the same photos.
`tools/eval_model.py model.tflite <photos folder>` prints top-1/top-5 on the photos that were not used for calibration.

## Tests (PC, no board)
```
scripts/rtl_tests.sh        # real driver + real RTL (Verilator): 25 cases (3x3/5x5/strips/groups/tables/squeeze-and-excite)
scripts/run_host_test.sh    # real TFLM + hooked kernels + real RTL: this model + synthetic 3x3/5x5/HS/PAD/SE models
VERIFY=1 scripts/run_host_test.sh
```
Needs g++, verilator >= 5, make, python3 + numpy, `pip install tflite flatbuffers`, and the project inside the CFU-Playground
checkout (uses `../../third_party/tflite-micro`).
Note: with the pip `verilator` wheel the final `--build` step failed in this environment on a precompiled-header flag; running
`make -C build_host/vl -f VCfu.mk VK_PCH_I_FAST= VK_PCH_I_SLOW=` afterwards built the test program. A normal Verilator install is not affected.

## Results of the PC tests (run for this model)
* `run_host_test.sh`: **RESULT: PASS** - this model, plain TFLM vs fused CFU: identical 1000 INT8 outputs; 6 synthetic models (3x3/5x5, hard-swish, PAD, SE) identical.
* 30 additional held-out photos: fused output == plain output for all 30.
* `rtl_tests.sh` and the per-block C-reference check (`FUSED_VERIFY`) were **not** re-run for this model (the RTL and driver are unchanged from the full MobileNetV3 project, where they passed).

CFU busy cycles for one inference (hardware counter of the simulated RTL, compute only):

| block | K | input -> output | hw cycles | strips |
|---|---|---|---|---|
| 0 | 3 | 56x56x16 -> 28x28x24 | 114,598 | 2 |
| 1 | 3 | 28x28x24 -> 28x28x24 | 208,678 | 2 |
| 2 | 3 | 28x28x24 -> 14x14x40 | 56,923 | 1 |
| 3 | 3 | 14x14x40 -> 14x14x40 | 235,675 | 1 |
| 4 | 3 | 14x14x40 -> 14x14x40 | 235,675 | 1 |
| 5 | 3 | 14x14x40 -> 14x14x48 | 118,083 | 1 |
| 6 | 3 | 14x14x48 -> 14x14x48 | 169,827 | 1 |
| 7 | 3 | 14x14x48 -> 7x7x96 | 169,722 | 1 |
| 8 | 3 | 7x7x96 -> 7x7x96 | 677,754 | 1 |
| 9 | 3 | 7x7x96 -> 7x7x96 | 677,754 | 1 |
| total | | | **2,664,689** (15 jobs, 12 strips) | |

CFU instruction mix: 141,906 MEMW, 23,520 OUTRD, 279 CFG, 15 START (+ STATUS polls that overlap compute).
For comparison the full MobileNetV3-small project needs 10,024,685 CFU cycles for its 10 blocks (5x5 kernels and the two-pass squeeze-and-excite cost most of it).
Block 0 and block 1 run as 2 row strips because their 56x56 / 28x28 maps do not fit the input buffer at once.

## Resources
Unchanged RTL: the rough Yosys estimate for the full-MobileNetV3 project applies (~41k LUT, ~202 DSP48; Nexys A7-100T has 63,400 LUT / 240 DSP),
which is NOT a Vivado result. This model needs only the plain 3x3 path, so if Vivado does not fit it you can lower `NPE`
(projection engines, `cfu.v`): blocks with P > NPE then run in more passes (P is at most 96 here).

## NOT verified (needs you)
* RISC-V firmware build and a run on the board / in Renode (only the PC host test and syntax-level checks were done), so no board cycle counts and no whole-network speedup number.
* Vivado resources and timing of this RTL.
* The `common/src/models/` model hookup of your own CFU-Playground checkout (see above).
