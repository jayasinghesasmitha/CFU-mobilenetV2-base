> **Note:** copied unchanged from the boosted project (the board test instructions refer to that project and to
> `src/mnv3_app.cc`). The remapping code described here is used as it is by the webcam version.

# Layer remapping on the fused DSC CFU: board test package

The two projects in this zip are your `fused_cfu_with_mobilenetv2` and `mobilenetv3_minimalistic_cfu_fused`.
They have one new feature: the **stem conv**, the **first block** and the **head 1x1 conv** now also run on the
**same CFU**, through specially built weights. `cfu.v` is **not changed**.

## What changed

| File | Change |
|------|--------|
| `src/fused_remap.cc`, `src/fused_remap.h` | **new**: builds the special weights and runs the three layers on the CFU |
| `src/fused_dsc.cc` | small hooks that hand non-block layers to `fused_remap.cc` |
| `src/mnv2_app.cc` / `src/mnv3_app.cc` | prints the run mode; supports the CPU-only switch |
| `Makefile` | run-mode switches `NO_REMAP=1` and `CPU_ONLY=1` |
| `sim/Makefile.host` | PC test also compiles `fused_remap.cc` |
| V2 only: `src/cat_image.h`, `src/cat_image.dat`, `inputs/cat.jpg` | **same picture as V3** (FNV1a 0xbe3b0c0b); the board run used a different picture |
| V3 only: `tools/gen_remap.py`, `scripts/remap_test.sh` | RTL tests of the remapped layers |
| `cfu.v` | **unchanged**. V2: the cfu.v from your V2 zip. V3: your updated cfu.v (balanced depthwise adder tree). |

## How it works (one line each)
* Stem 3x3 conv: input padded 3 -> 8 channels; the expansion makes 9 copies, each depthwise copy picks one neighbour, the projection applies the conv weights.
* First block (depthwise + 1x1): the expansion is an identity (copies the input).
* Head 1x1 conv: identity expansion, the depthwise picks the centre pixel, the projection is the conv.
All three were checked to give exactly the same numbers as TensorFlow Lite.

## Already verified on the PC (real TFLM + your real cfu.v in Verilator)
| | Result |
|--|--|
| V3 whole model, embedded image | 1000 outputs identical to plain TFLM; 3 layers remapped |
| V3 whole model, 5 random images | all identical |
| V2 whole model, embedded image | 1000 outputs identical to plain TFLM; 3 layers remapped |
| Single layers at full size (RTL + real driver) | 0 mismatches in all 14 tests |

## What you need to do on the board

1. **Back up** your current `proj/fused_cfu_with_mobilenetv2` and `proj/mobilenetv3_minimalistic_cfu_fused`.
2. **Copy** the two folders from this zip into `proj/`, replacing the old ones.
   (If your board cfu.v for V2 differs from the one included, keep yours: the remapping does not depend on it.)
3. **Bitstream:** cfu.v is unchanged, so your existing bitstream is fine. If unsure, rebuild it the way you usually do.
4. **Run each project in 3 modes** (6 runs in total) and save every console log:

   ```
   cd proj/mobilenetv3_minimalistic_cfu_fused      # then the same in proj/fused_cfu_with_mobilenetv2
   rm -rf build && make load                       # 1. fused + remapping   (new, fastest)
   rm -rf build && make load NO_REMAP=1            # 2. fused blocks only   (what you ran before)
   rm -rf build && make load CPU_ONLY=1            # 3. CPU only            (baseline)
   ```
   Use the same `make load` options you used before (for example `TARGET=digilent_nexys4ddr`).
   In the menu, choose the same entries as before.

## What to check in each log
* The line `Run mode : ...` shows which mode ran.
* `RGB FNV1a : 0xbe3b0c0b` for **both** models (same picture).
* **Same top-1 class and score in all 3 modes** (V3: 64 green_mamba, 0.597656; V2: class 64, 0.406250).
* Mode 1 prints a new section `Remapped layers on the same CFU ...` with 3 layers (stem, block 0, 1x1 conv).
* `cycles total`: mode 1 should be far lower than mode 2, and mode 3 the highest.

Send all 6 logs back; they give every number the paper needs (fused vs fused + remap vs CPU only, same picture).

## PC tests (optional, no board needed)
```
sh scripts/run_host_test.sh                       # whole model: plain TFLM vs fused + remap, must say PASS
# V3 only, single remapped layers on the RTL (build the simulator once with: sh scripts/rtl_tests.sh)
sh scripts/remap_test.sh "--mode stem --H 224 --W 224 --P 16 --stride 2 --seed 25 --relu6"
sh scripts/remap_test.sh "--mode dwpw --H 112 --W 112 --C 16 --P 16 --stride 2 --seed 22 --relu6"
sh scripts/remap_test.sh "--mode pw --H 7 --W 7 --C 96 --P 576 --seed 24 --relu6"
```
Note: if you rebuild the PC test after changing code, delete `build_host/vl` first (Verilator does not relink on its own).

## If something goes wrong
* Wrong result or a crash in mode 1 but not in mode 2: send me the log. You can still measure with `NO_REMAP=1`.
* Remapping can also be switched off in code: `tflite::fused::SetRemapEnabled(false);`
