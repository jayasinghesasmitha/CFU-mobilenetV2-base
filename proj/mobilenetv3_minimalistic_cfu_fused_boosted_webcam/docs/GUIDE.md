# What happened: adding the webcam to MobileNetV3 minimalistic boosted

## In short
The boosted project had its test picture compiled into the firmware. The webcam version receives pictures while it runs.
Only the part that *delivers the picture and prints the answer* was replaced. The fused accelerator was not touched.

## Is the fused architecture damaged? No
| evidence | result |
|---|---|
| 19 files compared byte for byte (`cfu.v`, driver, fused code, remap code, fusion plan, TFLM hooks, model) | all identical |
| CFU busy cycles of the 10 fused blocks | 2,664,689, the number in the original README |
| Remapped layers (stem, first block, head) | 3 of 3 on the CFU, 1,157,178 cycles |
| 4 pictures in real Renode, 1000 outputs each | all equal to plain TensorFlow Lite Micro (no CFU) |
| Build modes: default, `NO_REMAP=1`, `CPU_ONLY=1` | same class and score in all three |
| RTL block tests / full-size remapped-layer tests | 25 of 25 / 3 of 3 pass |

Check it yourself: `sh scripts/check_fused_intact.sh ../mobilenetv3_minimalistic_cfu_fused_boosted`

## How a picture travels
1. `make renode-webcam` builds the firmware, starts Renode, and turns your terminal into the board's console.
2. You press 3. The firmware loads the model once and prints `@@READY`.
3. The PC program takes a webcam frame and resizes it to 224 x 224 RGB (150,528 bytes).
4. In Renode the bytes are copied into the board's RAM (the "mailbox"). On a real board they go over the USB serial cable.
5. The firmware verifies a checksum, so a damaged picture is rejected and sent again.
6. TFLM runs the model. The hooks send the 10 blocks and the 3 remapped layers to the CFU, as in the boosted project.
7. The firmware prints the result. The PC program shows the class, top-5, cycles and the fused check, and saves the files.
8. After the last picture the PC sends `BYE!` and the menu returns.

## What changed
| file | change |
|---|---|
| `src/mnv3_webcam_app.cc` | new; replaces `src/mnv3_app.cc` |
| `src/image_server.h` | copied unchanged from the V2 webcam project |
| `src/cat_image.h`, `src/cat_image.dat` | removed; no picture is compiled in |
| `Makefile` | added the `renode-webcam` target; `NO_REMAP` and `CPU_ONLY` kept |
| `pc/` | from the V2 webcam project, adapted to this model |
| `pc/fused_check.py` | new; the check after every picture |
| `sim/host_mnv2.cpp` | added `--serve`, a simulated board for PC tests |

## Three differences between V2 and V3 that had to be handled
* **Output type.** V2 outputs float numbers and V3 outputs int8. The webcam code expects float, so the new app converts
  `(q + 128) / 256`. This is exact; no accuracy is lost.
* **Block count.** V2 has 16 fused blocks, V3 has 10, plus 3 remapped layers that the V2 webcam did not know about.
* **Input.** V3 takes int8 pixels. The base code already subtracts 128, so the app needs no extra step.

## The fused check
CFU cycles depend on layer sizes, not on the picture, so every correct run gives the same numbers. After each picture:
* `OK`: 10/10 blocks and 3/3 remapped layers ran on the CFU with the expected counts.
* `PROBLEM`: a block fell back to the CPU, or `cfu.v` or the model is a different version. The line says what differs.

It proves that the CFU did the work. It cannot tell whether the predicted class is right.

## Reading the results
* A low score (below about 0.2) means the model is unsure. It knows only the 1000 ImageNet classes, and "person" is not one.
* The frame is stretched to a square. `--center-crop` avoids the distortion, at the cost of the left and right edges.
* Renode's whole-model cycles are not performance numbers. Use board measurements in a report or paper.

## Not tested
* A physical webcam with this version (a video file and image files were used; the camera code is the V2 project's).
* The FPGA board: serial transfer and real cycle counts.
