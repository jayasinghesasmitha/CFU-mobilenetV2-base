# What happened: adding the webcam to the full fused MobileNetV3

## In short
The original project had its test picture compiled into the firmware. The webcam version receives pictures while it runs.
Only the part that *delivers the picture and prints the answer* was replaced. The fused accelerator was not touched.

## Is the fused architecture damaged? No
| evidence | result |
|---|---|
| 17 files compared byte for byte (`cfu.v`, driver, fused code, fusion plan, TFLM hooks, model) | all identical |
| CFU busy cycles of the 10 fused blocks | 10,024,685, the number in the original README |
| 5x5 depthwise / squeeze-and-excite blocks on the CFU | 8 of 8 / 8 of 8 |
| 4 pictures in real Renode, 1000 outputs each | all equal to plain TensorFlow Lite Micro (no CFU) |
| Snake test picture | green_mamba 0.671875, as in the original reference output |
| RTL block tests / synthetic-model tests | 25 of 25 / 6 of 6 pass |

Check it yourself: `sh scripts/check_fused_intact.sh ../mobilenetv3_full_cfu_fused`

## How a picture travels
1. `make renode-webcam` builds the firmware, starts Renode, and turns your terminal into the board's console.
2. You press 3. The firmware loads the model once and prints `@@READY`.
3. The PC program takes a webcam frame and resizes it to 224 x 224 RGB (150,528 bytes).
4. In Renode the bytes are copied into the board's RAM (the "mailbox"). On a real board they go over the USB serial cable.
5. The firmware verifies a checksum, so a damaged picture is rejected and sent again.
6. TFLM runs the model. The hooks send the 10 blocks to the CFU, as in the original project. A squeeze-and-excite block
   uses the CFU twice: once for the channel sums, once for the gated projection.
7. The firmware prints the result. The PC program shows the class, top-5, cycles and the fused check, and saves the files.
8. After the last picture the PC sends `BYE!` and the menu returns.

## What changed
| file | change |
|---|---|
| `src/mnv3_webcam_app.cc` | new; replaces `src/mnv3_app.cc` |
| `src/image_server.h` | copied unchanged from the V2 webcam project |
| `src/cat_image.h`, `src/cat_image.dat` | removed; no picture is compiled in |
| `Makefile` | added the `renode-webcam` target |
| `pc/` | from the earlier webcam projects, adapted to this model |
| `pc/fused_check.py` | the check after every picture, with this model's numbers |
| `sim/host_mnv2.cpp` | added `--serve`, a simulated board for PC tests |

## Compared with the V3 minimalistic boosted webcam
| | this project | minimalistic boosted |
|---|---|---|
| fused blocks | 10 (8 with 5x5, hard-swish and squeeze-and-excite) | 10 (3x3, ReLU) |
| layer remapping (stem, first block, head) | no; these run on the CPU | yes, 3 layers |
| CFU busy cycles per picture | 10,024,685 | 3,821,867 |
| `cfu.v` | its own version | its own version |

## The fused check
CFU cycles depend on layer sizes, not on the picture, so every correct run gives the same number. After each picture:
* `OK`: all 10 blocks ran on the CFU with the expected cycle count.
* `PROBLEM`: a block fell back to the CPU, or `cfu.v` or the model is a different version. The line says what differs.

It proves that the CFU did the work. It cannot tell whether the predicted class is right.

## Reading the results
* **Expect low scores on webcam pictures.** Two real webcam frames gave top scores of only 0.03 and 0.05, so those answers
  are guesses. This comes from the int8 model, not from the CFU: plain TFLM gives the same numbers. The snake photo gave
  0.67. `docs/MODEL_QUALITY.md` explains the accuracy loss of this int8 model.
* For a good demo, hold one clear object from the 1000 ImageNet classes close to the camera, in good light.
  "Person" is not one of the classes.
* The frame is stretched to a square. `--center-crop` avoids the distortion, at the cost of the left and right edges.
* Renode's whole-model cycles are not performance numbers. Use board measurements in a report or paper.

## Not tested
* A physical webcam with this version (image files were used; the camera code is the V2 project's).
* The FPGA board: serial transfer, real cycle counts, and whether this larger CFU fits (see the original README).
