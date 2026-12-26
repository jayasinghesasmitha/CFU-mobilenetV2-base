# Model quality: MobileNetV3-small-minimalistic int8

Held-out set: the 500 photos of `EliSchwartz/imagenet-sample-images` that were NOT among the first 500 (shuffled with seed 0) used as
calibration images; label = ImageNet class order (sorted WordNet ids). One photo per class, so top-1 is a rough indicator, not the official 1.0 validation score.

| model | top-1 | top-5 |
|---|---|---|
| float TFLite (Keras rebuild of the checkpoint) | 64.4% | 86.2% |
| int8, converter default calibration | 47.0% | 68.8% |
| int8, percentile 99.9 | 53.6% | 81.2% |
| int8, percentile 99.95 | 57.4% | 82.2% |
| int8, percentile 99.97 (shipped) | 58.0% | 82.4% |
| int8, percentile 99.99 | 57.4% | 81.8% |
| int8, percentile 99.999 | 54.8% | 79.4% |
(the percentile sweep was measured with 300 calibration photos on a first build of the same network; the shipped model's own numbers are the 58.0 / 82.4)

Under TFLM (vendored reference kernels, `scripts/run_host_test.sh` harness, 300 photos): 58.7% top-1, 83.0% top-5.

## Why plain conversion loses accuracy
ReLU (unbounded, unlike ReLU6) lets a few activations be much larger than the typical value; the converter's min/max range then wastes
most int8 steps and the depthwise layers amplify the rounding noise. `tools/percentile_calibrate.py` (used by `tools/build_minimalistic_model.py`)
sets every activation range from a percentile of the float activations (99.97 by default) and re-derives the int32 biases.
Keep the percentile between about 99.95 and 99.99.

## Weights
`tools/weights/tf_mobilenetv3_small_minimal_100-922a7843.pth` is the timm port of the original TensorFlow MobileNetV3-small-minimalistic
1.0 / 224 ImageNet checkpoint (the minimalistic models are the ones Google published for hardware without hard-swish / SE / 5x5 support).
The converted Keras network reproduces the reference outputs (20/20 same top-1, max probability difference 2e-6).
Please check the licence terms of the checkpoint (timm / the original TensorFlow release) before redistributing the project.
