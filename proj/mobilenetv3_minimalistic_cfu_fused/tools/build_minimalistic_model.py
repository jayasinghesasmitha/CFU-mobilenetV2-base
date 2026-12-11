#!/usr/bin/env python3
"""
build_minimalistic_model.py -- build the MobileNetV3-small *minimalistic* classifier (ReLU only, 3x3 only, no squeeze-and-excite,
no hard-swish) as a Keras model from the pretrained ImageNet checkpoint, check it against the reference implementation, and
convert it to a full-integer int8 TFLite model that TensorFlow Lite for Microcontrollers can run.

The checkpoint is the ported TensorFlow "MobileNetV3-Small-minimalistic 1.0, 224" ImageNet weights as published in the timm project
(tf_mobilenetv3_small_minimal_100).  Download once:
  https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/tf_mobilenetv3_small_minimal_100-922a7843.pth

    python3 build_minimalistic_model.py --weights tf_mobilenetv3_small_minimal_100-922a7843.pth \
            --images calibration_photos/imagenet-sample-images --out mobilenetv3_small_minimalistic_int8.tflite

Needs: pip install tensorflow torch timm pillow numpy      (torch/timm are only used to read the checkpoint and to cross-check)
Preprocessing matches the firmware: raw 0..255 int8-shifted input, the model rescales itself ((x-127.5)/127.5).
"""
import argparse, glob, os, random, sys
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers as L

# (expansion channels, output channels, stride) for blocks 1..., after the depthwise-separable block 0 -- from the checkpoint shapes.
BLOCKS = [(72, 24, 2), (88, 24, 1), (96, 40, 2), (240, 40, 1), (240, 40, 1), (120, 48, 1), (144, 48, 1),
          (288, 96, 2), (576, 96, 1), (576, 96, 1)]

def bn(x, name):
    return L.BatchNormalization(epsilon=1e-3, name=name)(x)

def build():
    inp = L.Input((224, 224, 3), batch_size=1, name="input")
    x = L.Rescaling(1 / 127.5, offset=-1.0, name="rescale")(inp)
    x = L.Conv2D(16, 3, 2, "same", use_bias=False, name="conv_stem")(x)
    x = L.ReLU(name="stem_relu")(bn(x, "bn_stem"))
    # block 0: depthwise 3x3 stride 2 + ReLU, then pointwise 16 (no activation), no expansion, no residual
    x = L.DepthwiseConv2D(3, 2, "same", use_bias=False, name="b0_dw")(x)
    x = L.ReLU(name="b0_relu")(bn(x, "b0_bn1"))
    x = L.Conv2D(16, 1, 1, "same", use_bias=False, name="b0_pw")(x)
    x = bn(x, "b0_bn2")
    names = [("1.0", 0), ("1.1", 1), ("2.0", 2), ("2.1", 3), ("2.2", 4), ("3.0", 5), ("3.1", 6), ("4.0", 7), ("4.1", 8), ("4.2", 9)]
    for (nm, i), (e, c, s) in zip(names, BLOCKS):
        p = "b" + nm.replace(".", "_")
        shortcut = x
        cin = x.shape[-1]
        y = L.Conv2D(e, 1, 1, "same", use_bias=False, name=p + "_pw")(x)
        y = L.ReLU(name=p + "_relu1")(bn(y, p + "_bn1"))
        y = L.DepthwiseConv2D(3, s, "same", use_bias=False, name=p + "_dw")(y)
        y = L.ReLU(name=p + "_relu2")(bn(y, p + "_bn2"))
        y = L.Conv2D(c, 1, 1, "same", use_bias=False, name=p + "_pwl")(y)
        y = bn(y, p + "_bn3")
        x = L.Add(name=p + "_add")([shortcut, y]) if (s == 1 and cin == c) else y
    x = L.Conv2D(576, 1, 1, "same", use_bias=False, name="b5_conv")(x)
    x = L.ReLU(name="b5_relu")(bn(x, "b5_bn"))
    x = L.GlobalAveragePooling2D(keepdims=True, name="pool")(x)
    x = L.Conv2D(1024, 1, 1, "same", use_bias=True, name="conv_head")(x)
    x = L.ReLU(name="head_relu")(x)
    x = L.Conv2D(1000, 1, 1, "same", use_bias=True, name="classifier")(x)
    x = L.Reshape((1000,), name="logits")(x)
    out = L.Softmax(name="softmax")(x)
    return tf.keras.Model(inp, out, name="mobilenetv3_small_minimalistic")

def load_weights(model, path):
    import torch
    sd = {k: v.numpy() for k, v in torch.load(path, map_location="cpu").items()}
    def conv(layer, key):
        w = sd[key + ".weight"]
        if w.ndim == 2:
            w = w[:, :, None, None]
        layer.set_weights([w.transpose(2, 3, 1, 0)] + ([sd[key + ".bias"]] if layer.use_bias else []))
    def dw(layer, key):
        layer.set_weights([sd[key + ".weight"].transpose(2, 3, 0, 1)])
    def bnorm(layer, key):
        layer.set_weights([sd[key + ".weight"], sd[key + ".bias"], sd[key + ".running_mean"], sd[key + ".running_var"]])
    g = model.get_layer
    conv(g("conv_stem"), "conv_stem"); bnorm(g("bn_stem"), "bn1")
    dw(g("b0_dw"), "blocks.0.0.conv_dw"); bnorm(g("b0_bn1"), "blocks.0.0.bn1")
    conv(g("b0_pw"), "blocks.0.0.conv_pw"); bnorm(g("b0_bn2"), "blocks.0.0.bn2")
    for nm in ["1.0", "1.1", "2.0", "2.1", "2.2", "3.0", "3.1", "4.0", "4.1", "4.2"]:
        p, k = "b" + nm.replace(".", "_"), "blocks." + nm
        conv(g(p + "_pw"), k + ".conv_pw"); bnorm(g(p + "_bn1"), k + ".bn1")
        dw(g(p + "_dw"), k + ".conv_dw"); bnorm(g(p + "_bn2"), k + ".bn2")
        conv(g(p + "_pwl"), k + ".conv_pwl"); bnorm(g(p + "_bn3"), k + ".bn3")
    conv(g("b5_conv"), "blocks.5.0.conv"); bnorm(g("b5_bn"), "blocks.5.0.bn1")
    conv(g("conv_head"), "conv_head"); conv(g("classifier"), "classifier")

def crosscheck(model, path, files):
    import torch, timm
    from PIL import Image
    ref = timm.create_model("tf_mobilenetv3_small_minimal_100", pretrained=False)
    ref.load_state_dict(torch.load(path, map_location="cpu")); ref.eval()
    agree = 0; maxd = 0.0; n = 0
    for f in files[:20]:
        im = np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)
        k = model(im[None], training=False).numpy()[0]
        t = torch.from_numpy(((im - 127.5) / 127.5).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            r = torch.softmax(ref(t), 1).numpy()[0]
        maxd = max(maxd, float(np.abs(k - r).max())); agree += int(k.argmax() == r.argmax()); n += 1
    print("cross-check vs timm reference on %d photos: top-1 agree %d/%d, max |prob diff| %.2e" % (n, agree, n, maxd))
    return agree == n and maxd < 1e-3

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder of real photos (calibration)")
    ap.add_argument("--out", default="mobilenetv3_small_minimalistic_int8.tflite")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--save-float", default="", help="also write the float TFLite model here")
    ap.add_argument("--pct", type=float, default=99.97,
                    help="percentile for the activation ranges (default 99.97; 0 = plain converter min/max ranges). "
                         "Measured: converter min/max 47.0%% top-1, percentile 99.97 57.6%% (float 64.4%%).")
    ap.add_argument("--save-plain", default="", help="also write the plain converter-calibrated int8 model here")
    a = ap.parse_args()
    files = sorted(set(sum([glob.glob(os.path.join(a.images, "**", e), recursive=True) for e in ("*.jpg", "*.jpeg", "*.JPEG", "*.png")], [])))
    random.Random(0).shuffle(files)
    if len(files) < 100:
        sys.exit("need >=100 calibration photos, found %d" % len(files))
    model = build(); load_weights(model, a.weights)
    if not crosscheck(model, a.weights, files):
        sys.exit("Keras model does not match the reference -- not converting")
    from PIL import Image
    cal = files[:a.n]
    def rep():
        for f in cal:
            im = Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR)
            yield [np.asarray(im, dtype=np.float32)[None]]
    if a.save_float:
        open(a.save_float, "wb").write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    data = c.convert()
    if a.save_plain:
        open(a.save_plain, "wb").write(data)
    if a.pct:
        import percentile_calibrate as P          # same folder; applies a percentile of the FLOAT activations to every tensor range
        arrs = [np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8) for f in cal[:300]]
        fl = P.convert(model, arrs, False)
        stats = P.collect_stats(fl, arrs)
        data, k = P.apply_percentiles(data, stats, a.pct)
        print("percentile %.3f applied to %d tensors" % (a.pct, k))
    open(a.out, "wb").write(data)
    print("wrote %s (%d bytes) from %d calibration photos" % (a.out, len(data), len(cal)))

if __name__ == "__main__":
    main()
