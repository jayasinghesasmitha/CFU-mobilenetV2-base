#!/usr/bin/env python3
"""
gen_remap.py -- run NON-inverted-residual layers on the unchanged fused DSC CFU by constructing special weights.

Modes (golden = the ORIGINAL layer computed with TFLM int8 arithmetic; the CFU sees only the remapped block):
  dwpw : depthwise 3x3 + pointwise 1x1, no expansion (MobileNet first block)
         -> expansion = identity (N = M = C), real depthwise, real projection
  pw   : plain 1x1 convolution (e.g. the head conv, P may exceed 56)
         -> expansion = identity, depthwise = one-hot centre tap, projection = the conv
  stem : standard 3x3 convolution, C_in = 3 (padded to 8), any stride, SAME padding
         -> expansion copies input channel c into channel m = t*3 + c for every tap t (M = 27 -> 32),
            depthwise channel m keeps only tap t (one-hot), projection = conv weights rearranged [o][t*3+c]

Identity requantisation: multiplier 2^30, shift +1, zero point = input zero point, range [-128,127] is exact
(MultiplyByQuantizedMultiplier(x, 2^30, 1) == x), so F1 / F2 carry the input values unchanged.
Writes test_vectors.h in the same format as gen_vectors.py, so sim/block_test.c and the RTL replay are reused.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_vectors import mbqm, requant, conv1x1, dwconv3x3, calib, tflite_same_pad, emit_arr

ID_M, ID_S = 1 << 30, 1

def check_identity():
    x = np.arange(-300, 300)
    assert np.array_equal(mbqm(x, ID_M, ID_S), x), "identity requant is not exact"

def conv3x3_std(x, w, b, in_off, mult, shift, zp, lo, hi, stride, pt, pl, oh, ow):
    """TFLM int8 CONV_2D, 3x3, per-channel. x[H,W,C], w[O,3,3,C]"""
    H, W, C = x.shape
    fp = np.full((H + 8, W + 8, C), -in_off, dtype=np.int64)      # pad with input zero point -> contributes 0
    fp[4:4 + H, 4:4 + W] = x
    acc = np.zeros((oh, ow, w.shape[0]), dtype=np.int64)
    ys0 = np.arange(oh) * stride - pt + 4; xs0 = np.arange(ow) * stride - pl + 4
    for ky in range(3):
        for kx in range(3):
            win = fp[np.ix_(ys0 + ky, xs0 + kx)] + in_off                     # [oh,ow,C]
            acc += win @ w[:, ky, kx, :].astype(np.int64).T
    acc += b
    return requant(acc, mult, shift, zp, lo, hi), acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dwpw", "pw", "stem"])
    ap.add_argument("--H", type=int, default=16); ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--C", type=int, default=16, help="input channels (dwpw/pw); stem uses 3")
    ap.add_argument("--P", type=int, default=8); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--relu6", action="store_true"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default="build")
    a = ap.parse_args()
    check_identity()
    rng = np.random.default_rng(a.seed)
    H, W, P, s = a.H, a.W, a.P, a.stride
    OH, OW = -(-H // s), -(-W // s)
    in_zp = int(rng.integers(-30, 30))
    out_zp = int(rng.integers(-40, 40))
    lo, hi = (max(-128, out_zp), min(127, out_zp + 100)) if a.relu6 else (-128, 127)

    if a.mode == "dwpw":
        C = a.C; N = M = C; assert C % 8 == 0
        x = rng.integers(-128, 128, (H, W, C)).astype(np.int8)
        pt, pl = tflite_same_pad(H, OH, s), tflite_same_pad(W, OW, s)
        dw_w = np.clip(rng.normal(0, 40, (3, 3, C)).round(), -127, 127).astype(np.int8)
        dw_b = rng.integers(-4000, 4000, C).astype(np.int32)
        _, acc = dwconv3x3(x, dw_w, dw_b, -in_zp, np.ones(C, np.int32), np.zeros(C, np.int32), 0, -128, 127, s, pt, pl, OH, OW)
        dw_m, dw_s = calib(acc, rng, 30.0)
        mid_zp = int(rng.integers(-40, 0)); mid_lo, mid_hi = max(-128, mid_zp), min(127, mid_zp + 90)   # ReLU6-like
        f, _ = dwconv3x3(x, dw_w, dw_b, -in_zp, dw_m, dw_s, mid_zp, mid_lo, mid_hi, s, pt, pl, OH, OW)
        pr_w = np.clip(rng.normal(0, 40, (P, C)).round(), -127, 127).astype(np.int8)
        pr_b = rng.integers(-4000, 4000, P).astype(np.int32)
        _, acc = conv1x1(f, pr_w, pr_b, -mid_zp, np.ones(P, np.int32), np.zeros(P, np.int32), 0, -128, 127)
        pr_m, pr_s = calib(acc, rng, 30.0)
        out, _ = conv1x1(f, pr_w, pr_b, -mid_zp, pr_m, pr_s, out_zp, lo, hi)
        # remap: identity expansion
        ex_w = np.eye(C, dtype=np.int8); ex_b = np.zeros(C, np.int32)
        ex_m = np.full(C, ID_M, np.int32); ex_s = np.full(C, ID_S, np.int32)
        ex = dict(in_off=-in_zp, zp=in_zp, lo=-128, hi=127)
        dw = dict(in_off=-in_zp, zp=mid_zp, lo=mid_lo, hi=mid_hi)
        pr = dict(in_off=-mid_zp, zp=out_zp, lo=lo, hi=hi)
        xin = x
    elif a.mode == "pw":
        C = a.C; N = M = C; assert C % 8 == 0; assert s == 1
        x = rng.integers(-128, 128, (H, W, C)).astype(np.int8)
        pt = pl = 1                                                   # any value works: only the centre tap is used
        pr_w = np.clip(rng.normal(0, 30, (P, C)).round(), -127, 127).astype(np.int8)
        pr_b = rng.integers(-4000, 4000, P).astype(np.int32)
        _, acc = conv1x1(x, pr_w, pr_b, -in_zp, np.ones(P, np.int32), np.zeros(P, np.int32), 0, -128, 127)
        pr_m, pr_s = calib(acc, rng, 30.0)
        out, _ = conv1x1(x, pr_w, pr_b, -in_zp, pr_m, pr_s, out_zp, lo, hi)
        ex_w = np.eye(C, dtype=np.int8); ex_b = np.zeros(C, np.int32)
        ex_m = np.full(C, ID_M, np.int32); ex_s = np.full(C, ID_S, np.int32)
        dw_w = np.zeros((3, 3, C), np.int8); dw_w[1, 1, :] = 1
        dw_b = np.zeros(C, np.int32); dw_m = np.full(C, ID_M, np.int32); dw_s = np.full(C, ID_S, np.int32)
        ex = dict(in_off=-in_zp, zp=in_zp, lo=-128, hi=127)
        dw = dict(in_off=-in_zp, zp=in_zp, lo=-128, hi=127)
        pr = dict(in_off=-in_zp, zp=out_zp, lo=lo, hi=hi)
        xin = x
    else:  # stem
        Cin = 3; N = 8; M = 32; C = Cin
        x = rng.integers(-128, 128, (H, W, Cin)).astype(np.int8)
        pt, pl = tflite_same_pad(H, OH, s), tflite_same_pad(W, OW, s)
        wc = np.clip(rng.normal(0, 40, (P, 3, 3, Cin)).round(), -127, 127).astype(np.int8)
        pr_b = rng.integers(-4000, 4000, P).astype(np.int32)
        _, acc = conv3x3_std(x, wc, pr_b, -in_zp, np.ones(P, np.int32), np.zeros(P, np.int32), 0, -128, 127, s, pt, pl, OH, OW)
        pr_m, pr_s = calib(acc, rng, 30.0)
        out, _ = conv3x3_std(x, wc, pr_b, -in_zp, pr_m, pr_s, out_zp, lo, hi, s, pt, pl, OH, OW)
        xin = np.zeros((H, W, N), np.int8); xin[:, :, :Cin] = x          # pad channels 3 -> 8 (weights 0)
        ex_w = np.zeros((M, N), np.int8); dw_w = np.zeros((3, 3, M), np.int8); pr_w = np.zeros((P, M), np.int8)
        for t in range(9):
            ky, kx = divmod(t, 3)
            for c in range(Cin):
                m = t * Cin + c
                ex_w[m, c] = 1; dw_w[ky, kx, m] = 1; pr_w[:, m] = wc[:, ky, kx, c]
        ex_b = np.zeros(M, np.int32); ex_m = np.full(M, ID_M, np.int32); ex_s = np.full(M, ID_S, np.int32)
        dw_b = np.zeros(M, np.int32); dw_m = np.full(M, ID_M, np.int32); dw_s = np.full(M, ID_S, np.int32)
        ex = dict(in_off=-in_zp, zp=in_zp, lo=-128, hi=127)
        dw = dict(in_off=-in_zp, zp=in_zp, lo=-128, hi=127)
        pr = dict(in_off=-in_zp, zp=out_zp, lo=lo, hi=hi)

    print(f"[remap] mode={a.mode} H={H} W={W} N={N} M={M} P={P} stride={s} -> {OH}x{OW}  pad_top={pt} pad_left={pl} "
          f"distinct out values={len(np.unique(out))}")
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "test_vectors.h"), "w") as f:
        f.write("// AUTO-GENERATED by tools/gen_remap.py\n#pragma once\n#include \"dsc_driver.h\"\n")
        emit_arr(f, "int8_t", "dsc_tv_in", xin)
        emit_arr(f, "int8_t", "dsc_tv_ex_w", ex_w); emit_arr(f, "int32_t", "dsc_tv_ex_b", ex_b)
        emit_arr(f, "int32_t", "dsc_tv_ex_m", ex_m); emit_arr(f, "int32_t", "dsc_tv_ex_s", ex_s)
        emit_arr(f, "int8_t", "dsc_tv_dw_w", dw_w); emit_arr(f, "int32_t", "dsc_tv_dw_b", dw_b)
        emit_arr(f, "int32_t", "dsc_tv_dw_m", dw_m); emit_arr(f, "int32_t", "dsc_tv_dw_s", dw_s)
        emit_arr(f, "int8_t", "dsc_tv_pr_w", pr_w); emit_arr(f, "int32_t", "dsc_tv_pr_b", pr_b)
        emit_arr(f, "int32_t", "dsc_tv_pr_m", pr_m); emit_arr(f, "int32_t", "dsc_tv_pr_s", pr_s)
        emit_arr(f, "int8_t", "dsc_tv_expected", out)
        f.write(f"""
static const dsc_layer_t dsc_tv_layer = {{
  {H}, {W}, {N}, {M}, {P},
  {s}, {OH}, {OW},
  {-pt}, {-pl},
  {ex['in_off']}, {ex['zp']}, {ex['lo']}, {ex['hi']},
  {dw['in_off']}, {dw['zp']}, {dw['lo']}, {dw['hi']},
  {pr['in_off']}, {pr['zp']}, {pr['lo']}, {pr['hi']},
  dsc_tv_ex_w, dsc_tv_ex_b, dsc_tv_ex_m, dsc_tv_ex_s,
  dsc_tv_dw_w, dsc_tv_dw_b, dsc_tv_dw_m, dsc_tv_dw_s,
  dsc_tv_pr_w, dsc_tv_pr_b, dsc_tv_pr_m, dsc_tv_pr_s,
  3, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0
}};
""")

if __name__ == "__main__":
    main()
