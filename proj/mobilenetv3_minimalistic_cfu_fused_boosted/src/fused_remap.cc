// fused_remap.cc -- see fused_remap.h
#include "fused_remap.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "dsc_driver.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/depthwise_conv.h"

#ifndef FUSED_REMAP
#define FUSED_REMAP 1
#endif

#ifdef FUSED_HOST
static inline uint32_t remap_cycles() { return 0; }
#else
#include "perf.h"
static inline uint32_t remap_cycles() { return (uint32_t)perf_get_mcycle(); }
#endif

namespace tflite {
namespace fused {

namespace {
bool g_remap_on = FUSED_REMAP;

constexpr int kMaxC = 128;                  // identity expansion: N = M = C <= 128 (CFU limit N/8 <= 16)
constexpr int kStemM = 32, kStemN = 8, kMaxStemP = 64;
constexpr int kMaxStemIn = 224 * 224 * kStemN;
constexpr int kMaxOut = 112 * 112 * 16;     // scratch when a DW+PW output overlaps its input

int8_t  g_exw[kMaxC * kMaxC];               // identity / tap-copy expansion weights [M][N]
int8_t  g_dww[9 * kMaxC];                   // one-hot depthwise weights [3][3][M]
int8_t  g_prw[kMaxStemP * kStemM];          // stem projection weights [P][32]
int32_t g_zero[kMaxC], g_idm[kMaxC], g_ids[kMaxC];
int8_t  g_stem_in[kMaxStemIn];
int8_t  g_out[kMaxOut];
bool    g_tables = false;

struct Stat { const char* kind; int H, W, C, oh, ow, P; uint32_t hw, cpu, jobs; };
constexpr int kMaxStat = 8;
Stat g_stat[kMaxStat];
int g_nstat = 0;

// pending depthwise (first block): executed with the following 1x1 conv, or on the CPU by Flush()
struct PendingDw {
  bool valid;
  DepthwiseParams p;
  const int32_t *mult, *shift, *bias;
  const int8_t *in, *filt;
  int8_t* out;
  int32_t ish[4], fsh[4], bsh[1], osh[4];
} g_pd;

void BuildTables() {
  if (g_tables) return;
  for (int i = 0; i < kMaxC; i++) { g_zero[i] = 0; g_idm[i] = 1 << 30; g_ids[i] = 1; }
  g_tables = true;
}

void FillIdentityEx(int C) {                // [M][N] with M = N = C
  memset(g_exw, 0, C * C);
  for (int i = 0; i < C; i++) g_exw[i * C + i] = 1;
}

void Begin(uint32_t* hw0, uint32_t* jobs0, uint32_t* t0) { *hw0 = dsc_stats.hw_cycles; *jobs0 = dsc_stats.jobs; *t0 = remap_cycles(); }
void End(const char* kind, const dsc_layer_t& L, int C, uint32_t hw0, uint32_t jobs0, uint32_t t0) {
  if (g_nstat >= kMaxStat) return;
  Stat& s = g_stat[g_nstat++];
  s.kind = kind; s.H = L.H; s.W = L.W; s.C = C; s.oh = L.out_h; s.ow = L.out_w; s.P = L.P;
  s.hw = dsc_stats.hw_cycles - hw0; s.jobs = dsc_stats.jobs - jobs0; s.cpu = remap_cycles() - t0;
}

void SetIdentity(int* in_off, int* zp, int* mn, int* mx, int input_offset) {
  *in_off = input_offset; *zp = -input_offset; *mn = -128; *mx = 127;
}

// ---- STEM: 3x3 conv, 3 input channels -----------------------------------------------------------------
bool RunStem(const ConvParams& p, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish, const int8_t* in,
             const int8_t* filt, const int32_t* bias, const RuntimeShape& osh, int8_t* out) {
  const int H = ish.Dims(1), W = ish.Dims(2), P = osh.Dims(3);
  if (H * W * kStemN > kMaxStemIn || P > kMaxStemP || (P % 4)) return false;
  if (p.stride_height != p.stride_width || p.dilation_height_factor != 1 || p.dilation_width_factor != 1) return false;
  BuildTables();
  dsc_layer_t L;
  memset(&L, 0, sizeof(L));
  L.H = H; L.W = W; L.N = kStemN; L.M = kStemM; L.P = P; L.K = 3;
  L.stride = p.stride_height; L.out_h = osh.Dims(1); L.out_w = osh.Dims(2);
  L.row_off = -p.padding_values.height; L.col_off = -p.padding_values.width;
  if (!dsc_block_supported(&L)) return false;
  memset(g_exw, 0, kStemM * kStemN); memset(g_dww, 0, 9 * kStemM); memset(g_prw, 0, P * kStemM);
  for (int t = 0; t < 9; t++)
    for (int c = 0; c < 3; c++) {
      const int m = t * 3 + c;
      g_exw[m * kStemN + c] = 1;
      g_dww[t * kStemM + m] = 1;
      for (int o = 0; o < P; o++) g_prw[o * kStemM + m] = filt[(o * 9 + t) * 3 + c];   // TFLite [O][ky][kx][C]
    }
  SetIdentity(&L.ex_in_off, &L.ex_out_zp, &L.ex_min, &L.ex_max, p.input_offset);
  SetIdentity(&L.dw_in_off, &L.dw_out_zp, &L.dw_min, &L.dw_max, p.input_offset);
  L.pr_in_off = p.input_offset; L.pr_out_zp = p.output_offset;
  L.pr_min = p.quantized_activation_min; L.pr_max = p.quantized_activation_max;
  L.ex_w = g_exw; L.ex_b = g_zero; L.ex_m = g_idm; L.ex_s = g_ids;
  L.dw_w = g_dww; L.dw_b = g_zero; L.dw_m = g_idm; L.dw_s = g_ids;
  L.pr_w = g_prw; L.pr_b = bias; L.pr_m = mult; L.pr_s = shift;

  uint32_t hw0, j0, t0; Begin(&hw0, &j0, &t0);
  const int pix = H * W;
  for (int i = 0; i < pix; i++) {                                  // pad channels 3 -> 8 (padded weights are 0)
    int8_t* d = g_stem_in + i * kStemN; const int8_t* s = in + i * 3;
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = d[4] = d[5] = d[6] = d[7] = 0;
  }
  if (dsc_run_block(&L, g_stem_in, out) != 0) return false;
  End("stem 3x3 conv", L, 3, hw0, j0, t0);
  return true;
}

// ---- generic 1x1 conv: identity expansion, one-hot centre tap ---------------------------------------
bool RunPointwise(const ConvParams& p, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish, const int8_t* in,
                  const int8_t* filt, const int32_t* bias, const RuntimeShape& osh, int8_t* out) {
  const int H = ish.Dims(1), W = ish.Dims(2), C = ish.Dims(3), P = osh.Dims(3);
  if (C % 8 || C > kMaxC || P % 4 || H * W < 4) return false;      // 1-pixel convs: weight transfer dominates
  if (p.stride_height != 1 || p.stride_width != 1) return false;
  BuildTables();
  dsc_layer_t L;
  memset(&L, 0, sizeof(L));
  L.H = H; L.W = W; L.N = C; L.M = C; L.P = P; L.K = 3;
  L.stride = 1; L.out_h = osh.Dims(1); L.out_w = osh.Dims(2); L.row_off = -1; L.col_off = -1;
  if (L.out_h != H || L.out_w != W || !dsc_block_supported(&L)) return false;
  FillIdentityEx(C);
  memset(g_dww, 0, 9 * C);
  for (int m = 0; m < C; m++) g_dww[4 * C + m] = 1;                // centre tap (1,1)
  SetIdentity(&L.ex_in_off, &L.ex_out_zp, &L.ex_min, &L.ex_max, p.input_offset);
  SetIdentity(&L.dw_in_off, &L.dw_out_zp, &L.dw_min, &L.dw_max, p.input_offset);
  L.pr_in_off = p.input_offset; L.pr_out_zp = p.output_offset;
  L.pr_min = p.quantized_activation_min; L.pr_max = p.quantized_activation_max;
  L.ex_w = g_exw; L.ex_b = g_zero; L.ex_m = g_idm; L.ex_s = g_ids;
  L.dw_w = g_dww; L.dw_b = g_zero; L.dw_m = g_idm; L.dw_s = g_ids;
  L.pr_w = filt; L.pr_b = bias; L.pr_m = mult; L.pr_s = shift;
  uint32_t hw0, j0, t0; Begin(&hw0, &j0, &t0);
  if (dsc_run_block(&L, in, out) != 0) return false;
  End("1x1 conv", L, C, hw0, j0, t0);
  return true;
}

// ---- pending depthwise + this 1x1 conv: identity expansion --------------------------------------------
bool RunDwPw(const ConvParams& p, const int32_t* mult, const int32_t* shift, const int8_t* filt, const int32_t* bias,
             const RuntimeShape& osh, int8_t* out) {
  const PendingDw& d = g_pd;
  const int C = d.ish[3], H = d.ish[1], W = d.ish[2], P = osh.Dims(3);
  if (C % 8 || C > kMaxC || P % 4) return false;
  BuildTables();
  dsc_layer_t L;
  memset(&L, 0, sizeof(L));
  L.H = H; L.W = W; L.N = C; L.M = C; L.P = P; L.K = 3;
  L.stride = d.p.stride_height; L.out_h = osh.Dims(1); L.out_w = osh.Dims(2);
  L.row_off = -d.p.padding_values.height; L.col_off = -d.p.padding_values.width;
  if (L.out_h != d.osh[1] || L.out_w != d.osh[2] || !dsc_block_supported(&L)) return false;
  FillIdentityEx(C);
  SetIdentity(&L.ex_in_off, &L.ex_out_zp, &L.ex_min, &L.ex_max, d.p.input_offset);
  L.dw_in_off = d.p.input_offset; L.dw_out_zp = d.p.output_offset;
  L.dw_min = d.p.quantized_activation_min; L.dw_max = d.p.quantized_activation_max;
  L.pr_in_off = p.input_offset; L.pr_out_zp = p.output_offset;
  L.pr_min = p.quantized_activation_min; L.pr_max = p.quantized_activation_max;
  L.ex_w = g_exw; L.ex_b = g_zero; L.ex_m = g_idm; L.ex_s = g_ids;
  L.dw_w = d.filt; L.dw_b = d.bias; L.dw_m = d.mult; L.dw_s = d.shift;
  L.pr_w = filt; L.pr_b = bias; L.pr_m = mult; L.pr_s = shift;
  const int n_in = H * W * C, n_out = L.out_h * L.out_w * P;
  const bool overlap = (d.in < out + n_out) && (out < d.in + n_in);  // the 1x1 output may reuse the dead DW input
  if (overlap && n_out > kMaxOut) return false;
  uint32_t hw0, j0, t0; Begin(&hw0, &j0, &t0);
  if (dsc_run_block(&L, d.in, overlap ? g_out : out) != 0) return false;
  if (overlap) memcpy(out, g_out, n_out);
  End("depthwise+1x1 (block 0)", L, C, hw0, j0, t0);
  return true;
}
}  // namespace

void SetRemapEnabled(bool e) { g_remap_on = e; }

namespace remap {

void Reset() { g_nstat = 0; g_pd.valid = false; }

void Flush() {
  if (!g_pd.valid) return;
  g_pd.valid = false;
  RuntimeShape ish(4, g_pd.ish), fsh(4, g_pd.fsh), bsh(1, g_pd.bsh), osh(4, g_pd.osh);
  reference_integer_ops::DepthwiseConvPerChannelRef(g_pd.p, g_pd.mult, g_pd.shift, ish, g_pd.in, fsh, g_pd.filt,
                                                    bsh, g_pd.bias, osh, g_pd.out);
}

bool OnDepthwise(const DepthwiseParams& params, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish,
                 const int8_t* in, const RuntimeShape& fsh, const int8_t* filt, const int32_t* bias,
                 const RuntimeShape& osh, int8_t* out) {
  Flush();
  if (!g_remap_on) return false;
  if (fsh.Dims(1) != 3 || fsh.Dims(2) != 3 || params.depth_multiplier != 1 || ish.Dims(3) % 8 || ish.Dims(3) > kMaxC ||
      params.stride_height != params.stride_width || params.dilation_height_factor != 1 ||
      params.dilation_width_factor != 1 || ish.Dims(1) > 255 || ish.Dims(2) > 255)
    return false;
  g_pd.valid = true; g_pd.p = params; g_pd.mult = mult; g_pd.shift = shift; g_pd.bias = bias;
  g_pd.in = in; g_pd.filt = filt; g_pd.out = out;
  for (int i = 0; i < 4; i++) { g_pd.ish[i] = ish.Dims(i); g_pd.fsh[i] = fsh.Dims(i); g_pd.osh[i] = osh.Dims(i); }
  g_pd.bsh[0] = ish.Dims(3);
  return true;                                                     // deferred
}

bool OnConv(const ConvParams& params, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish,
            const int8_t* in, const RuntimeShape& fsh, const int8_t* filt, const int32_t* bias,
            const RuntimeShape& osh, int8_t* out) {
  if (g_pd.valid) {
    const bool consumes = g_remap_on && in == g_pd.out && fsh.Dims(1) == 1 && fsh.Dims(2) == 1 &&
                          ish.Dims(1) == g_pd.osh[1] && ish.Dims(2) == g_pd.osh[2] && ish.Dims(3) == g_pd.osh[3] &&
                          params.stride_height == 1 && params.stride_width == 1;
    if (consumes && RunDwPw(params, mult, shift, filt, bias, osh, out)) { g_pd.valid = false; return true; }
    Flush();                                                       // compute the depthwise on the CPU after all
    return false;
  }
  if (!g_remap_on) return false;
  if (params.dilation_height_factor != 1 || params.dilation_width_factor != 1) return false;
  if (fsh.Dims(1) == 3 && fsh.Dims(2) == 3 && ish.Dims(3) == 3)
    return RunStem(params, mult, shift, ish, in, filt, bias, osh, out);
  if (fsh.Dims(1) == 1 && fsh.Dims(2) == 1)
    return RunPointwise(params, mult, shift, ish, in, filt, bias, osh, out);
  return false;
}

void Report() {
  if (!g_nstat) { printf("Remapped layers       : none (layer remapping %s)\n", g_remap_on ? "found no layer" : "disabled"); return; }
  uint32_t hw = 0, cpu = 0;
  for (int i = 0; i < g_nstat; i++) { hw += g_stat[i].hw; cpu += g_stat[i].cpu; }
  printf("\nRemapped layers on the same CFU (no hardware change): %d\n", g_nstat);
  printf("  CFU busy cycles       : %lu\n", (unsigned long)hw);
  printf("  CPU cycles (all)      : %lu\n", (unsigned long)cpu);
  printf("layer                     input          ->  out         hwcyc    cpucyc  jobs\n");
  for (int i = 0; i < g_nstat; i++) {
    const Stat& s = g_stat[i];
    printf("%-24s %3dx%3dx%-4d -> %3dx%3dx%-4d %8lu %9lu  %lu\n", s.kind, s.H, s.W, s.C, s.oh, s.ow, s.P,
           (unsigned long)s.hw, (unsigned long)s.cpu, (unsigned long)s.jobs);
  }
}

}  // namespace remap
}  // namespace fused
}  // namespace tflite
