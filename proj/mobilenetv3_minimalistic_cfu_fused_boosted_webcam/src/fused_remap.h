// fused_remap.h -- run layers that are NOT inverted-residual blocks on the unchanged fused DSC CFU.
//
// The CFU always computes  Expansion 1x1 -> Depthwise 3x3 -> Projection 1x1.  With specially built weights the
// same datapath computes other layers bit-exactly (identity requantisation: multiplier 2^30, shift +1, zero point
// equal to the input zero point, range [-128,127] -> values pass through unchanged):
//   * STEM  : CONV_2D 3x3 with 3 input channels   -> input padded to 8 channels, expansion copies channel c to
//             m = tap*3 + c (27 of M = 32), depthwise channel m keeps only its tap (one-hot), projection = conv weights
//   * DW+PW : DEPTHWISE 3x3 followed by CONV 1x1 (first MobileNet block, no expansion) -> expansion = identity
//   * 1x1   : any other CONV_2D 1x1 that fits the CFU (e.g. the head conv) -> identity expansion, one-hot centre tap
// No hardware change.  Disable at build time with -DFUSED_REMAP=0 or at run time with SetRemapEnabled(false).
#pragma once
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace fused {
namespace remap {

void Reset();
void Report();
// true -> the conv was executed on the CFU (or consumed a pending depthwise) and must be skipped
bool OnConv(const ConvParams& params, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish,
            const int8_t* in, const RuntimeShape& fsh, const int8_t* filt, const int32_t* bias,
            const RuntimeShape& osh, int8_t* out);
// true -> the depthwise was captured (it will be executed together with the following 1x1 conv)
bool OnDepthwise(const DepthwiseParams& params, const int32_t* mult, const int32_t* shift, const RuntimeShape& ish,
                 const int8_t* in, const RuntimeShape& fsh, const int8_t* filt, const int32_t* bias,
                 const RuntimeShape& osh, int8_t* out);
// execute a captured depthwise on the CPU if anything other than its 1x1 conv comes next
void Flush();

}  // namespace remap

void SetRemapEnabled(bool enabled);            // default: FUSED_REMAP (1)

}  // namespace fused
}  // namespace tflite
