// mnv3_webcam_app.cc -- full MobileNetV3-small INT8 (5x5, hard-swish, squeeze-excite) on the fused DSC CFU, fed with
// images from a PC webcam program.  It replaces src/mnv3_app.cc (embedded image) of
// mobilenetv3_full_cfu_fused.  Everything below it (cfu.v, driver, kernel hooks, plan) is byte-identical
// to that project: see scripts/check_fused_intact.sh.
//
// The bitstream and this firmware are loaded ONCE.  The firmware then waits for 224x224 RGB images
// (see image_server.h), classifies each one on the fused CFU and prints the result.  No rebuild per picture.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define IMGSRV_MAILBOX 1                    // also accept pictures placed directly in RAM (Renode, see image_server.h)

#include "fused_dsc.h"
#include "image_server.h"
#include "imagenet_labels.h"
#include "models/mnv2/mobilenetv3_small_full_int8.h"
#include "tflite.h"

static const char kMode[] = "fused_dsc_cfu";
static const char kModeText[] = "FUSED DSC CFU (Ex-Dw-Pr, K=3|5, hard-swish, squeeze-and-excite)";

// This model's output is an INT8 softmax (scale 1/256, zero point -128); the image server prints FLOAT32 scores.
// (q + 128) / 256 is exact in float, so score_e6 is the same number mnv3_app.cc prints as "x 10^-6".
static float g_scores[imgsrv::kClasses];

static const float* infer_one(const uint8_t* rgb) {
  tflite_set_input_unsigned(rgb);              // UINT8 RGB -> INT8 input tensor (value - 128)
  tflite::fused::ResetStats();                 // a new inference starts: operator counter back to 0
  tflite_classify();                           // prints the per-op profile and "( N ) cycles total"
  const int8_t* q = tflite_get_output();
  if (q == nullptr) return nullptr;
  int best = 0;
  for (int i = 0; i < imgsrv::kClasses; i++) {
    g_scores[i] = static_cast<float>(static_cast<int>(q[i]) + 128) / 256.0f;
    if (q[i] > q[best]) best = i;
  }
  tflite::fused::PrintReport();                // the same per-block table as mnv3_app.cc
  printf("Top-1 class name  : %s\n", kImagenetLabels[best]);

  int blocks = 0; uint32_t hw = 0, cpu = 0;
  tflite::fused::GetTotals(&blocks, &hw, &cpu);
  printf("@@FUSED blocks=%d hw_cycles=%lu cpu_cycles=%lu\n", blocks,
         (unsigned long)hw, (unsigned long)cpu);
  return g_scores;
}

static void mnv3_webcam_run(void) {
  printf("\n========================================\n");
  printf(" MobileNetV3-small (full) INT8  -  FUSED-CFU WEBCAM SERVER\n");
  printf("========================================\n");
  printf("Model             : mobilenetv3_small_full_int8.tflite\n");
  printf("Input             : 224 x 224 x 3 UINT8 RGB, received from the PC\n");
  printf("Run mode          : %s\n", kModeText);
  printf("========================================\n");
  printf("Loading MobileNetV3 model...\n");
  tflite_load_model(mobilenetv3_small_full_int8, mobilenetv3_small_full_int8_len);
  printf("Model loaded successfully.\n");
  imgsrv::Serve(infer_one, kMode);             // returns when the PC sends "BYE!"
  printf("Webcam server finished - back to the menu.\n");
}

extern "C" void do_proj_menu(void) { mnv3_webcam_run(); }
extern "C" void mnv3_menu(void) { mnv3_webcam_run(); }
extern "C" void mnv2_menu(void) { mnv3_webcam_run(); }
