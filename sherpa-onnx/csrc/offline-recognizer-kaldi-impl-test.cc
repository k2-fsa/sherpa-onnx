// sherpa-onnx/csrc/offline-recognizer-kaldi-impl-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/kaldi-decoder.h"
#include "sherpa-onnx/csrc/kaldi-model-meta-data.h"
#include "sherpa-onnx/csrc/offline-stream.h"

namespace sherpa_onnx {

// Per-stream options (SetOption) of the kaldi recognizer resolve
// against the model defaults.  Model-free: just the stream + the meta
// POD.
TEST(OfflineRecognizerKaldiImpl, ResolveDecodeOptionDefaults) {
  KaldiModelMetaData meta;
  meta.beam = 9.5f;
  meta.max_active = 2500;
  meta.min_active = 100;
  meta.lattice_beam = 1.5f;
  meta.acoustic_scale = 0.25f;

  OfflineStream stream;
  KaldiDecodeOptions opts = ResolveKaldiDecodeOptions(&stream, meta);
  EXPECT_FLOAT_EQ(opts.beam, 9.5f);
  EXPECT_EQ(opts.max_active, 2500);
  EXPECT_EQ(opts.min_active, 100);
  EXPECT_FLOAT_EQ(opts.lattice_beam, 1.5f);
  EXPECT_FLOAT_EQ(opts.acoustic_scale, 0.25f);
  EXPECT_FLOAT_EQ(opts.graph_scale, 0.9f);
}

TEST(OfflineRecognizerKaldiImpl, ResolveDecodeOptionOverrides) {
  KaldiModelMetaData meta;

  OfflineStream stream;
  stream.SetOption("beam", "13.5");
  stream.SetOption("max_active", "4000");
  stream.SetOption("min_active", "50");
  stream.SetOption("lattice_beam", "2.5");
  stream.SetOption("acoustic_scale", "0.5");
  stream.SetOption("graph_scale", "1.0");
  stream.SetOption("unknown_key", "ignored");

  KaldiDecodeOptions opts = ResolveKaldiDecodeOptions(&stream, meta);
  EXPECT_FLOAT_EQ(opts.beam, 13.5f);
  EXPECT_EQ(opts.max_active, 4000);
  EXPECT_EQ(opts.min_active, 50);
  EXPECT_FLOAT_EQ(opts.lattice_beam, 2.5f);
  EXPECT_FLOAT_EQ(opts.acoustic_scale, 0.5f);
  EXPECT_FLOAT_EQ(opts.graph_scale, 1.0f);
}

}  // namespace sherpa_onnx
