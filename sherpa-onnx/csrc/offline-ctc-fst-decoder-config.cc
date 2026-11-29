// sherpa-onnx/csrc/offline-ctc-fst-decoder-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-ctc-fst-decoder-config.h"

#include <sstream>
#include <string>

#include "kaldi-decoder/csrc/faster-decoder.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

std::string OfflineCtcFstDecoderConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineCtcFstDecoderConfig(";
  os << "graph=\"" << graph << "\", ";
  os << "max_active=" << max_active << ")";

  return os.str();
}

void OfflineCtcFstDecoderConfig::Register(ParseOptions *po) {
  std::string prefix = "ctc";
  ParseOptions p(prefix, po);

  p.Register("graph", &graph, "Path to H.fst, HL.fst, or HLG.fst");

  p.Register("max-active", &max_active,
             "Decoder max active states.  Larger->slower; more accurate");
}

bool OfflineCtcFstDecoderConfig::Validate() const {
  if (!graph.empty() && !FileExists(graph)) {
    SHERPA_ONNX_LOGE("graph: '%s' does not exist", graph.c_str());
    return false;
  }

  // The decoder is always created with the default min_active of
  // kaldi_decoder::FasterDecoderOptions, and kaldi_decoder::FasterDecoder
  // throws if max_active is not greater than min_active.
  int32_t min_active = kaldi_decoder::FasterDecoderOptions().min_active;
  if (max_active <= min_active) {
    SHERPA_ONNX_LOGE("max_active must be greater than %d. Given: %d",
                     min_active, max_active);
    return false;
  }

  return true;
}

}  // namespace sherpa_onnx
