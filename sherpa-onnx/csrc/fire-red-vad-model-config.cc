// sherpa-onnx/csrc/fire-red-vad-model-config.cc
// Copyright (c) 2026 Xiaomi Corporation

#include "sherpa-onnx/csrc/fire-red-vad-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void FireRedVadModelConfig::Register(ParseOptions *po) {
  po->Register("fire-red-vad-model", &model, "Path to FireRedVAD ONNX model.");

  po->Register("fire-red-vad-threshold", &threshold,
               "Speech probability threshold.");

  po->Register("fire-red-vad-min-silence-duration", &min_silence_duration,
               "Minimum silence duration in seconds to end a segment.");

  po->Register("fire-red-vad-min-speech-duration", &min_speech_duration,
               "Minimum speech duration in seconds to start a segment.");

  po->Register("fire-red-vad-max-speech-duration", &max_speech_duration,
               "Maximum speech duration in seconds before splitting.");
}

bool FireRedVadModelConfig::Validate() const {
  if (model.empty() || !FileExists(model)) {
    SHERPA_ONNX_LOGE("Please provide an existing --fire-red-vad-model");
    return false;
  }

  if (threshold < 0.01f || threshold >= 1.0f || min_silence_duration <= 0 ||
      min_speech_duration <= 0 || max_speech_duration <= 0) {
    SHERPA_ONNX_LOGE("Invalid FireRedVAD threshold or duration");
    return false;
  }

  return true;
}

template <typename Manager>
bool FireRedVadModelConfig::Validate(Manager *mgr) const {
  if (model.empty() || !FileExists(mgr, model)) {
    SHERPA_ONNX_LOGE("Please provide an existing --fire-red-vad-model");
    return false;
  }
  if (threshold < 0.01f || threshold >= 1.0f || min_silence_duration <= 0 ||
      min_speech_duration <= 0 || max_speech_duration <= 0) {
    SHERPA_ONNX_LOGE("Invalid FireRedVAD threshold or duration");
    return false;
  }

  return true;
}

#if __ANDROID_API__ >= 9
template bool FireRedVadModelConfig::Validate(AAssetManager *) const;
#endif

#if __OHOS__
template bool FireRedVadModelConfig::Validate(NativeResourceManager *) const;
#endif

std::string FireRedVadModelConfig::ToString() const {
  std::ostringstream os;
  os << "FireRedVadModelConfig(model=\"" << model
     << "\", threshold=" << threshold
     << ", min_silence_duration=" << min_silence_duration
     << ", min_speech_duration=" << min_speech_duration
     << ", max_speech_duration=" << max_speech_duration << ")";
  return os.str();
}

}  // namespace sherpa_onnx
