// sherpa-onnx/csrc/keyword-spotter.cc
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/keyword-spotter.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/keyword-spotter-impl.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/transducer-keyword-decoder.h"

namespace sherpa_onnx {

std::string KeywordResult::AsJsonString() const {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << "{";
  os << "\"start_time\":" << std::fixed << std::setprecision(2) << start_time
     << ", ";

  os << "\"keyword\""
     << ": ";
  os << QuoteJsonString(keyword) << ", ";

  os << "\""
     << "timestamps"
     << "\""
     << ": ";
  os << "[";

  std::string sep = "";
  for (auto t : timestamps) {
    os << sep << std::fixed << std::setprecision(2) << t;
    sep = ", ";
  }
  os << "], ";

  os << "\""
     << "tokens"
     << "\""
     << ":";
  os << "[";

  sep = "";
  auto oldFlags = os.flags();
  for (const auto &t : tokens) {
    if (t.size() == 1 && static_cast<uint8_t>(t[0]) > 0x7f) {
      const uint8_t *p = reinterpret_cast<const uint8_t *>(t.c_str());
      os << sep << "\""
         << "<0x" << std::hex << std::uppercase << static_cast<uint32_t>(p[0])
         << ">"
         << "\"";
      os.flags(oldFlags);
    } else {
      os << sep << QuoteJsonString(t);
    }
    sep = ", ";
  }
  os << "]";
  os << "}";

  return os.str();
}

void KeywordSpotterConfig::Register(ParseOptions *po) {
  feat_config.Register(po);
  model_config.Register(po);

  po->Register("max-active-paths", &max_active_paths,
               "beam size used in modified beam search.");
  po->Register("num-trailing-blanks", &num_trailing_blanks,
               "The number of trailing blanks should have after the keyword.");
  po->Register("keywords-score", &keywords_score,
               "The bonus score for each token in context word/phrase.");
  po->Register("keywords-threshold", &keywords_threshold,
               "The acoustic threshold (probability) to trigger the keywords.");
  po->Register(
      "keywords-file", &keywords_file,
      "The file containing keywords, one word/phrase per line, and for each"
      "phrase the bpe/cjkchar are separated by a space. For example: "
      "▁HE LL O ▁WORLD"
      "你 好 世 界");
}

float KeywordSpotterImpl::FeatureFrameShiftSeconds(
    const FeatureExtractorConfig &feat) {
  // Match the integer sample step used by kaldi-native-fbank's WindowShift().
  const float shift = feat.sampling_rate * 0.001f * feat.frame_shift_ms;
  if (!std::isfinite(shift) || shift < 1 ||
      static_cast<double>(shift) > std::numeric_limits<int32_t>::max()) {
    return 0;
  }

  return static_cast<int32_t>(shift) / static_cast<float>(feat.sampling_rate);
}

// The keyword spotter reads keywords that are already split into tokens and
// never builds a BPE encoder, so unlike the streaming recognizer it does not
// need bpe_vocab. Clearing modeling_unit skips that check and keeps every
// other check of the model config.
static OnlineModelConfig ModelConfigToValidate(
    const OnlineModelConfig &config) {
  OnlineModelConfig ans = config;
  ans.modeling_unit.clear();
  return ans;
}

// 'validate_model' validates the model config, and 'exists' resolves a path,
// either against the file system or against a resource manager.
template <typename ValidateModel, typename Exists>
static bool ValidateKeywordSpotterConfig(const KeywordSpotterConfig &config,
                                         const ValidateModel &validate_model,
                                         const Exists &exists) {
  const auto &model = config.model_config;
  if (model.provider_config.provider == "qnn") {
    SHERPA_ONNX_LOGE("QNN is not yet supported for keyword spotting");
    return false;
  }

  if (model.transducer.encoder.empty() || !model.paraformer.encoder.empty() ||
      !model.paraformer.decoder.empty() || !model.wenet_ctc.model.empty() ||
      !model.zipformer2_ctc.model.empty() || !model.nemo_ctc.model.empty() ||
      !model.t_one_ctc.model.empty() || !model.kaldi.model_dir.empty()) {
    SHERPA_ONNX_LOGE("Keyword spotting requires a supported transducer");
    return false;
  }
#if !SHERPA_ONNX_ENABLE_RKNN
  if (model.provider_config.provider == "rknn") {
    SHERPA_ONNX_LOGE("Rebuild with -DSHERPA_ONNX_ENABLE_RKNN=ON to use RKNN");
    return false;
  }
#endif

  const auto &feat = config.feat_config;
  if (feat.sampling_rate <= 0 || feat.feature_dim <= 0) {
    SHERPA_ONNX_LOGE("Expected positive sample rate and feature dimension");
    return false;
  }

  if (KeywordSpotterImpl::FeatureFrameShiftSeconds(feat) == 0) {
    SHERPA_ONNX_LOGE(
        "Frame shift must be at least one sample and fit in int32_t. "
        "Got %g ms at %d Hz.",
        feat.frame_shift_ms, feat.sampling_rate);
    return false;
  }

  if (config.max_active_paths <= 0 || config.num_trailing_blanks < 0) {
    SHERPA_ONNX_LOGE(
        "Expected max_active_paths > 0 and num_trailing_blanks >= 0");
    return false;
  }
  if (!std::isfinite(config.keywords_score) ||
      !std::isfinite(config.keywords_threshold) ||
      config.keywords_threshold < 0 || config.keywords_threshold > 1) {
    SHERPA_ONNX_LOGE("Expected a finite keyword score and threshold in [0, 1]");
    return false;
  }

  // If both keywords_buf and keywords_file are given, keywords_buf is used.
  if (config.keywords_file.empty() && config.keywords_buf.empty()) {
    SHERPA_ONNX_LOGE(
        "Please provide either a keywords-file or the keywords-buf");
    return false;
  }

#ifndef SHERPA_ONNX_ENABLE_WASM_KWS
  // due to the limitations of the wasm file system,
  // keywords file will be packaged into the sherpa-onnx-wasm-kws-main.data file
  // Solution: take keyword_file variable is directly
  // parsed as a string of keywords
  if (config.keywords_buf.empty() && !exists(config.keywords_file)) {
    SHERPA_ONNX_LOGE("Keywords file '%s' does not exist.",
                     config.keywords_file.c_str());
    return false;
  }
#endif

  return validate_model();
}

bool KeywordSpotterConfig::Validate() const {
  return ValidateKeywordSpotterConfig(
      *this,
      [this]() -> bool {
        return ModelConfigToValidate(model_config).Validate();
      },
      [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool KeywordSpotterConfig::Validate(Manager *mgr) const {
  return ValidateKeywordSpotterConfig(
      *this,
      [this, mgr]() -> bool {
        return ModelConfigToValidate(model_config).Validate(mgr);
      },
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool KeywordSpotterConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool KeywordSpotterConfig::Validate(NativeResourceManager *mgr) const;
#endif

std::string KeywordSpotterConfig::ToString() const {
  std::ostringstream os;

  os << "KeywordSpotterConfig(";
  os << "feat_config=" << feat_config.ToString() << ", ";
  os << "model_config=" << model_config.ToString() << ", ";
  os << "max_active_paths=" << max_active_paths << ", ";
  os << "num_trailing_blanks=" << num_trailing_blanks << ", ";
  os << "keywords_score=" << keywords_score << ", ";
  os << "keywords_threshold=" << keywords_threshold << ", ";
  os << "keywords_file=\"" << keywords_file << "\")";

  return os.str();
}

KeywordSpotter::KeywordSpotter(const KeywordSpotterConfig &config)
    : impl_(KeywordSpotterImpl::Create(config)) {}

template <typename Manager>
KeywordSpotter::KeywordSpotter(Manager *mgr, const KeywordSpotterConfig &config)
    : impl_(KeywordSpotterImpl::Create(mgr, config)) {}

KeywordSpotter::~KeywordSpotter() = default;

std::unique_ptr<OnlineStream> KeywordSpotter::CreateStream() const {
  return impl_->CreateStream();
}

std::unique_ptr<OnlineStream> KeywordSpotter::CreateStream(
    const std::string &keywords) const {
  if (keywords.empty()) {
    return CreateStream();
  }
  return impl_->CreateStream(keywords);
}

bool KeywordSpotter::IsReady(OnlineStream *s) const {
  return s && s->GetKeywordResult().owner == impl_->owner && impl_->IsReady(s);
}

void KeywordSpotter::Reset(OnlineStream *s) const {
  if (s && s->GetKeywordResult().owner == impl_->owner) {
    impl_->Reset(s);
  }
}

void KeywordSpotter::DecodeStreams(OnlineStream **ss, int32_t n) const {
  if (n <= 0) {
    return;
  }

  if (!ss) {
    SHERPA_ONNX_LOGE("Keyword stream array is null");
    return;
  }

  // Validate the entire batch before advancing any stream.
  std::unordered_set<OnlineStream *> seen;
  for (int32_t i = 0; i < n; ++i) {
    if (!IsReady(ss[i])) {
      if (!ss[i]) {
        SHERPA_ONNX_LOGE("Keyword stream at index %d is null", i);
      } else if (ss[i]->GetKeywordResult().owner != impl_->owner) {
        SHERPA_ONNX_LOGE(
            "Keyword stream at index %d belongs to another spotter", i);
      } else {
        SHERPA_ONNX_LOGE("Keyword stream at index %d is not ready", i);
      }
      return;
    }

    if (n > 1 && !seen.insert(ss[i]).second) {
      SHERPA_ONNX_LOGE("Duplicate keyword stream at index %d", i);
      return;
    }
  }
  impl_->DecodeStreams(ss, n);
}

KeywordResult KeywordSpotter::GetResult(OnlineStream *s) const {
  if (!s || s->GetKeywordResult().owner != impl_->owner) {
    return {};
  }
  return impl_->GetResult(s);
}

#if __ANDROID_API__ >= 9
template KeywordSpotter::KeywordSpotter(AAssetManager *mgr,
                                        const KeywordSpotterConfig &config);
#endif

#if __OHOS__
template KeywordSpotter::KeywordSpotter(NativeResourceManager *mgr,
                                        const KeywordSpotterConfig &config);
#endif

}  // namespace sherpa_onnx
