// sherpa-onnx/csrc/offline-cohere-transcribe-modified-beam-search-decoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cohere-transcribe-modified-beam-search-decoder.h"

#include <array>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {

namespace {

struct SelfKVCache {
  Ort::Value k{nullptr};
  Ort::Value v{nullptr};
};

class CohereTranscribeStepper : public AutoregressiveStepper {
 public:
  CohereTranscribeStepper(OfflineCohereTranscribeModel *model,
                          Ort::Value cross_k, Ort::Value cross_v,
                          const std::vector<int64_t> &prompt)
      : model_(model),
        cross_k_(std::move(cross_k)),
        cross_v_(std::move(cross_v)),
        prompt_(prompt) {}

  std::shared_ptr<void> Start(std::vector<float> *logits) override {
    auto cache = model_->GetInitialSelfKVCache();

    return Run(prompt_, 0, std::move(cache.first), std::move(cache.second),
               logits);
  }

  std::shared_ptr<void> Step(int32_t token, int32_t num_tokens,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto *kv = static_cast<SelfKVCache *>(cache.get());
    int64_t offset = static_cast<int64_t>(prompt_.size()) + num_tokens - 1;

    return Run({token}, offset, View(&kv->k), View(&kv->v), logits);
  }

 private:
  std::shared_ptr<void> Run(std::vector<int64_t> tokens, int64_t offset,
                            Ort::Value self_k, Ort::Value self_v,
                            std::vector<float> *logits) {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 2> token_shape{1, static_cast<int64_t>(tokens.size())};
    Ort::Value tokens_tensor =
        Ort::Value::CreateTensor(memory_info, tokens.data(), tokens.size(),
                                 token_shape.data(), token_shape.size());

    Ort::Value offset_tensor =
        Ort::Value::CreateTensor<int64_t>(memory_info, &offset, 1, nullptr, 0);

    auto out = model_->ForwardDecoder(
        std::move(tokens_tensor), std::move(self_k), std::move(self_v),
        View(&cross_k_), View(&cross_v_), std::move(offset_tensor));

    // (1, num_tokens, vocab_size)
    auto shape = std::get<0>(out).GetTensorTypeAndShapeInfo().GetShape();
    const float *p =
        std::get<0>(out).GetTensorData<float>() + (shape[1] - 1) * shape[2];
    logits->assign(p, p + shape[2]);

    auto cache = std::make_shared<SelfKVCache>();
    cache->k = std::move(std::get<1>(out));
    cache->v = std::move(std::get<2>(out));

    return cache;
  }

  OfflineCohereTranscribeModel *model_;  // not owned
  Ort::Value cross_k_;
  Ort::Value cross_v_;
  const std::vector<int64_t> &prompt_;
};

}  // namespace

std::vector<OfflineCohereTranscribeDecoderResult>
OfflineCohereTranscribeModifiedBeamSearchDecoder::Decode(
    Ort::Value cross_k, Ort::Value cross_v, const std::vector<int64_t> &prompt,
    int32_t eos, int32_t num_feature_frames) {
  auto shape = cross_k.GetTensorTypeAndShapeInfo().GetShape();
  if (shape[1] != 1) {
    SHERPA_ONNX_LOGE("This function supports only batch_size==1. Given: %d",
                     static_cast<int32_t>(shape[1]));
    return {};
  }

  int32_t max_tokens = model_->GetMaxNumTokens(
      num_feature_frames, static_cast<int32_t>(prompt.size()));

  CohereTranscribeStepper stepper(model_, std::move(cross_k),
                                  std::move(cross_v), prompt);

  std::vector<OfflineCohereTranscribeDecoderResult> ans(1);
  ans[0].tokens =
      AutoregressiveBeamSearch(&stepper, eos, max_tokens, max_active_paths_);

  return ans;
}

}  // namespace sherpa_onnx
