// sherpa-onnx/csrc/lite_rt/offline-w2v-bert-ctc-model-litert.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/lite_rt/offline-w2v-bert-ctc-model-litert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>  // NOLINT
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "sherpa-onnx/csrc/lite_rt/macros.h"
#include "sherpa-onnx/csrc/lite_rt/utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// Two filterbank frames of 80 bins become one input row of 160 values.
constexpr int32_t kStack = 2;
constexpr float kRowSeconds = 0.02f;

// Positions in the names given to LiteRtSignatureRunner
constexpr int32_t kFeatures = 0;
constexpr int32_t kLengths = 1;

constexpr int32_t kLogProbs = 0;
constexpr int32_t kLogProbsLengths = 1;

// One fixed length of the model: a signature of a compiled .tflite file.
// A file of several signatures holds its weights once.
class FixedLengthGraph {
 public:
  FixedLengthGraph(LiteRtEnvironment env, LiteRtModel model,
                   LiteRtCompiledModel compiled, LiteRtParamIndex signature,
                   const std::string &path)
      : runner_(env, model, compiled, signature,
                {"input_features", "input_lengths"},
                {"log_probs", "log_probs_lengths"}, path) {
    const auto &features = runner_.InputType(kFeatures);
    const auto &log_probs = runner_.OutputType(kLogProbs);

    const auto is_length = [](const LiteRtRankedTensorType &type) {
      return type.element_type == kLiteRtElementTypeInt32 &&
             type.layout.rank == 1 && type.layout.dimensions[0] == 1;
    };

    const auto is_float_1xnxn = [](const LiteRtRankedTensorType &type) {
      return type.element_type == kLiteRtElementTypeFloat32 &&
             type.layout.rank == 3 && type.layout.dimensions[0] == 1 &&
             type.layout.dimensions[1] > 0 && type.layout.dimensions[2] > 0;
    };

    if (!is_float_1xnxn(features) || features.layout.dimensions[1] < 2 ||
        features.layout.dimensions[2] != 160 || !is_float_1xnxn(log_probs) ||
        !is_length(runner_.InputType(kLengths)) ||
        !is_length(runner_.OutputType(kLogProbsLengths))) {
      SHERPA_ONNX_LOGE(
          "%s is not a w2v-BERT CTC LiteRT graph: each signature must take "
          "input_features float32 (1, P, 160) and input_lengths int32 (1) and "
          "return log_probs float32 (1, F, vocab_size) and log_probs_lengths "
          "int32 (1). Given input_features: %s, input_lengths: %s, "
          "log_probs: %s, log_probs_lengths: %s",
          path.c_str(), ToString(features).c_str(),
          ToString(runner_.InputType(kLengths)).c_str(),
          ToString(log_probs).c_str(),
          ToString(runner_.OutputType(kLogProbsLengths)).c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    positions_ = features.layout.dimensions[1];
    feat_dim_ = features.layout.dimensions[2];
    out_frames_ = log_probs.layout.dimensions[1];
    vocab_size_ = log_probs.layout.dimensions[2];
    output_stride_ = out_frames_ == positions_ ? 1 : 2;

    if (out_frames_ != (positions_ + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT w2v-BERT needs one output per one or two input "
          "rows: %s has %d input rows and %d output frames",
          path.c_str(), positions_, out_frames_);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  int32_t positions() const { return positions_; }
  int32_t feat_dim() const { return feat_dim_; }
  int32_t out_frames() const { return out_frames_; }
  int32_t vocab_size() const { return vocab_size_; }
  int32_t output_stride() const { return output_stride_; }

  // Runs `rows` (at most positions()) rows of normalized features, zero
  // padded; returns the valid output frames and copies them to `out_log_probs`.
  int32_t Run(const float *features, int32_t rows, float *out_log_probs) {
    {
      LiteRtLockedBuffer in(runner_.Input(kFeatures),
                            kLiteRtTensorBufferLockModeWrite);

      size_t valid = static_cast<size_t>(rows) * feat_dim_;
      std::copy_n(features, valid, in.As<float>());

      std::fill(in.As<float>() + valid,
                in.As<float>() + static_cast<size_t>(positions_) * feat_dim_,
                0.0f);
    }

    {
      LiteRtLockedBuffer in(runner_.Input(kLengths),
                            kLiteRtTensorBufferLockModeWrite);
      *in.As<int32_t>() = rows;
    }

    runner_.Run();

    LiteRtLockedBuffer lengths(runner_.Output(kLogProbsLengths),
                               kLiteRtTensorBufferLockModeRead);

    const int32_t frames = *lengths.As<int32_t>();
    if (frames != (rows + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT log_probs_lengths %d disagrees with %d input rows "
          "and output stride %d",
          frames, rows, output_stride_);
      SHERPA_ONNX_EXIT(-1);
    }

    LiteRtLockedBuffer log_probs(runner_.Output(kLogProbs),
                                 kLiteRtTensorBufferLockModeRead);

    std::copy_n(log_probs.As<float>(),
                static_cast<size_t>(frames) * vocab_size_, out_log_probs);

    return frames;
  }

 private:
  LiteRtSignatureRunner runner_;

  int32_t positions_ = 0;  // P, input rows
  int32_t feat_dim_ = 0;   // 160
  int32_t out_frames_ = 0;
  int32_t vocab_size_ = 0;
  int32_t output_stride_ = 1;
};

}  // namespace

class OfflineW2vBertCtcModelLiteRt::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : allocator_{}, env_(CreateLiteRtEnvironment(config.litert_config)) {
    std::vector<std::string> paths;
    SplitStringToVector(config.w2v_bert_ctc.model, ",", true, &paths);

    for (const auto &path : paths) {
      LiteRtModel model = nullptr;
      SHERPA_ONNX_LITERT_CHECK(
          LiteRtCreateModelFromFile(env_, path.c_str(), &model));

      LiteRtCompiledModel compiled =
          CreateLiteRtCompiledModel(env_, model, config.litert_config);

      models_.push_back(model);
      compiled_.push_back(compiled);
      LiteRtParamIndex signatures = 0;
      SHERPA_ONNX_LITERT_CHECK(LiteRtGetNumModelSignatures(model, &signatures));
      for (LiteRtParamIndex s = 0; s < signatures; ++s) {
        graphs_.push_back(
            std::make_unique<FixedLengthGraph>(env_, model, compiled, s, path));
      }
      if (config.debug) {
        bool accelerated = false;
        LiteRtCompiledModelIsFullyAccelerated(compiled, &accelerated);
        SHERPA_ONNX_LOGE(
            "LiteRT %s: %d signature(s), accelerator %s, fully "
            "accelerated: %d",
            path.c_str(), static_cast<int32_t>(signatures),
            config.litert_config.accelerator.c_str(),
            static_cast<int32_t>(accelerated));
      }
    }
    if (graphs_.empty()) {
      SHERPA_ONNX_LOGE("LiteRT model has no signatures");
      SHERPA_ONNX_EXIT(-1);
    }
    std::sort(graphs_.begin(), graphs_.end(),
              [](auto &a, auto &b) { return a->positions() < b->positions(); });
    for (const auto &graph : graphs_) {
      if (graph->vocab_size() != graphs_[0]->vocab_size() ||
          graph->feat_dim() != graphs_[0]->feat_dim() ||
          graph->output_stride() != graphs_[0]->output_stride()) {
        SHERPA_ONNX_LOGE(
            "The LiteRT graphs differ in vocabulary, features "
            "or output stride");
        SHERPA_ONNX_EXIT(-1);
      }
      if (config.debug) {
        SHERPA_ONNX_LOGE(
            "LiteRT length: %d input rows (%.1f s), %d output "
            "frames, vocabulary %d",
            graph->positions(), graph->positions() * kRowSeconds,
            graph->out_frames(), graph->vocab_size());
      }
    }
  }

  ~Impl() {
    graphs_.clear();

    for (auto compiled : compiled_) {
      LiteRtDestroyCompiledModel(compiled);
    }

    for (auto model : models_) {
      LiteRtDestroyModel(model);
    }

    LiteRtDestroyEnvironment(env_);
  }

  std::vector<Ort::Value> Forward(Ort::Value features,
                                  Ort::Value features_length) {
    auto shape = features.GetTensorTypeAndShapeInfo().GetShape();
    const int32_t feat_dim = graphs_[0]->feat_dim();
    if (shape[0] != 1 || shape[2] != feat_dim) {
      SHERPA_ONNX_LOGE(
          "A LiteRT w2v-BERT CTC graph takes one utterance of %d-dimensional "
          "features per call. Given: batch %d, dimension %d",
          feat_dim, static_cast<int32_t>(shape[0]),
          static_cast<int32_t>(shape[2]));
      SHERPA_ONNX_EXIT(-1);
    }
    const auto rows =
        static_cast<int32_t>(features_length.GetTensorData<int64_t>()[0]);
    auto fits = std::find_if(graphs_.begin(), graphs_.end(), [rows](auto &g) {
      return g->positions() >= rows;
    });
    if (fits == graphs_.end()) {
      SHERPA_ONNX_LOGE(
          "Utterance length %d rows (%.1f s) exceeds the longest supplied "
          "LiteRT graph (%d rows, %.1f s)",
          rows, rows * kRowSeconds, graphs_.back()->positions(),
          graphs_.back()->positions() * kRowSeconds);
      SHERPA_ONNX_EXIT(-1);
    }
    FixedLengthGraph &graph = **fits;
    const int32_t stride = graph.output_stride();
    const int32_t expected_frames = (rows + stride - 1) / stride;
    const int32_t vocab = graph.vocab_size();

    std::array<int64_t, 3> out_shape = {1, expected_frames, vocab};
    Ort::Value log_probs = Ort::Value::CreateTensor<float>(
        allocator_, out_shape.data(), out_shape.size());

    int32_t frames = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      frames = graph.Run(features.GetTensorData<float>(), rows,
                         log_probs.GetTensorMutableData<float>());
    }

    std::array<int64_t, 1> length_shape = {1};
    Ort::Value log_probs_length = Ort::Value::CreateTensor<int64_t>(
        allocator_, length_shape.data(), length_shape.size());
    log_probs_length.GetTensorMutableData<int64_t>()[0] = frames;

    std::vector<Ort::Value> ans;
    ans.push_back(std::move(log_probs));
    ans.push_back(std::move(log_probs_length));
    return ans;
  }

  int32_t VocabSize() const { return graphs_[0]->vocab_size(); }
  int32_t SubsamplingFactor() const {
    return kStack * graphs_[0]->output_stride();
  }
  OrtAllocator *Allocator() { return allocator_; }

 private:
  Ort::AllocatorWithDefaultOptions allocator_;
  LiteRtEnvironment env_ = nullptr;
  std::vector<LiteRtModel> models_;
  std::vector<LiteRtCompiledModel> compiled_;
  // Every signature of every file, shortest first.
  std::vector<std::unique_ptr<FixedLengthGraph>> graphs_;
  std::mutex mutex_;
};

OfflineW2vBertCtcModelLiteRt::OfflineW2vBertCtcModelLiteRt(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflineW2vBertCtcModelLiteRt::~OfflineW2vBertCtcModelLiteRt() = default;

std::vector<Ort::Value> OfflineW2vBertCtcModelLiteRt::Forward(
    Ort::Value features, Ort::Value features_length) {
  return impl_->Forward(std::move(features), std::move(features_length));
}

int32_t OfflineW2vBertCtcModelLiteRt::VocabSize() const {
  return impl_->VocabSize();
}

int32_t OfflineW2vBertCtcModelLiteRt::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

OrtAllocator *OfflineW2vBertCtcModelLiteRt::Allocator() const {
  return impl_->Allocator();
}

void OfflineW2vBertCtcModelLiteRt::NormalizeFeatures(float *features,
                                                     int32_t num_frames,
                                                     int32_t feat_dim) const {
  if (num_frames < 2) {
    std::fill_n(features, static_cast<size_t>(num_frames) * feat_dim, 0.0f);
    return;
  }
  constexpr double kEps = 1e-7;
  for (int32_t d = 0; d < feat_dim; ++d) {
    double sum = 0.0;
    for (int32_t t = 0; t < num_frames; ++t) {
      sum += features[static_cast<size_t>(t) * feat_dim + d];
    }
    const double mean = sum / num_frames;
    double sq = 0.0;
    for (int32_t t = 0; t < num_frames; ++t) {
      double diff = features[static_cast<size_t>(t) * feat_dim + d] - mean;
      sq += diff * diff;
    }
    const double inv_std = 1.0 / std::sqrt(sq / (num_frames - 1) + kEps);
    for (int32_t t = 0; t < num_frames; ++t) {
      float &v = features[static_cast<size_t>(t) * feat_dim + d];
      v = static_cast<float>((v - mean) * inv_std);
    }
  }
}

}  // namespace sherpa_onnx
