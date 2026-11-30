// sherpa-onnx/csrc/offline-w2v-bert-ctc-litert-model.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-w2v-bert-ctc-litert-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>  // NOLINT
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

// LiteRT's C API reports failure by status; none of these calls can be
// recovered from, so each failure names its call and ends the program.
#define SHERPA_ONNX_LITERT_OK(call)                                 \
  do {                                                              \
    LiteRtStatus litert_status = (call);                            \
    if (litert_status != kLiteRtStatusOk) {                         \
      SHERPA_ONNX_LOGE("LiteRT call failed with status %d: %s",     \
                       static_cast<int32_t>(litert_status), #call); \
      SHERPA_ONNX_EXIT(-1);                                         \
    }                                                               \
  } while (0)

namespace sherpa_onnx {

namespace {

// Two filterbank frames of 80 bins become one input row of 160 values.
constexpr int32_t kStack = 2;
constexpr float kRowSeconds = 0.02f;

// The graph's inputs and outputs by name; an enumerator is the name's
// position in its list.
constexpr const char *kInputNames[] = {"input_features", "input_lengths"};
constexpr const char *kOutputNames[] = {"log_probs", "log_probs_lengths"};
enum Input { kFeatures = 0, kLengths = 1 };
enum Output { kLogProbs = 0, kLogProbsLengths = 1 };

// One input or output of a signature, with the buffer it is run on.
struct Port {
  LiteRtTensorBuffer buffer = nullptr;
  LiteRtRankedTensorType type;
  LiteRtTensorBufferRequirements requirements = nullptr;
};

// Locks a tensor buffer for the lifetime of the object.
class Locked {
 public:
  Locked(LiteRtTensorBuffer buffer, LiteRtTensorBufferLockMode mode)
      : buffer_(buffer) {
    SHERPA_ONNX_LITERT_OK(LiteRtLockTensorBuffer(buffer_, &memory_, mode));
  }
  ~Locked() { LiteRtUnlockTensorBuffer(buffer_); }
  Locked(const Locked &) = delete;
  Locked &operator=(const Locked &) = delete;

  template <typename T>
  T *As() const {
    return static_cast<T *>(memory_);
  }

 private:
  LiteRtTensorBuffer buffer_;
  void *memory_ = nullptr;
};

// One fixed length of the model: a signature of a compiled .tflite file,
// with its own buffers. A file of several signatures holds its weights once.
class FixedLengthGraph {
 public:
  FixedLengthGraph(LiteRtEnvironment env, LiteRtModel model,
                   LiteRtCompiledModel compiled, LiteRtParamIndex signature,
                   const std::string &path)
      : compiled_(compiled), signature_(signature) {
    LiteRtSignature handle;
    SHERPA_ONNX_LITERT_OK(LiteRtGetModelSignature(model, signature, &handle));
    inputs_ = Ports(handle, true, kInputNames, &input_index_);
    outputs_ = Ports(handle, false, kOutputNames, &output_index_);
    const auto &features = In(kFeatures).type.layout;
    const auto &log_probs = Out(kLogProbs).type.layout;
    const auto is_length = [](const Port &port) {
      return port.type.element_type == kLiteRtElementTypeInt32 &&
             port.type.layout.rank == 1 && port.type.layout.dimensions[0] == 1;
    };
    if (features.rank != 3 || features.dimensions[0] != 1 ||
        log_probs.rank != 3 || features.dimensions[1] < 2 ||
        features.dimensions[2] != 160 || log_probs.dimensions[0] != 1 ||
        log_probs.dimensions[1] <= 0 || log_probs.dimensions[2] <= 0 ||
        In(kFeatures).type.element_type != kLiteRtElementTypeFloat32 ||
        Out(kLogProbs).type.element_type != kLiteRtElementTypeFloat32 ||
        !is_length(In(kLengths)) || !is_length(Out(kLogProbsLengths))) {
      SHERPA_ONNX_LOGE(
          "%s is not a w2v-BERT CTC LiteRT graph: each signature must take "
          "input_features (1, P, 160) and input_lengths int32 (1) and return "
          "log_probs (1, F, vocab_size) and log_probs_lengths int32 (1).",
          path.c_str());
      SHERPA_ONNX_EXIT(-1);
    }
    positions_ = features.dimensions[1];
    feat_dim_ = features.dimensions[2];
    out_frames_ = log_probs.dimensions[1];
    vocab_size_ = log_probs.dimensions[2];
    output_stride_ = out_frames_ == positions_ ? 1 : 2;
    if (out_frames_ != (positions_ + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT w2v-BERT needs one output per one or two input "
          "rows: %s has %d input rows and %d output frames",
          path.c_str(), positions_, out_frames_);
      SHERPA_ONNX_EXIT(-1);
    }
    for (auto *ports : {&inputs_, &outputs_}) {
      for (auto &port : *ports) {
        if (port.type.layout.has_strides) {
          SHERPA_ONNX_LOGE("LiteRT w2v-BERT needs contiguous tensors: %s",
                           path.c_str());
          SHERPA_ONNX_EXIT(-1);
        }
        SHERPA_ONNX_LITERT_OK(LiteRtCreateManagedTensorBufferFromRequirements(
            env, &port.type, port.requirements, &port.buffer));
      }
    }
  }
  ~FixedLengthGraph() {
    for (auto *ports : {&inputs_, &outputs_}) {
      for (auto &port : *ports) LiteRtDestroyTensorBuffer(port.buffer);
    }
  }
  FixedLengthGraph(const FixedLengthGraph &) = delete;
  FixedLengthGraph &operator=(const FixedLengthGraph &) = delete;

  int32_t positions() const { return positions_; }
  int32_t feat_dim() const { return feat_dim_; }
  int32_t out_frames() const { return out_frames_; }
  int32_t vocab_size() const { return vocab_size_; }
  int32_t output_stride() const { return output_stride_; }

  // Runs `rows` (at most positions()) rows of normalized features, zero
  // padded; returns the valid output frames and copies them to `out_log_probs`.
  int32_t Run(const float *features, int32_t rows, float *out_log_probs) {
    {
      Locked in(In(kFeatures).buffer, kLiteRtTensorBufferLockModeWrite);
      size_t valid = static_cast<size_t>(rows) * feat_dim_;
      std::copy_n(features, valid, in.As<float>());
      std::fill(in.As<float>() + valid,
                in.As<float>() + static_cast<size_t>(positions_) * feat_dim_,
                0.0f);
    }
    {
      Locked in(In(kLengths).buffer, kLiteRtTensorBufferLockModeWrite);
      *in.As<int32_t>() = rows;
    }
    std::array<LiteRtTensorBuffer, 2> in = {inputs_[0].buffer,
                                            inputs_[1].buffer};
    std::array<LiteRtTensorBuffer, 2> out = {outputs_[0].buffer,
                                             outputs_[1].buffer};
    SHERPA_ONNX_LITERT_OK(LiteRtRunCompiledModel(
        compiled_, signature_, in.size(), in.data(), out.size(), out.data()));
    Locked lengths(Out(kLogProbsLengths).buffer,
                   kLiteRtTensorBufferLockModeRead);
    const int32_t frames = *lengths.As<int32_t>();
    if (frames != (rows + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT log_probs_lengths %d disagrees with %d input rows "
          "and output stride %d",
          frames, rows, output_stride_);
      SHERPA_ONNX_EXIT(-1);
    }
    Locked log_probs(Out(kLogProbs).buffer, kLiteRtTensorBufferLockModeRead);
    std::copy_n(log_probs.As<float>(),
                static_cast<size_t>(frames) * vocab_size_, out_log_probs);
    return frames;
  }

 private:
  std::vector<Port> Ports(LiteRtSignature signature, bool input,
                          const char *const (&names)[2],
                          std::array<size_t, 2> *index) {
    LiteRtParamIndex n = 0;
    SHERPA_ONNX_LITERT_OK(input ? LiteRtGetNumSignatureInputs(signature, &n)
                                : LiteRtGetNumSignatureOutputs(signature, &n));
    if (n != std::size(names)) {
      SHERPA_ONNX_LOGE("Expected %d %s in the LiteRT graph, found %d",
                       static_cast<int32_t>(std::size(names)),
                       input ? "inputs" : "outputs", static_cast<int32_t>(n));
      SHERPA_ONNX_EXIT(-1);
    }
    std::vector<Port> ports(n);
    for (LiteRtParamIndex i = 0; i != n; ++i) {
      const char *name = nullptr;
      LiteRtTensor tensor;
      if (input) {
        SHERPA_ONNX_LITERT_OK(LiteRtGetSignatureInputName(signature, i, &name));
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));
        SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelInputBufferRequirements(
            compiled_, signature_, i, &ports[i].requirements));
      } else {
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureOutputName(signature, i, &name));
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor));
        SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelOutputBufferRequirements(
            compiled_, signature_, i, &ports[i].requirements));
      }
      auto found =
          std::find_if(std::begin(names), std::end(names),
                       [name](auto *s) { return std::strcmp(s, name) == 0; });
      if (found == std::end(names)) {
        SHERPA_ONNX_LOGE("Unexpected %s in the LiteRT graph: %s",
                         input ? "input" : "output", name);
        SHERPA_ONNX_EXIT(-1);
      }
      (*index)[found - std::begin(names)] = i;
      SHERPA_ONNX_LITERT_OK(LiteRtGetRankedTensorType(tensor, &ports[i].type));
    }
    return ports;
  }

  const Port &In(Input which) const { return inputs_[input_index_[which]]; }
  const Port &Out(Output which) const { return outputs_[output_index_[which]]; }

  LiteRtCompiledModel compiled_;
  LiteRtParamIndex signature_;
  std::vector<Port> inputs_;   // in the signature's order
  std::vector<Port> outputs_;  // in the signature's order
  std::array<size_t, 2> input_index_ = {0, 1};
  std::array<size_t, 2> output_index_ = {0, 1};
  int32_t positions_ = 0;  // P, input rows
  int32_t feat_dim_ = 0;   // 160
  int32_t out_frames_ = 0;
  int32_t vocab_size_ = 0;
  int32_t output_stride_ = 1;
};

}  // namespace

class OfflineW2vBertCtcLiteRtModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config) : allocator_{} {
    bool npu = config.provider == "npu";
    LiteRtEnvOption env_option;
    env_option.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
    env_option.value.type = kLiteRtAnyTypeString;
    env_option.value.str_value = config.litert_dispatch_dir.c_str();
    SHERPA_ONNX_LITERT_OK(LiteRtCreateEnvironment(
        config.litert_dispatch_dir.empty() ? 0 : 1, &env_option, &env_));

    std::vector<std::string> paths;
    SplitStringToVector(config.w2v_bert_ctc.model, ",", true, &paths);
    for (const auto &path : paths) {
      LiteRtModel model;
      SHERPA_ONNX_LITERT_OK(
          LiteRtCreateModelFromFile(env_, path.c_str(), &model));
      LiteRtOptions options;
      SHERPA_ONNX_LITERT_OK(LiteRtCreateOptions(&options));
      SHERPA_ONNX_LITERT_OK(LiteRtSetOptionsHardwareAccelerators(
          options, npu ? kLiteRtHwAcceleratorNpu : kLiteRtHwAcceleratorCpu));
      LiteRtCompiledModel compiled;
      SHERPA_ONNX_LITERT_OK(
          LiteRtCreateCompiledModel(env_, model, options, &compiled));
      LiteRtDestroyOptions(options);
      models_.push_back(model);
      compiled_.push_back(compiled);
      LiteRtParamIndex signatures = 0;
      SHERPA_ONNX_LITERT_OK(LiteRtGetNumModelSignatures(model, &signatures));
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
            path.c_str(), static_cast<int32_t>(signatures), npu ? "npu" : "cpu",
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
    for (auto compiled : compiled_) LiteRtDestroyCompiledModel(compiled);
    for (auto model : models_) LiteRtDestroyModel(model);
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

OfflineW2vBertCtcLiteRtModel::OfflineW2vBertCtcLiteRtModel(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflineW2vBertCtcLiteRtModel::~OfflineW2vBertCtcLiteRtModel() = default;

std::vector<Ort::Value> OfflineW2vBertCtcLiteRtModel::Forward(
    Ort::Value features, Ort::Value features_length) {
  return impl_->Forward(std::move(features), std::move(features_length));
}

int32_t OfflineW2vBertCtcLiteRtModel::VocabSize() const {
  return impl_->VocabSize();
}

int32_t OfflineW2vBertCtcLiteRtModel::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

OrtAllocator *OfflineW2vBertCtcLiteRtModel::Allocator() const {
  return impl_->Allocator();
}

void OfflineW2vBertCtcLiteRtModel::NormalizeFeatures(float *features,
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
