// sherpa-onnx/csrc/qnn/offline-nemo-transducer-encoder-qnn.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/qnn/offline-nemo-transducer-encoder-qnn.h"

#include <algorithm>
#include <memory>
#include <mutex>  // NOLINT
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/qnn/qnn-backend.h"
#include "sherpa-onnx/csrc/qnn/qnn-model.h"

namespace sherpa_onnx {

namespace {

constexpr const char *kFeatures = "audio_signal";
constexpr const char *kLength = "length";

// Context dropped at each inner edge of a window, in feature frames (10 ms).
constexpr int32_t kContextFrames = 160;

}  // namespace

class OfflineNeMoTransducerEncoderQnn::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config) {
    const auto &qnn = config.transducer.qnn_config;
    backend_ = std::make_unique<QnnBackend>(
        qnn.backend_lib, QnnBackendOptions{config.debug, qnn.htp_perf_mode});
    if (!backend_->IsInitialized()) {
      throw std::runtime_error("Failed to initialize the QNN backend from '" +
                               qnn.backend_lib + "'");
    }

    model_ = std::make_unique<QnnModel>(qnn.context_binary, qnn.system_lib,
                                        backend_.get(), BinaryContextTag{},
                                        config.debug);
    CheckModel();

    if (config.debug) {
      SHERPA_ONNX_LOGE(
          "QNN encoder: window %d frames, feat_dim %d, encoder_dim %d, "
          "subsampling %d",
          window_, feat_dim_, encoder_dim_, subsampling_);
    }
  }

  std::vector<float> Run(const float *features, int32_t num_frames) {
    if (num_frames <= 0) {
      return {};
    }

    // Window starts are multiples of the subsampling factor, so that all
    // windows share one output frame grid.
    int32_t context = kContextFrames / subsampling_ * subsampling_;
    int32_t step = window_ - 2 * context;
    int32_t last_start = num_frames <= window_
                             ? 0
                             : (num_frames - window_ + subsampling_ - 1) /
                                   subsampling_ * subsampling_;

    // Row-major (num_output_frames, encoder_dim)
    std::vector<float> frames;

    int32_t start = 0;
    while (true) {
      int32_t valid = std::min(window_, num_frames - start);
      int32_t num_out = 0;
      std::vector<float> out =
          RunWindow(features + start * feat_dim_, valid, &num_out);

      bool is_last = start == last_start;
      if (!is_last && num_out != window_out_) {
        throw std::runtime_error("The QNN encoder returned " +
                                 std::to_string(num_out) + " of " +
                                 std::to_string(window_out_) + " frames");
      }

      int32_t offset = start / subsampling_;
      int32_t begin = static_cast<int32_t>(frames.size()) / encoder_dim_;
      int32_t end =
          offset + (is_last ? num_out : num_out - context / subsampling_);
      for (int32_t t = begin; t < end; ++t) {
        for (int32_t d = 0; d != encoder_dim_; ++d) {
          frames.push_back(out[d * window_out_ + t - offset]);
        }
      }

      if (is_last) {
        break;
      }
      start = std::min(start + step, last_start);
    }

    int32_t total = static_cast<int32_t>(frames.size()) / encoder_dim_;
    std::vector<float> ans(frames.size());
    for (int32_t t = 0; t != total; ++t) {
      for (int32_t d = 0; d != encoder_dim_; ++d) {
        ans[d * total + t] = frames[t * encoder_dim_ + d];
      }
    }

    return ans;
  }

  int32_t FeatureDim() const { return feat_dim_; }
  int32_t EncoderDim() const { return encoder_dim_; }

 private:
  // Return row-major (encoder_dim_, window_out_), of which the first *num_out
  // frames are valid.
  std::vector<float> RunWindow(const float *features, int32_t num_frames,
                               int32_t *num_out) {
    std::vector<float> x(feat_dim_ * window_);
    for (int32_t t = 0; t != num_frames; ++t) {
      for (int32_t c = 0; c != feat_dim_; ++c) {
        x[c * window_ + t] = features[t * feat_dim_ + c];
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if (!model_->SetInputTensorData(kFeatures, x.data(), x.size()) ||
        !model_->SetInputTensorData(kLength, &num_frames, 1) ||
        !model_->Run()) {
      throw std::runtime_error("Failed to run the QNN encoder");
    }

    auto length = model_->GetOutputTensorDataInt32(length_name_);
    auto out = model_->GetOutputTensorData(out_name_);
    if (length.size() != 1 || length[0] < 0 || length[0] > window_out_ ||
        out.size() != static_cast<size_t>(encoder_dim_) * window_out_) {
      throw std::runtime_error("Unexpected output from the QNN encoder");
    }

    *num_out = length[0];

    return out;
  }

  std::vector<int32_t> CheckedShape(const std::string &name, size_t rank) {
    if (!model_->HasTensor(name)) {
      throw std::runtime_error("The QNN encoder has no tensor " + name);
    }

    auto shape = model_->TensorShape(name);
    if (shape.size() != rank || shape[0] != 1 ||
        std::any_of(shape.begin(), shape.end(),
                    [](int32_t d) { return d <= 0; })) {
      throw std::runtime_error("Unexpected shape for QNN encoder tensor " +
                               name);
    }

    return shape;
  }

  void CheckModel() {
    auto x = CheckedShape(kFeatures, 3);  // (1, feat_dim, frames)
    CheckedShape(kLength, 1);

    // The encoder output, and the number of its valid frames
    const auto &names = model_->OutputTensorNames();
    if (names.size() != 2) {
      throw std::runtime_error(
          "The QNN encoder should have 2 outputs. Given: " +
          std::to_string(names.size()));
    }
    bool first_is_length = model_->TensorShape(names[0]).size() == 1;
    length_name_ = names[first_is_length ? 0 : 1];
    out_name_ = names[first_is_length ? 1 : 0];
    auto y = CheckedShape(out_name_, 3);  // (1, encoder_dim, frames)
    CheckedShape(length_name_, 1);

    feat_dim_ = x[1];
    window_ = x[2];
    encoder_dim_ = y[1];
    window_out_ = y[2];
    subsampling_ = window_ / window_out_;

    if (subsampling_ < 1 || window_ != window_out_ * subsampling_ ||
        window_ <= 2 * kContextFrames) {
      std::ostringstream os;
      os << "The QNN encoder should map (1, feat_dim, T) to (1, encoder_dim, "
            "T / subsampling_factor), where T is a multiple of the subsampling "
            "factor and more than "
         << 2 * kContextFrames << ". Given (1, " << feat_dim_ << ", " << window_
         << ") -> (1, " << encoder_dim_ << ", " << window_out_ << ")";
      throw std::runtime_error(os.str());
    }
  }

 private:
  std::mutex mutex_;

  std::unique_ptr<QnnBackend> backend_;
  std::unique_ptr<QnnModel> model_;

  std::string out_name_;
  std::string length_name_;

  int32_t feat_dim_ = 0;
  int32_t window_ = 0;
  int32_t encoder_dim_ = 0;
  int32_t window_out_ = 0;
  int32_t subsampling_ = 0;
};

OfflineNeMoTransducerEncoderQnn::OfflineNeMoTransducerEncoderQnn(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflineNeMoTransducerEncoderQnn::~OfflineNeMoTransducerEncoderQnn() = default;

std::vector<float> OfflineNeMoTransducerEncoderQnn::Run(
    const float *features, int32_t num_frames) const {
  return impl_->Run(features, num_frames);
}

int32_t OfflineNeMoTransducerEncoderQnn::FeatureDim() const {
  return impl_->FeatureDim();
}

int32_t OfflineNeMoTransducerEncoderQnn::EncoderDim() const {
  return impl_->EncoderDim();
}

}  // namespace sherpa_onnx
