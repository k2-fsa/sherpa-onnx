// sherpa-onnx/csrc/voice-activity-detector.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/voice-activity-detector.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/vad-model.h"
#include "sherpa-onnx/csrc/vad-stream-state.h"

namespace sherpa_onnx {

class VoiceActivityDetector::Impl {
 public:
  explicit Impl(const VadModelConfig &config, float buffer_size_in_seconds = 60)
      : model_(VadModel::Create(config)),
        config_(config),
        buffer_size_in_seconds_(buffer_size_in_seconds),
        default_state_(config, model_->SampleRate(), buffer_size_in_seconds) {}

  template <typename Manager>
  Impl(Manager *mgr, const VadModelConfig &config,
       float buffer_size_in_seconds = 60)
      : model_(VadModel::Create(mgr, config)),
        config_(config),
        buffer_size_in_seconds_(buffer_size_in_seconds),
        default_state_(config, model_->SampleRate(), buffer_size_in_seconds) {}

  std::unique_ptr<OnlineStream> CreateStream() const {
    auto stream = std::make_unique<OnlineStream>();
    stream->SetVadStreamState(std::make_unique<VadStreamState>(
        config_, model_->SampleRate(), buffer_size_in_seconds_, owner_));
    return stream;
  }

  bool IsReady(const OnlineStream *stream) const {
    return GetState(stream).IsReady(model_.get());
  }

  void Process(const OnlineStream *stream) const {
    // The model is shared by every stream of this detector, so the
    // windows of one stream must not interleave with those of
    // another stream.
    std::scoped_lock model_lock(model_mutex_);
    GetState(stream).Process(model_.get());
  }

  bool IsSpeechDetected(const OnlineStream *stream) const {
    return GetState(stream).IsSpeechDetected();
  }

  SpeechSegment CurrentSpeechSegment(const OnlineStream *stream) const {
    return GetState(stream).CurrentSpeechSegment();
  }

  bool Empty(const OnlineStream *stream) const {
    return GetState(stream).Empty();
  }

  void Pop(const OnlineStream *stream) { GetState(stream).Pop(); }

  void Clear(const OnlineStream *stream) const { GetState(stream).Clear(); }

  const SpeechSegment &Front(const OnlineStream *stream) const {
    return GetState(stream).Front();
  }

  void Reset(const OnlineStream *stream) const { GetState(stream).Reset(); }

  void Flush(const OnlineStream *stream) const {
    std::scoped_lock model_lock(model_mutex_);
    auto &state = GetState(stream);
    state.InputFinished();
    state.Flush(model_.get());
  }

  float Compute(const float *samples, int32_t n) {
    std::scoped_lock model_lock(model_mutex_);
    return default_state_.Compute(model_.get(), samples, n);
  }

  void AcceptWaveform(const float *samples, int32_t n) {
    std::scoped_lock model_lock(model_mutex_);
    // The samples API feeds the default stream, which the detector
    // drains here, so its callers never drive IsReady()/Process()
    // themselves.
    if (n <= 0) {
      return;
    }

    // Feed and drain in bounded chunks so passing a long recording does not
    // duplicate it in default_state_.samples_ and pin that capacity for the
    // lifetime of the detector.
    int32_t chunk_size = std::max<int32_t>(16384, model_->WindowSize());
    int32_t offset = 0;
    while (offset < n) {
      int32_t num_samples = std::min(chunk_size, n - offset);
      default_state_.AcceptWaveform(model_->SampleRate(), samples + offset,
                                    num_samples);
      while (default_state_.IsReady(model_.get())) {
        default_state_.Process(model_.get());
      }
      offset += num_samples;
    }
  }

  bool Empty() const { return default_state_.Empty(); }

  void Pop() { default_state_.Pop(); }

  void Clear() { default_state_.Clear(); }

  const SpeechSegment &Front() const { return default_state_.Front(); }

  void Reset() { default_state_.Reset(); }

  void Flush() {
    std::scoped_lock model_lock(model_mutex_);
    default_state_.Flush(model_.get());
  }

  bool IsSpeechDetected() const { return default_state_.IsSpeechDetected(); }

  SpeechSegment CurrentSpeechSegment() const {
    return default_state_.CurrentSpeechSegment();
  }

  const VadModelConfig &GetConfig() const { return config_; }

  int32_t SampleRate() const { return model_->SampleRate(); }

 private:
  VadStreamState &GetState(const OnlineStream *stream) const;

  // A stream may outlive its detector, so use a separate identity token rather
  // than the detector's address, which could be reused by a new detector.
  std::shared_ptr<const void> owner_ = std::make_shared<int>(0);

  std::unique_ptr<VadModel> model_;

  // Guards model_. Streams of one detector may be processed from
  // different threads, and every window runs on the shared model.
  mutable std::mutex model_mutex_;
  VadModelConfig config_;
  float buffer_size_in_seconds_ = 60;

  // The stream the samples API runs on: AcceptWaveform() and the
  // no-stream methods above never touch the state of the streams
  // CreateStream() handed out.
  VadStreamState default_state_;
};

VadStreamState &VoiceActivityDetector::Impl::GetState(
    const OnlineStream *stream) const {
  if (stream == nullptr) {
    throw std::invalid_argument("VAD stream must not be null");
  }
  auto *state = stream->GetVadStreamState();
  if (state == nullptr || !state->IsOwnedBy(owner_)) {
    throw std::invalid_argument(
        "The stream must be created by this VoiceActivityDetector");
  }
  return *state;
}

VoiceActivityDetector::VoiceActivityDetector(
    const VadModelConfig &config, float buffer_size_in_seconds /*= 60*/)
    : impl_(std::make_unique<Impl>(config, buffer_size_in_seconds)) {}

template <typename Manager>
VoiceActivityDetector::VoiceActivityDetector(
    Manager *mgr, const VadModelConfig &config,
    float buffer_size_in_seconds /*= 60*/)
    : impl_(std::make_unique<Impl>(mgr, config, buffer_size_in_seconds)) {}

VoiceActivityDetector::~VoiceActivityDetector() = default;

void VoiceActivityDetector::AcceptWaveform(const float *samples, int32_t n) {
  impl_->AcceptWaveform(samples, n);
}

bool VoiceActivityDetector::Empty() const { return impl_->Empty(); }

void VoiceActivityDetector::Pop() { impl_->Pop(); }

void VoiceActivityDetector::Clear() { impl_->Clear(); }

const SpeechSegment &VoiceActivityDetector::Front() const {
  return impl_->Front();
}

void VoiceActivityDetector::Reset() const { impl_->Reset(); }

void VoiceActivityDetector::Flush() const { impl_->Flush(); }

bool VoiceActivityDetector::IsSpeechDetected() const {
  return impl_->IsSpeechDetected();
}

SpeechSegment VoiceActivityDetector::CurrentSpeechSegment() const {
  return impl_->CurrentSpeechSegment();
}

const VadModelConfig &VoiceActivityDetector::GetConfig() const {
  return impl_->GetConfig();
}

int32_t VoiceActivityDetector::SampleRate() const {
  return impl_->SampleRate();
}

float VoiceActivityDetector::Compute(const float *samples, int32_t n) {
  return impl_->Compute(samples, n);
}

std::unique_ptr<OnlineStream> VoiceActivityDetector::CreateStream() const {
  return impl_->CreateStream();
}

bool VoiceActivityDetector::IsReady(const OnlineStream *stream) const {
  return impl_->IsReady(stream);
}

void VoiceActivityDetector::Process(const OnlineStream *stream) const {
  impl_->Process(stream);
}

bool VoiceActivityDetector::Empty(const OnlineStream *stream) const {
  return impl_->Empty(stream);
}

void VoiceActivityDetector::Pop(const OnlineStream *stream) {
  impl_->Pop(stream);
}

void VoiceActivityDetector::Clear(const OnlineStream *stream) const {
  impl_->Clear(stream);
}

const SpeechSegment &VoiceActivityDetector::Front(
    const OnlineStream *stream) const {
  return impl_->Front(stream);
}

bool VoiceActivityDetector::IsSpeechDetected(const OnlineStream *stream) const {
  return impl_->IsSpeechDetected(stream);
}

SpeechSegment VoiceActivityDetector::CurrentSpeechSegment(
    const OnlineStream *stream) const {
  return impl_->CurrentSpeechSegment(stream);
}

void VoiceActivityDetector::Reset(const OnlineStream *stream) const {
  impl_->Reset(stream);
}

void VoiceActivityDetector::Flush(const OnlineStream *stream) const {
  impl_->Flush(stream);
}

#if __ANDROID_API__ >= 9
template VoiceActivityDetector::VoiceActivityDetector(
    AAssetManager *mgr, const VadModelConfig &config,
    float buffer_size_in_seconds = 60);
#endif

#if __OHOS__
template VoiceActivityDetector::VoiceActivityDetector(
    NativeResourceManager *mgr, const VadModelConfig &config,
    float buffer_size_in_seconds = 60);
#endif

}  // namespace sherpa_onnx
