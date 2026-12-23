// sherpa-onnx/csrc/online-speaker-diarization.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include "sherpa-onnx/csrc/online-speaker-diarization.h"

#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/nemotron-diarization-model.h"

namespace sherpa_onnx {
namespace diar = nemotron_diarization;

static diar::Profile GetValidatedProfile(
    const OnlineSpeakerDiarizationConfig &config) {
  if (config.model.empty() || config.num_threads < 1) {
    throw std::invalid_argument("Expected a model and a positive thread count");
  }
  return diar::GetProfile(config.chunk_size_ms);
}

void OnlineSpeakerDiarizationConfig::Register(ParseOptions *po) {
  po->Register("model", &model, "Path to the online diarization ONNX model");
  po->Register("chunk-size-ms", &chunk_size_ms,
               "Audio advanced per full step in ms, excluding lookahead "
               "(0: model default). Nemotron 3 chunk_size_ms -> latency_ms: "
               "240 -> 320, 480 -> 640, 720 -> 1040, 27200 -> 30400");
  po->Register("num-threads", &num_threads, "Number of inference threads");
  po->Register("debug", &debug, "Print model metadata");
  po->Register("provider", &provider, "Execution provider");
}

bool OnlineSpeakerDiarizationConfig::Validate() const {
  try {
    GetValidatedProfile(*this);
    if (!FileExists(model)) {
      SHERPA_ONNX_LOGE("Diarization model not found: %s", model.c_str());
      return false;
    }
    return true;
  } catch (const std::invalid_argument &error) {
    SHERPA_ONNX_LOGE("%s", error.what());
    return false;
  }
}

std::string OnlineSpeakerDiarizationConfig::ToString() const {
  std::ostringstream os;

  os << "OnlineSpeakerDiarizationConfig(";
  os << "model=\"" << model << "\", ";
  os << "chunk_size_ms=" << chunk_size_ms << ", ";
  os << "num_threads=" << num_threads << ", ";
  os << "debug=" << (debug ? "True" : "False") << ", ";
  os << "provider=\"" << provider << "\")";

  return os.str();
}

class OnlineSpeakerDiarization::Impl {
 public:
  explicit Impl(const OnlineSpeakerDiarizationConfig &config)
      : profile(GetValidatedProfile(config)),
        model(std::make_shared<NemotronDiarizationModel>(config)) {}

  template <typename Manager>
  Impl(Manager *mgr, const OnlineSpeakerDiarizationConfig &config)
      : profile(GetValidatedProfile(config)),
        model(std::make_shared<NemotronDiarizationModel>(mgr, config)) {}

  diar::Profile profile;
  std::shared_ptr<NemotronDiarizationModel> model;
};

class DiarizationStreamState::Impl final : public diar::StreamingDiarizer {
 public:
  Impl(std::shared_ptr<NemotronDiarizationModel> model, diar::Profile profile)
      : StreamingDiarizer(profile), model(std::move(model)), cache_(profile) {
    result.frame_shift = static_cast<float>(diar::kHop) / diar::kSampleRate;
    result.num_speaker_slots = diar::kSpeakers;
  }

  void Reset(diar::Profile profile) {
    StreamingDiarizer::Reset();
    cache_ = diar::SpeakerCache(profile);
    result.start_frame = 0;
    result.speaker_activity.clear();
  }

  const std::shared_ptr<NemotronDiarizationModel> model;
  std::mutex mutex;
  OnlineSpeakerDiarizationResult result;

 private:
  void RunChunk(const diar::Chunk &chunk, std::vector<float> window,
                std::vector<uint8_t> *output) override {
    model->RunChunk(&cache_, chunk, std::move(window), output);
  }

  diar::SpeakerCache cache_;
};

DiarizationStreamState::DiarizationStreamState(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DiarizationStreamState::~DiarizationStreamState() = default;

void DiarizationStreamState::AcceptWaveform(int32_t sample_rate,
                                            const float *samples, int32_t n) {
  if (sample_rate != diar::kSampleRate) {
    throw std::invalid_argument("Expected 16000 Hz mono audio");
  }
  std::scoped_lock lock(impl_->mutex);
  impl_->AcceptWaveform(samples, n);
}

void DiarizationStreamState::InputFinished() {
  std::scoped_lock lock(impl_->mutex);
  impl_->InputFinished();
}

OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    const OnlineSpeakerDiarizationConfig &config)
    : impl_(std::make_shared<Impl>(config)) {}

template <typename Manager>
OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    Manager *mgr, const OnlineSpeakerDiarizationConfig &config)
    : impl_(std::make_shared<Impl>(mgr, config)) {}

int32_t OnlineSpeakerDiarization::SampleRate() const {
  return diar::kSampleRate;
}

std::unique_ptr<OnlineStream> OnlineSpeakerDiarization::CreateStream() const {
  auto stream = std::make_unique<OnlineStream>();
  auto state = std::make_unique<DiarizationStreamState::Impl>(impl_->model,
                                                              impl_->profile);
  stream->SetDiarizationStreamState(std::unique_ptr<DiarizationStreamState>(
      new DiarizationStreamState(std::move(state))));
  return stream;
}

DiarizationStreamState::Impl &OnlineSpeakerDiarization::GetState(
    const OnlineStream *stream) const {
  auto *state = stream ? stream->GetDiarizationStreamState() : nullptr;
  if (!state || state->impl_->model != impl_->model) {
    throw std::invalid_argument("Expected a stream created by this diarizer");
  }
  return *state->impl_;
}

bool OnlineSpeakerDiarization::IsReady(const OnlineStream *stream) const {
  auto &state = GetState(stream);
  std::scoped_lock lock(state.mutex);
  return state.IsReady();
}

void OnlineSpeakerDiarization::DecodeStream(const OnlineStream *stream) const {
  auto &state = GetState(stream);
  std::scoped_lock lock(state.mutex);
  auto masks = state.Decode();
  auto &result = state.result;
  result.start_frame += result.NumFrames();
  result.speaker_activity = std::move(masks);
}

OnlineSpeakerDiarizationResult OnlineSpeakerDiarization::GetResult(
    const OnlineStream *stream) const {
  auto &state = GetState(stream);
  std::scoped_lock lock(state.mutex);
  state.CheckNotFailed();
  return state.result;
}

const OnlineSpeakerDiarizationResult &OnlineSpeakerDiarization::GetResultView(
    const OnlineStream *stream) const {
  auto &state = GetState(stream);
  std::scoped_lock lock(state.mutex);
  state.CheckNotFailed();
  return state.result;
}

void OnlineSpeakerDiarization::Reset(const OnlineStream *stream) const {
  auto &state = GetState(stream);
  std::scoped_lock lock(state.mutex);
  state.Reset(impl_->profile);
}

#if __ANDROID_API__ >= 9
template OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    AAssetManager *mgr, const OnlineSpeakerDiarizationConfig &config);
#endif

#if __OHOS__
template OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    NativeResourceManager *mgr, const OnlineSpeakerDiarizationConfig &config);
#endif

}  // namespace sherpa_onnx
