// sherpa-onnx/csrc/online-speaker-diarization.cc

#include "sherpa-onnx/csrc/online-speaker-diarization.h"

#include <memory>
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
  return diar::GetProfile(config.latency_ms);
}

void OnlineSpeakerDiarizationConfig::Register(ParseOptions *po) {
  po->Register("model", &model, "Path to the online diarization ONNX model");
  po->Register("latency-ms", &latency_ms,
               "Nominal latency: 320, 640, 1040 or 30400 ms");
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
  os << "OnlineSpeakerDiarizationConfig(model=\"" << model << "\", "
     << "latency_ms=" << latency_ms << ", num_threads=" << num_threads
     << ", debug=" << (debug ? "True" : "False") << ", provider=\"" << provider
     << "\")";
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

class OnlineSpeakerDiarizationStream::Impl final
    : public diar::StreamingDiarizer {
 public:
  Impl(std::shared_ptr<NemotronDiarizationModel> model, diar::Profile profile)
      : StreamingDiarizer(profile), model(std::move(model)), cache_(profile) {}

  std::shared_ptr<NemotronDiarizationModel> model;
  OnlineSpeakerDiarizationResult result;

 private:
  void RunChunk(const diar::Chunk &chunk, std::vector<float> window,
                std::vector<uint8_t> *output) override {
    model->RunChunk(&cache_, chunk, std::move(window), output);
  }

  diar::SpeakerCache cache_;
};

OnlineSpeakerDiarizationStream::OnlineSpeakerDiarizationStream(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

OnlineSpeakerDiarizationStream::~OnlineSpeakerDiarizationStream() = default;

void OnlineSpeakerDiarizationStream::AcceptWaveform(int32_t sample_rate,
                                                    const float *samples,
                                                    int32_t n) {
  if (sample_rate != 16000) {
    throw std::invalid_argument("Expected 16000 Hz mono audio");
  }
  impl_->AcceptWaveform(samples, n);
}

void OnlineSpeakerDiarizationStream::InputFinished() { impl_->InputFinished(); }

OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    const OnlineSpeakerDiarizationConfig &config)
    : impl_(std::make_shared<Impl>(config)) {}

template <typename Manager>
OnlineSpeakerDiarization::OnlineSpeakerDiarization(
    Manager *mgr, const OnlineSpeakerDiarizationConfig &config)
    : impl_(std::make_shared<Impl>(mgr, config)) {}

std::unique_ptr<OnlineSpeakerDiarizationStream>
OnlineSpeakerDiarization::CreateStream() const {
  auto state = std::make_unique<OnlineSpeakerDiarizationStream::Impl>(
      impl_->model, impl_->profile);
  return std::unique_ptr<OnlineSpeakerDiarizationStream>(
      new OnlineSpeakerDiarizationStream(std::move(state)));
}

void OnlineSpeakerDiarization::CheckStream(
    const OnlineSpeakerDiarizationStream *stream) const {
  if (!stream || stream->impl_->model != impl_->model) {
    throw std::invalid_argument("Expected a stream created by this diarizer");
  }
}

bool OnlineSpeakerDiarization::IsReady(
    const OnlineSpeakerDiarizationStream *stream) const {
  CheckStream(stream);
  return stream->impl_->IsReady();
}

void OnlineSpeakerDiarization::DecodeStream(
    OnlineSpeakerDiarizationStream *stream) const {
  CheckStream(stream);
  auto masks = stream->impl_->Decode();
  auto &result = stream->impl_->result;
  result.start_frame += result.speaker_activity.size();
  result.speaker_activity = std::move(masks);
}

const OnlineSpeakerDiarizationResult &OnlineSpeakerDiarization::GetResult(
    const OnlineSpeakerDiarizationStream *stream) const {
  CheckStream(stream);
  return stream->impl_->result;
}

void OnlineSpeakerDiarization::Reset(
    OnlineSpeakerDiarizationStream *stream) const {
  CheckStream(stream);
  stream->impl_ = std::make_unique<OnlineSpeakerDiarizationStream::Impl>(
      impl_->model, impl_->profile);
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
