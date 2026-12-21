// sherpa-onnx/csrc/nemotron-diarization-model.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include "sherpa-onnx/csrc/nemotron-diarization-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/nemotron-diarization.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {
namespace {

namespace diar = nemotron_diarization;

constexpr const char *kInputs[] = {"frontend/preemphasized", "chunk_mel_length",
                                   "context_embeds", "context_length"};
constexpr const char *kOutputs[] = {"logits", "embeds", "silence"};

const float *CheckOutput(const Ort::Value &value, const char *name,
                         const std::vector<int64_t> &shape) {
  auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      info.GetShape() != shape) {
    throw std::runtime_error(std::string("Invalid Nemotron output: ") + name);
  }
  const float *data = value.GetTensorData<float>();
  if (!std::all_of(data, data + info.GetElementCount(),
                   [](float element) { return std::isfinite(element); })) {
    throw std::runtime_error(std::string("Non-finite Nemotron output: ") +
                             name);
  }
  return data;
}

float ReadOptionalFloatMetadata(const Ort::ModelMetadata &metadata,
                                const char *key, float default_value,
                                OrtAllocator *allocator) {
  const auto value = LookupCustomModelMetaData(metadata, key, allocator);
  if (value.empty()) {
    return default_value;
  }

  // Model metadata always uses a decimal point, regardless of host locale.
  std::istringstream stream(value);
  stream.imbue(std::locale::classic());
  float parsed = 0;
  if (!(stream >> std::noskipws >> parsed) || !stream.eof() ||
      !std::isfinite(parsed)) {
    throw std::runtime_error("Invalid Nemotron metadata '" + value + "' for " +
                             key);
  }
  return parsed;
}

// Early v1 exports only recorded model_type and version. When present,
// geometry must match the windowing and cache policy used by the runtime.
float ReadLogitThreshold(const Ort::ModelMetadata &metadata,
                         OrtAllocator *allocator) {
  const std::pair<const char *, int32_t> geometry[] = {
      {"sample_rate", diar::kSampleRate},
      {"n_fft", diar::kFft},
      {"win_length", diar::kWinLength},
      {"hop_length", diar::kHop},
      {"num_mel_bins", diar::kMelBins},
      {"num_speakers", diar::kSpeakers},
      {"hidden_size", diar::kHidden},
      {"subsampling_factor", diar::kFactor},
      {"chunk_length", diar::kChunk},
      {"chunk_right_context", diar::kLookahead},
      {"fifo_length", diar::kFifo},
      {"speaker_cache_length", diar::kCache},
      {"speaker_cache_update_period", diar::kLongProfile.update},
  };
  for (const auto &[key, expected] : geometry) {
    const auto value = LookupCustomModelMetaData(metadata, key, allocator);
    if (!value.empty() && value != std::to_string(expected)) {
      throw std::runtime_error(std::string("Unsupported Nemotron ") + key +
                               "=" + value);
    }
  }

  const float preemphasis =
      ReadOptionalFloatMetadata(metadata, "preemphasis", 0.97f, allocator);
  if (std::abs(preemphasis - 0.97f) > 1e-6f) {
    throw std::runtime_error("Unsupported Nemotron preemphasis");
  }
  const float threshold = ReadOptionalFloatMetadata(
      metadata, "activity_threshold", 0.5f, allocator);
  if (threshold <= 0 || threshold >= 1) {
    throw std::runtime_error("Nemotron activity_threshold must be in (0, 1)");
  }
  return std::log(threshold / (1 - threshold));
}

}  // namespace

NemotronDiarizationModel::NemotronDiarizationModel(
    const OnlineSpeakerDiarizationConfig &config)
    : session_(env_, SHERPA_ONNX_TO_ORT_PATH(config.model),
               GetSessionOptions(config)) {
  CheckModel(config.debug);
}

template <typename Manager>
NemotronDiarizationModel::NemotronDiarizationModel(
    Manager *mgr, const OnlineSpeakerDiarizationConfig &config) {
  auto buffer = ReadFile(mgr, config.model);
  session_ = Ort::Session(env_, buffer.data(), buffer.size(),
                          GetSessionOptions(config));
  CheckModel(config.debug);
}

// Validate names, tensor types, and the model-specific geometry once at load.
void NemotronDiarizationModel::CheckModel(bool debug) {
  Ort::AllocatorWithDefaultOptions allocator;
  auto metadata = session_.GetModelMetadata();
  if (debug) {
    std::ostringstream info;
    PrintModelMetadata(info, metadata);
    SHERPA_ONNX_LOGE("%s", info.str().c_str());
  }
  std::vector<std::string> inputs, outputs;
  std::vector<const char *> names;
  GetInputNames(&session_, &inputs, &names);
  names.clear();
  GetOutputNames(&session_, &outputs, &names);
  const std::vector<std::string> expected_inputs(std::begin(kInputs),
                                                 std::end(kInputs));
  const std::vector<std::string> expected_outputs(std::begin(kOutputs),
                                                  std::end(kOutputs));
  if (LookupCustomModelMetaData(metadata, "model_type", allocator) !=
          "nemotron_3_diarization" ||
      LookupCustomModelMetaData(metadata, "version", allocator) != "1" ||
      inputs != expected_inputs || outputs != expected_outputs) {
    throw std::runtime_error(
        "Expected a Nemotron v1 ONNX model exported by "
        "scripts/nemo/nemotron-3-diarization/export_onnx.py");
  }

  // Both time axes must be dynamic, including a zero-length first cache.
  const std::vector<int64_t> input_shapes[] = {
      {1, -1}, {}, {1, -1, diar::kHidden}, {}};
  for (size_t i = 0; i < std::size(kInputs); ++i) {
    auto type = session_.GetInputTypeInfo(i);
    if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
      throw std::runtime_error(std::string("Expected tensor: ") + kInputs[i]);
    }
    auto tensor = type.GetTensorTypeAndShapeInfo();
    const auto expected = input_shapes[i].empty()
                              ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                              : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (tensor.GetElementType() != expected ||
        tensor.GetShape() != input_shapes[i]) {
      throw std::runtime_error(std::string("Invalid Nemotron input: ") +
                               kInputs[i]);
    }
  }

  // Exporters may leave batch and channel sizes symbolic. Check all known
  // dimensions here and the exact concrete shapes after each session run.
  const std::vector<int64_t> output_shapes[] = {
      {1, -1, diar::kSpeakers}, {1, -1, diar::kHidden}, {diar::kHidden}};
  for (size_t i = 0; i < std::size(kOutputs); ++i) {
    auto type = session_.GetOutputTypeInfo(i);
    if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
      throw std::runtime_error(std::string("Expected tensor: ") + kOutputs[i]);
    }
    auto tensor = type.GetTensorTypeAndShapeInfo();
    const auto shape = tensor.GetShape();
    const auto &expected = output_shapes[i];
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        !std::equal(shape.begin(), shape.end(), expected.begin(),
                    expected.end(), [](int64_t dim, int64_t size) {
                      return dim == -1 || dim == size;
                    })) {
      throw std::runtime_error(std::string("Invalid Nemotron output: ") +
                               kOutputs[i]);
    }
  }

  activity_logit_threshold_ = ReadLogitThreshold(metadata, allocator);
}

// Run one padded window and commit only the frames owned by this step.
void NemotronDiarizationModel::RunChunk(diar::SpeakerCache *cache,
                                        const diar::Chunk &chunk,
                                        std::vector<float> window,
                                        std::vector<uint8_t> *output) const {
  using nemotron_diarization::kFactor;
  using nemotron_diarization::kHidden;
  using nemotron_diarization::kSpeakers;
  auto memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t length = chunk.valid;
  int64_t context = cache->Size();
  const int64_t audio_shape[] = {1, static_cast<int64_t>(window.size())};
  const int64_t context_shape[] = {1, context, kHidden};
  float empty = 0;
  std::array<Ort::Value, 4> inputs = {
      Ort::Value::CreateTensor<float>(memory, window.data(), window.size(),
                                      audio_shape, 2),
      Ort::Value::CreateTensor<int64_t>(memory, &length, 1, nullptr, 0),
      Ort::Value::CreateTensor<float>(memory, context ? cache->Data() : &empty,
                                      context * kHidden, context_shape, 3),
      Ort::Value::CreateTensor<int64_t>(memory, &context, 1, nullptr, 0)};
  auto outputs = session_.Run({}, kInputs, inputs.data(), inputs.size(),
                              kOutputs, std::size(kOutputs));
  if (outputs.size() != std::size(kOutputs)) {
    throw std::runtime_error("Nemotron returned an unexpected output count");
  }
  const int64_t rows = context + (chunk.frames + kFactor - 1) / kFactor;
  const float *logits =
      CheckOutput(outputs[0], kOutputs[0], {1, rows * kFactor, kSpeakers});
  const float *embeds =
      CheckOutput(outputs[1], kOutputs[1], {1, rows, kHidden});
  const float *silence = CheckOutput(outputs[2], kOutputs[2], {kHidden});
  // Context and lookahead are recomputed, never reported twice.
  const float *current = logits + context * kFactor * kSpeakers;
  for (int32_t frame = 0; frame < chunk.commit; ++frame) {
    output->push_back(diar::ActivityMask(current + frame * kSpeakers,
                                         activity_logit_threshold_));
  }
  if (chunk.update_cache) {
    cache->Update(embeds, logits, silence);
  }
}

#if __ANDROID_API__ >= 9
template NemotronDiarizationModel::NemotronDiarizationModel(
    AAssetManager *mgr, const OnlineSpeakerDiarizationConfig &config);
#endif

#if __OHOS__
template NemotronDiarizationModel::NemotronDiarizationModel(
    NativeResourceManager *mgr, const OnlineSpeakerDiarizationConfig &config);
#endif

}  // namespace sherpa_onnx
