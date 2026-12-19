// sherpa-onnx/csrc/vad-model.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/vad-model.h"

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#if SHERPA_ONNX_ENABLE_RKNN
#include "sherpa-onnx/csrc/rknn/silero-vad-model-rknn.h"
#endif

#include "sherpa-onnx/csrc/fire-red-vad-model.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/nomo-pvad-model.h"
#include "sherpa-onnx/csrc/silero-vad-model.h"
#include "sherpa-onnx/csrc/ten-vad-model.h"

namespace sherpa_onnx {

void CopyToModelState(const std::vector<Ort::Value> &src, VadModelState *dst) {
  dst->states.clear();
  dst->state_shapes.clear();
  for (const auto &s : src) {
    auto info = s.GetTensorTypeAndShapeInfo();
    dst->state_shapes.push_back(info.GetShape());
    const float *p = s.GetTensorData<float>();
    dst->states.emplace_back(p, p + info.GetElementCount());
  }
}

void CopyFromModelState(const VadModelState &src, std::vector<Ort::Value> *dst,
                        OrtAllocator *allocator) {
  dst->clear();
  dst->reserve(src.states.size());
  for (size_t i = 0; i < src.states.size(); ++i) {
    const auto &shape = src.state_shapes[i];
    Ort::Value v = Ort::Value::CreateTensor(
        allocator, const_cast<int64_t *>(shape.data()), shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::memcpy(v.GetTensorMutableData<float>(), src.states[i].data(),
                src.states[i].size() * sizeof(float));
    dst->push_back(std::move(v));
  }
}

std::unique_ptr<VadModel> VadModel::Create(const VadModelConfig &config) {
  if (config.provider == "rknn") {
#if SHERPA_ONNX_ENABLE_RKNN
    if (!config.silero_vad.model.empty()) {
      return std::make_unique<SileroVadModelRknn>(config);
    } else {
      SHERPA_ONNX_LOGE("Only silero-vad is supported for RKNN at present");
      SHERPA_ONNX_EXIT(-1);
    }
#else
    SHERPA_ONNX_LOGE(
        "Please rebuild sherpa-onnx with -DSHERPA_ONNX_ENABLE_RKNN=ON if you "
        "want to use rknn.");
    SHERPA_ONNX_EXIT(-1);
    return nullptr;
#endif
  }

  if (!config.silero_vad.model.empty()) {
    return std::make_unique<SileroVadModel>(config);
  }

  if (!config.ten_vad.model.empty()) {
    return std::make_unique<TenVadModel>(config);
  }
  if (!config.fire_red_vad.model.empty()) {
    return std::make_unique<FireRedVadModel>(config);
  }

  if (!config.nomo_pvad.model.empty()) {
    return std::make_unique<NomoPvadModel>(config);
  }

  SHERPA_ONNX_LOGE("Please provide a vad model");
  return nullptr;
}

template <typename Manager>
std::unique_ptr<VadModel> VadModel::Create(Manager *mgr,
                                           const VadModelConfig &config) {
  if (config.provider == "rknn") {
#if SHERPA_ONNX_ENABLE_RKNN
    if (!config.silero_vad.model.empty()) {
      return std::make_unique<SileroVadModelRknn>(mgr, config);
    } else {
      SHERPA_ONNX_LOGE("Only silero-vad is supported for RKNN at present");
      SHERPA_ONNX_EXIT(-1);
    }
#else
    SHERPA_ONNX_LOGE(
        "Please rebuild sherpa-onnx with -DSHERPA_ONNX_ENABLE_RKNN=ON if you "
        "want to use rknn.");
    SHERPA_ONNX_EXIT(-1);
    return nullptr;
#endif
  }
  if (!config.silero_vad.model.empty()) {
    return std::make_unique<SileroVadModel>(mgr, config);
  }

  if (!config.ten_vad.model.empty()) {
    return std::make_unique<TenVadModel>(mgr, config);
  }
  if (!config.fire_red_vad.model.empty()) {
    return std::make_unique<FireRedVadModel>(mgr, config);
  }

  if (!config.nomo_pvad.model.empty()) {
    return std::make_unique<NomoPvadModel>(mgr, config);
  }

  SHERPA_ONNX_LOGE("Please provide a vad model");
  return nullptr;
}

#if __ANDROID_API__ >= 9
template std::unique_ptr<VadModel> VadModel::Create(
    AAssetManager *mgr, const VadModelConfig &config);
#endif

#if __OHOS__
template std::unique_ptr<VadModel> VadModel::Create(
    NativeResourceManager *mgr, const VadModelConfig &config);
#endif
}  // namespace sherpa_onnx
