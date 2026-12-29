// sherpa-onnx/python/csrc/offline-machine-translation-model-config.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_PYTHON_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_
#define SHERPA_ONNX_PYTHON_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_

#include "sherpa-onnx/python/csrc/sherpa-onnx.h"

namespace sherpa_onnx {

void PybindOfflineMachineTranslationModelConfig(py::module *m);
void PybindOfflineMachineTranslationConfig(py::module *m);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_PYTHON_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_
