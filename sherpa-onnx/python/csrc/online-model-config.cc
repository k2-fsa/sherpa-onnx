// sherpa-onnx/python/csrc/online-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/online-model-config.h"

#include <string>
#include <vector>

#include "sherpa-onnx/csrc/online-model-config.h"
#include "sherpa-onnx/csrc/online-transducer-model-config.h"
#include "sherpa-onnx/csrc/provider-config.h"
#include "sherpa-onnx/python/csrc/online-nemo-ctc-model-config.h"
#include "sherpa-onnx/python/csrc/online-paraformer-model-config.h"
#include "sherpa-onnx/python/csrc/online-t-one-ctc-model-config.h"
#include "sherpa-onnx/python/csrc/online-transducer-model-config.h"
#include "sherpa-onnx/python/csrc/online-wenet-ctc-model-config.h"
#include "sherpa-onnx/python/csrc/online-zipformer2-ctc-model-config.h"
#include "sherpa-onnx/python/csrc/provider-config.h"

namespace sherpa_onnx {

static constexpr const char *kOnlineModelConfigInitDoc = R"doc(
Configuration for the online model.

Args:
  transducer:
    Config for the transducer model (optional).
  paraformer:
    Config for the paraformer model (optional).
  wenet_ctc:
    Config for the WeNet CTC model (optional).
  zipformer2_ctc:
    Config for the zipformer2 CTC model (optional).
  nemo_ctc:
    Config for the NeMo CTC model (optional).
  t_one_ctc:
    Config for the T-one CTC model (optional).
  kaldi:
    Config for an exported kaldi nnet3 (vosk ONNX) model.
  provider_config:
    Config for the inference provider (optional).
  tokens:
    Path to the tokens file. Each line in the file represents a token.
  num_threads:
    Number of threads for the inference engine.
  warm_up:
    Number of warm-up frames for the model (optional).
  debug:
    If True, print debug information during model loading (optional).
  model_type:
    Type of the model, e.g., ``transducer``, ``paraformer``, etc. (optional).
  modeling_unit:
    Modeling unit used by the model, e.g., ``bpe``, ``cjkchar+bpe`` (optional).
  bpe_vocab:
    Path to the BPE vocabulary file (optional).
)doc";

void PybindOnlineModelConfig(py::module *m) {
  PybindOnlineTransducerModelConfig(m);
  PybindOnlineParaformerModelConfig(m);
  PybindOnlineWenetCtcModelConfig(m);
  PybindOnlineZipformer2CtcModelConfig(m);
  PybindOnlineNeMoCtcModelConfig(m);
  PybindOnlineToneCtcModelConfig(m);
  PybindProviderConfig(m);

  using PyClass = OnlineModelConfig;
  py::class_<PyClass>(*m, "OnlineModelConfig")
      .def(py::init<const OnlineTransducerModelConfig &,
                    const OnlineParaformerModelConfig &,
                    const OnlineWenetCtcModelConfig &,
                    const OnlineZipformer2CtcModelConfig &,
                    const OnlineNeMoCtcModelConfig &,
                    const OnlineToneCtcModelConfig &,
                    const ProviderConfig &,
                    const std::string &, int32_t, int32_t, bool,
                    const std::string &, const std::string &,
                    const std::string &, const KaldiModelConfig &>(),
           py::arg("transducer") = OnlineTransducerModelConfig(),
           py::arg("paraformer") = OnlineParaformerModelConfig(),
           py::arg("wenet_ctc") = OnlineWenetCtcModelConfig(),
           py::arg("zipformer2_ctc") = OnlineZipformer2CtcModelConfig(),
           py::arg("nemo_ctc") = OnlineNeMoCtcModelConfig(),
           py::arg("t_one_ctc") = OnlineToneCtcModelConfig(),
           py::arg("provider_config") = ProviderConfig(), py::arg("tokens"),
           py::arg("num_threads"), py::arg("warm_up") = 0,
           py::arg("debug") = false, py::arg("model_type") = "",
           py::arg("modeling_unit") = "", py::arg("bpe_vocab") = "",
           py::arg("kaldi") = KaldiModelConfig(),
           kOnlineModelConfigInitDoc)
      .def_readwrite("transducer", &PyClass::transducer)
      .def_readwrite("paraformer", &PyClass::paraformer)
      .def_readwrite("wenet_ctc", &PyClass::wenet_ctc)
      .def_readwrite("zipformer2_ctc", &PyClass::zipformer2_ctc)
      .def_readwrite("nemo_ctc", &PyClass::nemo_ctc)
      .def_readwrite("t_one_ctc", &PyClass::t_one_ctc)
      .def_readwrite("kaldi", &PyClass::kaldi)
      .def_readwrite("provider_config", &PyClass::provider_config)
      .def_readwrite("tokens", &PyClass::tokens)
      .def_readwrite("num_threads", &PyClass::num_threads)
      .def_readwrite("warm_up", &PyClass::warm_up)
      .def_readwrite("debug", &PyClass::debug)
      .def_readwrite("model_type", &PyClass::model_type)
      .def_readwrite("modeling_unit", &PyClass::modeling_unit)
      .def_readwrite("bpe_vocab", &PyClass::bpe_vocab)
      .def("validate",
           static_cast<bool (PyClass::*)() const>(&PyClass::Validate))
      .def("__str__", &PyClass::ToString);
}
}  // namespace sherpa_onnx
