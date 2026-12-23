// sherpa-onnx/python/csrc/offline-machine-translation.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/offline-machine-translation.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/offline-machine-translation.h"
#include "sherpa-onnx/python/csrc/offline-machine-translation-model-config.h"

namespace sherpa_onnx {
namespace {

static constexpr const char *kTranslateStreamDoc = R"doc(
Translate the text stored in a stream. The result is available as
``stream.result`` after this synchronous call returns.

Args:
  stream:
    Stream containing source text, language options, and token limits.
  callback:
    Optional function called after each completed chunk as
    ``callback(chunk, progress)``. Return ``False`` to stop before the next
    chunk. Returning ``None`` or ``True`` continues.

Translation errors are reported in ``stream.result.error``; they are not
raised as Python exceptions. The callback receives a copy of the chunk result,
so it can safely retain it after returning.
)doc";

static constexpr const char *kOfflineMachineTranslationDoc = R"doc(
Offline machine translation engine.

Args:
  config:
    An OfflineMachineTranslationConfig containing model paths, language
    settings, runtime settings, and generation limits.
)doc";

static constexpr const char *kChunkResultDoc = R"doc(
Translation output for one source-text chunk.

``source_begin`` and ``source_end`` are UTF-8 byte offsets into the original
source string. The source substring for this result is
the byte range ``source_bytes[source_begin:source_end]``. Use UTF-8 bytes for
the lookup because Python string indexes count Unicode code points, while
these offsets count UTF-8 bytes.

Example:

  .. code-block:: python

      source_bytes = source_text.encode("utf-8")
      for chunk in result.chunks:
          source_chunk = source_bytes[
              chunk.source_begin:chunk.source_end
          ].decode("utf-8")
          print(source_chunk, "->", chunk.text)
)doc";

static constexpr const char *kTranslationResultDoc = R"doc(
Result of translating one request.

Inspect ``complete``, ``cancelled``, and ``error`` to determine whether the
request finished successfully. ``chunks`` contains copied per-chunk results;
each chunk's source byte offsets map its translation back to the original
UTF-8 input. The target text for a source range is in ``chunk.text``.

For example, to print each source and target pair:

  .. code-block:: python

      source_bytes = source_text.encode("utf-8")
      for chunk in result.chunks:
          source_chunk = source_bytes[
              chunk.source_begin:chunk.source_end
          ].decode("utf-8")
          print(f"{source_chunk} -> {chunk.text}")
)doc";

static constexpr const char *kTextStreamDoc = R"doc(
Text and per-request options for one translation.

Set ``source_text`` before translating. ``set_option`` can override
``source_language``, ``target_language``, ``max_source_tokens``,
``max_new_tokens``, and ``split_text`` for this request. The ``result`` property
returns a snapshot that remains valid if this stream is reused.
)doc";

void PybindOfflineTranslationChunkResult(py::module *m) {
  using PyClass = OfflineTranslationChunkResult;
  py::class_<PyClass>(*m, "OfflineTranslationChunkResult", kChunkResultDoc)
      .def_readonly("source_begin", &PyClass::source_begin,
                    "Inclusive UTF-8 byte offset in the source text.")
      .def_readonly("source_end", &PyClass::source_end,
                    "Exclusive UTF-8 byte offset in the source text.")
      .def_readonly("text", &PyClass::text, "Translated chunk text.")
      .def_readonly("token_ids", &PyClass::token_ids,
                    "Generated token IDs, including EOS if generated.")
      .def_readonly("input_tokens", &PyClass::input_tokens,
                    "Encoder input token count, including the prompt.")
      .def_readonly("generated_tokens", &PyClass::generated_tokens,
                    "Generated decoder token count.")
      .def_readonly("finish_reason", &PyClass::finish_reason,
                    "Either 'eos' or 'max_new_tokens'.");
}

void PybindOfflineTranslationResult(py::module *m) {
  using PyClass = OfflineTranslationResult;
  py::class_<PyClass>(*m, "OfflineTranslationResult", kTranslationResultDoc)
      .def("__str__", &PyClass::AsJsonString)
      .def_readonly("text", &PyClass::text, "Combined translated text.")
      .def_readonly("source_language", &PyClass::source_language,
                    "Resolved source language tag.")
      .def_readonly("target_language", &PyClass::target_language,
                    "Resolved target language tag.")
      .def_readonly("chunks", &PyClass::chunks,
                    "Copied results for each processed source chunk.")
      .def_readonly("input_tokens", &PyClass::input_tokens,
                    "Total encoder input tokens.")
      .def_readonly("generated_tokens", &PyClass::generated_tokens,
                    "Total generated decoder tokens.")
      .def_readonly("complete", &PyClass::complete,
                    "True only when all chunks ended with EOS.")
      .def_readonly("cancelled", &PyClass::cancelled,
                    "True when a callback stopped translation.")
      .def_readonly("error", &PyClass::error,
                    "Error text, or an empty string when there was no error.");
}

void PybindOfflineTextStream(py::module *m) {
  using PyClass = OfflineTextStream;
  py::class_<PyClass, std::unique_ptr<PyClass>>(*m, "OfflineTextStream",
                                                kTextStreamDoc)
      .def(py::init<>())
      .def("set_source_text", &PyClass::SetSourceText, py::arg("source_text"),
           "Replace the UTF-8 source text and clear the previous result.")
      .def_property("source_text", &PyClass::GetSourceText,
                    &PyClass::SetSourceText,
                    "The UTF-8 source text for this request.")
      .def(
          "set_option",
          [](PyClass &self, const std::string &key, py::object value) {
            if (py::isinstance<py::bool_>(value)) {
              self.SetOption(key, value.cast<bool>() ? "1" : "0");
            } else if (py::isinstance<py::str>(value)) {
              self.SetOption(key, value.cast<std::string>());
            } else {
              self.SetOption(key, py::str(value).cast<std::string>());
            }
          },
          py::arg("key"), py::arg("value"),
          "Set a per-request option. Values may be strings, numbers, or "
          "booleans.")
      .def("has_option", &PyClass::HasOption, py::arg("key"),
           "Return whether a per-request option has been set.")
      .def("get_option", &PyClass::GetOption, py::arg("key"),
           "Return a string option, or an empty string when it is absent.")
      .def("get_option_int", &PyClass::GetOptionInt, py::arg("key"),
           py::arg("default_value") = 0,
           "Return an integer option, or default_value when absent or invalid.")
      .def("get_option_float", &PyClass::GetOptionFloat, py::arg("key"),
           py::arg("default_value") = 0.0f,
           "Return a floating-point option, or default_value when absent or "
           "invalid.")
      .def_property_readonly(
          "result",
          [](const PyClass &self) {
            OfflineTranslationResult result = self.GetResult();
            return result;
          },
          "Return a copy of the most recent translation result.");
}

static OfflineTranslationCallback MakeTranslationCallback(
    py::object &callback) {
  if (callback.is_none()) {
    return nullptr;
  }

  py::object *callback_ptr = &callback;
  return [callback_ptr](const OfflineTranslationChunkResult &chunk,
                        float progress, void *) -> int32_t {
    py::gil_scoped_acquire acquire;

    OfflineTranslationChunkResult chunk_copy = chunk;
    py::object value = (*callback_ptr)(py::cast(chunk_copy), progress);
    if (value.is_none()) {
      return 1;
    }

    if (py::isinstance<py::bool_>(value)) {
      return value.cast<bool>() ? 1 : 0;
    }

    return value.cast<int32_t>();
  };
}

}  // namespace

void PybindOfflineMachineTranslation(py::module *m) {
  PybindOfflineTranslationChunkResult(m);
  PybindOfflineTranslationResult(m);
  PybindOfflineTextStream(m);
  PybindOfflineMachineTranslationModelConfig(m);
  PybindOfflineMachineTranslationConfig(m);

  using PyClass = OfflineMachineTranslation;
  py::class_<PyClass>(*m, "OfflineMachineTranslation",
                      kOfflineMachineTranslationDoc)
      .def(py::init<const OfflineMachineTranslationConfig &>(),
           py::arg("config"), py::call_guard<py::gil_scoped_release>())
      .def(
          "create_stream",
          [](const PyClass &self) { return self.CreateStream(); },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "translate_stream",
          [](const PyClass &self, OfflineTextStream *stream,
             py::object callback) -> OfflineTranslationResult {
            OfflineTranslationCallback cpp_callback =
                MakeTranslationCallback(callback);
            {
              // ONNX Runtime and token generation are C++ operations. Release
              // the GIL while they run; MakeTranslationCallback reacquires it
              // around each Python callback invocation.
              py::gil_scoped_release release;
              self.TranslateStream(stream, std::move(cpp_callback));
            }

            return stream->GetResult();
          },
          py::arg("stream").none(false), py::arg("callback") = py::none(),
          kTranslateStreamDoc);
}

}  // namespace sherpa_onnx
