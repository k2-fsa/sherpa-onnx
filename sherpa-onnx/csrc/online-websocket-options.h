// sherpa-onnx/csrc/online-websocket-options.h

#ifndef SHERPA_ONNX_CSRC_ONLINE_WEBSOCKET_OPTIONS_H_
#define SHERPA_ONNX_CSRC_ONLINE_WEBSOCKET_OPTIONS_H_

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/online-stream.h"

namespace sherpa_onnx {

// Only expose result formatting options. Other stream keys control decoding.
inline void ApplyWebsocketStreamOptions(const std::string &query,
                                        OnlineStream *stream) {
  std::istringstream is(query);
  std::string field;
  while (std::getline(is, field, '&')) {
    auto pos = field.find('=');
    if (pos == std::string::npos) {
      continue;
    }

    auto key = field.substr(0, pos);
    if (key != "keep_leading_punct" && key != "remove_cjk_space") {
      continue;
    }

    auto value = field.substr(pos + 1);
    if (value == "0" || value == "1") {
      stream->SetOption(key, value);
    }
  }
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ONLINE_WEBSOCKET_OPTIONS_H_
