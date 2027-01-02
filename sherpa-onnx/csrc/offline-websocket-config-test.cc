// sherpa-onnx/csrc/offline-websocket-config-test.cc
//
// Copyright (c)  2027  Xiaomi Corporation

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-websocket-server-impl.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {
namespace {

TEST(OfflineWebsocketConfig, DefaultMaxBatchSizeIsOne) {
  OfflineWebsocketDecoderConfig decoder_config;
  EXPECT_EQ(decoder_config.max_batch_size, 1);

  OfflineWebsocketServerConfig server_config;
  EXPECT_EQ(server_config.decoder_config.max_batch_size, 1);
}

TEST(OfflineWebsocketConfig, ParseOptionsDefaultAndOverride) {
  {
    OfflineWebsocketServerConfig config;
    ParseOptions po("test");
    config.Register(&po);

    std::vector<const char *> argv = {"prog", "--print-args=false"};
    po.Read(static_cast<int32_t>(argv.size()), argv.data());
    EXPECT_EQ(config.decoder_config.max_batch_size, 1);
  }

  {
    OfflineWebsocketServerConfig config;
    ParseOptions po("test");
    config.Register(&po);

    std::vector<const char *> argv = {"prog", "--print-args=false",
                                      "--max-batch-size=5"};
    po.Read(static_cast<int32_t>(argv.size()), argv.data());
    EXPECT_EQ(config.decoder_config.max_batch_size, 5);
  }
}

TEST(OfflineWebsocketConfig, ValidateAcceptsDefaultAndOverride) {
  OfflineWebsocketServerConfig config;
  // Validate() checks that the model files exist without loading them.
  auto &model_config = config.decoder_config.recognizer_config.model_config;
  model_config.transducer.encoder_filename = __FILE__;
  model_config.transducer.decoder_filename = __FILE__;
  model_config.transducer.joiner_filename = __FILE__;
  model_config.tokens = __FILE__;

  EXPECT_EQ(config.decoder_config.max_batch_size, 1);
  EXPECT_TRUE(config.decoder_config.recognizer_config.Validate());
  config.Validate();

  config.decoder_config.max_batch_size = 5;
  config.Validate();
}

}  // namespace
}  // namespace sherpa_onnx
