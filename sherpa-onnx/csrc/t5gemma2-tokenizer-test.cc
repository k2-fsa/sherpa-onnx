// sherpa-onnx/csrc/t5gemma2-tokenizer-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/t5gemma2-tokenizer.h"

#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {
namespace {

using json = nlohmann::json;

TEST(T5Gemma2Tokenizer, MatchesPythonFixtures) {
  const std::string tokenizer_path = "tokenizer.json";
  const std::string fixture_path = "gemma-tokenizer-test-data.json";
  if (!FileExists(tokenizer_path) || !FileExists(fixture_path)) {
    std::cerr << "Warning: skipping T5Gemma2 tokenizer fixture test because "
              << tokenizer_path << " or " << fixture_path << " is missing.\n"
              << "Download gemma-tokenizer-test-data.json from:\n"
              << "https://huggingface.co/csukuangfj/tmp-files/blob/main/gemma/"
                 "gemma-tokenizer-test-data.json\n"
              << "Download tokenizer.json from the VoxNexus-MT-0.6B model "
                 "repository:\n"
              << "https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B\n"
              << "The fixture was generated with that checkpoint's tokenizer; "
                 "the stock T5Gemma 2 tokenizer has a different vocabulary.\n";
    return;
  }

  T5Gemma2Tokenizer tokenizer(tokenizer_path);
  auto fixture_bytes = ReadFile(fixture_path);
  json fixture = json::parse(fixture_bytes.begin(), fixture_bytes.end());

  for (const auto &test_case : fixture.at("encode_cases")) {
    std::vector<int64_t> expected =
        test_case.at("ids").get<std::vector<int64_t>>();
    EXPECT_EQ(tokenizer.Encode(test_case.at("text").get<std::string>()),
              expected)
        << test_case.at("name").get<std::string>();
  }

  std::string pending_bytes;
  EXPECT_EQ(tokenizer.GetTokenStringStreaming(tokenizer.GetTokenId("<0xE4>"),
                                              &pending_bytes),
            "");
  EXPECT_EQ(tokenizer.GetTokenStringStreaming(tokenizer.GetTokenId("a"),
                                              &pending_bytes),
            Utf32ToUtf8(0xfffd) + "a");
  EXPECT_TRUE(pending_bytes.empty());

  EXPECT_EQ(tokenizer.GetPadTokenId(), 0);
  EXPECT_EQ(tokenizer.GetEosTokenId(), 1);
  EXPECT_EQ(tokenizer.GetBosTokenId(), 2);
  EXPECT_EQ(tokenizer.GetTokenId("not-a-token-in-the-vocabulary"), -1);

  std::vector<int64_t> byte_fallback_ids = {
      tokenizer.GetTokenId("<0xE4>"), tokenizer.GetPadTokenId(),
      tokenizer.GetTokenId("<0xBD>"), tokenizer.GetTokenId("<0xA0>")};
  EXPECT_EQ(tokenizer.Decode(byte_fallback_ids, true), "你");

  for (const auto &test_case : fixture.at("translation_input_cases")) {
    const auto source = test_case.at("source").get<std::string>();
    const auto target = test_case.at("target").get<std::string>();
    std::vector<int64_t> ids = {tokenizer.GetBosTokenId(),
                                tokenizer.GetTokenId("<src=" + source + ">"),
                                tokenizer.GetTokenId("<tgt=" + target + ">")};
    auto text_ids = tokenizer.Encode(test_case.at("text").get<std::string>());
    ids.insert(ids.end(), text_ids.begin(), text_ids.end());
    ids.push_back(tokenizer.GetEosTokenId());

    EXPECT_EQ(ids, test_case.at("encoder_ids").get<std::vector<int64_t>>())
        << test_case.at("name").get<std::string>();
  }

  for (const auto &test_case : fixture.at("decode_cases")) {
    std::vector<int64_t> ids = test_case.at("ids").get<std::vector<int64_t>>();
    EXPECT_EQ(tokenizer.Decode(ids), test_case.at("decoded").get<std::string>())
        << test_case.at("name").get<std::string>();
  }
}

}  // namespace
}  // namespace sherpa_onnx
