// sherpa-onnx/csrc/offline-text-stream-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-text-stream.h"

#include <string>
#include <utility>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace sherpa_onnx {
namespace {

TEST(OfflineTextStream, MissingAndReplacedOptions) {
  OfflineTextStream stream;

  EXPECT_FALSE(stream.HasOption("language"));
  EXPECT_TRUE(stream.GetOption("language").empty());
  EXPECT_FALSE(stream.HasOption("language"));

  stream.SetOption("language", "en");
  EXPECT_EQ(stream.GetOption("language"), "en");

  stream.SetOption("language", "zh");
  EXPECT_EQ(stream.GetOption("language"), "zh");

  stream.SetOption("language", "");
  EXPECT_TRUE(stream.HasOption("language"));
  EXPECT_TRUE(stream.GetOption("language").empty());
}

TEST(OfflineTextStream, NumericOptionsAndFallbacks) {
  OfflineTextStream stream;

  EXPECT_EQ(stream.GetOptionInt("limit", 7), 7);
  EXPECT_FLOAT_EQ(stream.GetOptionFloat("scale", 1.5f), 1.5f);

  stream.SetOption("limit", "32");
  stream.SetOption("scale", "0.75");
  EXPECT_EQ(stream.GetOptionInt("limit"), 32);
  EXPECT_FLOAT_EQ(stream.GetOptionFloat("scale"), 0.75f);

  stream.SetOption("limit", "invalid");
  stream.SetOption("scale", "invalid");
  EXPECT_EQ(stream.GetOptionInt("limit", 7), 7);
  EXPECT_FLOAT_EQ(stream.GetOptionFloat("scale", 1.5f), 1.5f);
}

TEST(OfflineTextStream, ReplacingSourceClearsResultAndPreservesOptions) {
  OfflineTextStream stream;
  stream.SetOption("source_language", "en");
  stream.SetSourceText("first");

  OfflineTranslationResult result;
  result.text = "translated";
  result.source_language = "eng_Latn";
  result.target_language = "zho_Hans";
  result.chunks.emplace_back();
  result.input_tokens = 12;
  result.generated_tokens = 9;
  result.complete = true;
  result.cancelled = true;
  result.error = "previous error";
  stream.SetResult(std::move(result));

  const auto &source = stream.GetSourceText();
  std::string snapshot = source;
  stream.SetSourceText("replacement 中文");

  EXPECT_EQ(&source, &stream.GetSourceText());
  EXPECT_EQ(source, "replacement 中文");
  EXPECT_EQ(snapshot, "first");
  EXPECT_EQ(stream.GetOption("source_language"), "en");

  const auto &reset = stream.GetResult();
  EXPECT_TRUE(reset.text.empty());
  EXPECT_TRUE(reset.source_language.empty());
  EXPECT_TRUE(reset.target_language.empty());
  EXPECT_TRUE(reset.chunks.empty());
  EXPECT_EQ(reset.input_tokens, 0);
  EXPECT_EQ(reset.generated_tokens, 0);
  EXPECT_FALSE(reset.complete);
  EXPECT_FALSE(reset.cancelled);
  EXPECT_TRUE(reset.error.empty());
}

TEST(OfflineTextStream, OwnsCopiedSourceAndResult) {
  OfflineTextStream stream;
  std::string source = "original";
  stream.SetSourceText(source);
  source = "changed";
  EXPECT_EQ(stream.GetSourceText(), "original");

  OfflineTranslationResult result;
  result.text = "translation";
  result.chunks.emplace_back();
  result.chunks.back().token_ids = {42, 1};
  stream.SetResult(result);

  result.text.clear();
  result.chunks.front().token_ids.clear();
  EXPECT_EQ(stream.GetResult().text, "translation");
  ASSERT_EQ(stream.GetResult().chunks.size(), 1U);
  EXPECT_EQ(stream.GetResult().chunks.front().token_ids.size(), 2U);
}

TEST(OfflineTextStream, SerializesPartialResultAndChunk) {
  OfflineTranslationResult result;
  result.text = "中文\n\"quoted\"";
  result.source_language = "eng_Latn";
  result.target_language = "zho_Hans";
  result.input_tokens = 12;
  result.generated_tokens = 2;
  result.cancelled = true;
  result.error = "callback failed";

  OfflineTranslationChunkResult chunk;
  chunk.source_begin = 3;
  chunk.source_end = 19;
  chunk.text = result.text;
  chunk.token_ids = {42, 1};
  chunk.input_tokens = 12;
  chunk.generated_tokens = 2;
  chunk.finish_reason = "eos";
  result.chunks.push_back(std::move(chunk));

  auto value = nlohmann::json::parse(result.AsJsonString());
  EXPECT_EQ(value.at("text"), result.text);
  EXPECT_EQ(value.at("source_language"), "eng_Latn");
  EXPECT_EQ(value.at("target_language"), "zho_Hans");
  EXPECT_EQ(value.at("input_tokens"), 12);
  EXPECT_EQ(value.at("generated_tokens"), 2);
  EXPECT_FALSE(value.at("complete").get<bool>());
  EXPECT_TRUE(value.at("cancelled").get<bool>());
  EXPECT_EQ(value.at("error"), "callback failed");

  ASSERT_EQ(value.at("chunks").size(), 1U);
  const auto &item = value.at("chunks").at(0);
  EXPECT_EQ(item.at("source_begin"), 3);
  EXPECT_EQ(item.at("source_end"), 19);
  EXPECT_EQ(item.at("text"), result.text);
  EXPECT_EQ(item.at("token_ids"), nlohmann::json::array({42, 1}));
  EXPECT_EQ(item.at("input_tokens"), 12);
  EXPECT_EQ(item.at("generated_tokens"), 2);
  EXPECT_EQ(item.at("finish_reason"), "eos");

  auto empty = nlohmann::json::parse(OfflineTranslationResult{}.AsJsonString());
  EXPECT_TRUE(empty.at("chunks").is_array());
  EXPECT_TRUE(empty.at("chunks").empty());
}

}  // namespace
}  // namespace sherpa_onnx
