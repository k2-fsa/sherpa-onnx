// sherpa-onnx/csrc/offline-recognizer-transducer-impl-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-recognizer-transducer-impl.h"

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/context-graph.h"
#include "sherpa-onnx/csrc/hypothesis.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-transducer-decoder-utils.h"
#include "sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h"
#include "sherpa-onnx/csrc/offline-transducer-model.h"
#include "sherpa-onnx/csrc/offline-transducer-modified-beam-search-decoder.h"

namespace sherpa_onnx {
namespace {

// A line containing only an ID defines the space token with that ID.
const char *kSymbols = R"(<blk> 0
<unk> 1
你 2
好 3
4
그 5
는 6
괜 7
)";

std::string Decode(const std::vector<int64_t> &tokens, bool remove_cjk_space) {
  SymbolTable symbols(kSymbols, false);
  OfflineTransducerDecoderResult decoded;
  decoded.tokens = tokens;
  return Convert(decoded, symbols, 10, 4, remove_cjk_space).text;
}

void MakeDir(const std::string &dir) {
#ifdef _WIN32
  _mkdir(dir.c_str());
#else
  mkdir(dir.c_str(), 0755);
#endif
}

void RemoveDir(const std::string &dir) {
#ifdef _WIN32
  _rmdir(dir.c_str());
#else
  rmdir(dir.c_str());
#endif
}

std::string MakeUniqueTempDir(const std::string &prefix) {
  static std::atomic<int32_t> counter{0};
#ifdef _WIN32
  int32_t pid = _getpid();
#else
  int32_t pid = static_cast<int32_t>(getpid());
#endif
  return ::testing::TempDir() + prefix + "-" + std::to_string(pid) + "-" +
         std::to_string(counter.fetch_add(1));
}

// Minimal protobuf serializer to emit tiny valid ONNX models in-process so
// unit tests exercise the real OfflineTransducerModel and ORT decoder paths
// without external model downloads.
namespace pb {

void WriteVarint(uint64_t v, std::string *out) {
  while (v >= 0x80u) {
    out->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  out->push_back(static_cast<char>(v));
}

void WriteTag(uint32_t field, uint32_t wire, std::string *out) {
  WriteVarint((static_cast<uint64_t>(field) << 3) | wire, out);
}

void WriteIntField(uint32_t field, int64_t v, std::string *out) {
  WriteTag(field, 0, out);
  WriteVarint(static_cast<uint64_t>(v), out);
}

void WriteBytesField(uint32_t field, const std::string &s, std::string *out) {
  WriteTag(field, 2, out);
  WriteVarint(s.size(), out);
  out->append(s);
}

std::string MakeStringPair(const std::string &k, const std::string &v) {
  std::string out;
  WriteBytesField(1, k, &out);
  WriteBytesField(2, v, &out);
  return out;
}

std::string MakeValueInfo(const std::string &name, int32_t elem_type,
                          const std::vector<int64_t> &dims) {
  std::string shape;
  for (int64_t d : dims) {
    std::string dim;
    if (d < 0) {
      WriteBytesField(2, "N", &dim);
    } else {
      WriteIntField(1, d, &dim);
    }
    WriteBytesField(1, dim, &shape);
  }
  std::string tensor_type;
  WriteIntField(1, elem_type, &tensor_type);
  WriteBytesField(2, shape, &tensor_type);

  std::string type_proto;
  WriteBytesField(1, tensor_type, &type_proto);

  std::string vi;
  WriteBytesField(1, name, &vi);
  WriteBytesField(2, type_proto, &vi);
  return vi;
}

std::string MakeFloatTensor(const std::string &name,
                            const std::vector<int64_t> &dims,
                            const std::vector<float> &vals) {
  std::string out;
  for (int64_t d : dims) {
    WriteIntField(1, d, &out);
  }
  WriteIntField(2, 1 /* FLOAT */, &out);
  WriteBytesField(8, name, &out);
  std::string raw(vals.size() * sizeof(float), '\0');
  std::memcpy(&raw[0], vals.data(), raw.size());
  WriteBytesField(9, raw, &out);
  return out;
}

std::string MakeIntAttr(const std::string &name, int64_t value) {
  std::string out;
  WriteBytesField(1, name, &out);
  WriteIntField(3, value, &out);
  WriteIntField(20, 2 /* INT */, &out);
  return out;
}

std::string MakeNode(const std::string &op_type,
                     const std::vector<std::string> &inputs,
                     const std::vector<std::string> &outputs,
                     const std::vector<std::string> &attrs = {}) {
  std::string out;
  for (const auto &in : inputs) {
    WriteBytesField(1, in, &out);
  }
  for (const auto &o : outputs) {
    WriteBytesField(2, o, &out);
  }
  WriteBytesField(4, op_type, &out);
  for (const auto &a : attrs) {
    WriteBytesField(5, a, &out);
  }
  return out;
}

std::string MakeModel(const std::string &graph,
                      const std::vector<std::pair<std::string, std::string>>
                          &metadata = {}) {
  std::string out;
  WriteIntField(1, 7 /* ir_version */, &out);
  std::string opset;
  WriteBytesField(1, "", &opset);
  WriteIntField(2, 13 /* opset 13 */, &opset);
  WriteBytesField(8, opset, &out);
  WriteBytesField(7, graph, &out);
  for (const auto &kv : metadata) {
    WriteBytesField(14, MakeStringPair(kv.first, kv.second), &out);
  }
  return out;
}

void WriteBinaryFile(const std::string &path, const std::string &content) {
  std::ofstream os(path, std::ios::binary);
  ASSERT_TRUE(os.good()) << path;
  os.write(content.data(), static_cast<std::streamsize>(content.size()));
  ASSERT_TRUE(os.good()) << path;
}

}  // namespace pb

constexpr int32_t kTinyVocab = 6;
constexpr int32_t kTinyContext = 2;
constexpr int32_t kTinyDim = 4;

// Deterministic decoder weights [2, 4] and joiner weights [4, 6].
const std::vector<float> kTinyDecW = {
    0.15f, -0.25f, 0.30f, -0.10f,
    -0.20f, 0.35f, -0.15f, 0.25f,
};

const std::vector<float> kTinyJoinerW = {
    0.8f,  -0.4f, 1.1f,  -0.2f, 0.5f,  -0.9f,
    -0.3f, 0.7f,  -0.6f, 1.2f,  -0.5f, 0.4f,
    0.6f,  -0.8f, 0.3f,  -0.7f, 1.3f,  -0.2f,
    -0.5f, 0.2f,  -0.9f, 0.4f,  -0.3f, 1.4f,
};

struct TinyTransducerFiles {
  std::string dir;
  std::string encoder_path;
  std::string decoder_path;
  std::string joiner_path;
  std::string tokens_path;

  explicit TinyTransducerFiles(const std::string &prefix)
      : dir(MakeUniqueTempDir(prefix)),
        encoder_path(dir + "/encoder.onnx"),
        decoder_path(dir + "/decoder.onnx"),
        joiner_path(dir + "/joiner.onnx"),
        tokens_path(dir + "/tokens.txt") {
    MakeDir(dir);

    // Encoder: Identity(x) -> encoder_out, Identity(x_lens) -> encoder_out_lens
    {
      std::string g;
      pb::WriteBytesField(1, pb::MakeNode("Identity", {"x"}, {"encoder_out"}),
                          &g);
      pb::WriteBytesField(
          1, pb::MakeNode("Identity", {"x_lens"}, {"encoder_out_lens"}), &g);
      pb::WriteBytesField(2, "enc", &g);
      pb::WriteBytesField(11, pb::MakeValueInfo("x", 1, {-1, -1, kTinyDim}),
                          &g);
      pb::WriteBytesField(11, pb::MakeValueInfo("x_lens", 7, {-1}), &g);
      pb::WriteBytesField(
          12, pb::MakeValueInfo("encoder_out", 1, {-1, -1, kTinyDim}), &g);
      pb::WriteBytesField(
          12, pb::MakeValueInfo("encoder_out_lens", 7, {-1}), &g);
      pb::WriteBinaryFile(encoder_path, pb::MakeModel(g));
    }

    // Decoder: Cast(y, float) -> MatMul(W_dec[2, 4]) -> decoder_out[N, 4]
    {
      std::string g;
      pb::WriteBytesField(
          1,
          pb::MakeNode("Cast", {"y"}, {"y_f"}, {pb::MakeIntAttr("to", 1)}),
          &g);
      pb::WriteBytesField(
          1, pb::MakeNode("MatMul", {"y_f", "dec_w"}, {"decoder_out"}), &g);
      pb::WriteBytesField(2, "dec", &g);
      pb::WriteBytesField(
          5, pb::MakeFloatTensor("dec_w", {kTinyContext, kTinyDim}, kTinyDecW),
          &g);
      pb::WriteBytesField(11, pb::MakeValueInfo("y", 7, {-1, kTinyContext}),
                          &g);
      pb::WriteBytesField(
          12, pb::MakeValueInfo("decoder_out", 1, {-1, kTinyDim}), &g);
      pb::WriteBinaryFile(
          decoder_path,
          pb::MakeModel(g, {{"vocab_size", std::to_string(kTinyVocab)},
                            {"context_size", std::to_string(kTinyContext)}}));
    }

    // Joiner: Tanh(encoder_out + decoder_out) @ W_joiner[4, 6] -> logit[N, 6]
    {
      std::string g;
      pb::WriteBytesField(
          1, pb::MakeNode("Add", {"encoder_out", "decoder_out"}, {"sum"}), &g);
      pb::WriteBytesField(1, pb::MakeNode("Tanh", {"sum"}, {"act"}), &g);
      pb::WriteBytesField(
          1, pb::MakeNode("MatMul", {"act", "joiner_w"}, {"logit"}), &g);
      pb::WriteBytesField(2, "joi", &g);
      pb::WriteBytesField(
          5,
          pb::MakeFloatTensor("joiner_w", {kTinyDim, kTinyVocab}, kTinyJoinerW),
          &g);
      pb::WriteBytesField(
          11, pb::MakeValueInfo("encoder_out", 1, {-1, kTinyDim}), &g);
      pb::WriteBytesField(
          11, pb::MakeValueInfo("decoder_out", 1, {-1, kTinyDim}), &g);
      pb::WriteBytesField(12, pb::MakeValueInfo("logit", 1, {-1, kTinyVocab}),
                          &g);
      pb::WriteBinaryFile(joiner_path, pb::MakeModel(g));
    }

    pb::WriteBinaryFile(tokens_path,
                        "<blk> 0\n<unk> 1\na 2\nb 3\nc 4\nd 5\n");
  }

  ~TinyTransducerFiles() {
    std::remove(encoder_path.c_str());
    std::remove(decoder_path.c_str());
    std::remove(joiner_path.c_str());
    std::remove(tokens_path.c_str());
    RemoveDir(dir);
  }
};

std::array<float, kTinyVocab> ReferenceJoinerLogits(
    const float *enc_row, int64_t tok0, int64_t tok1, float blank_penalty) {
  std::array<float, kTinyDim> dec{};
  for (int32_t d = 0; d < kTinyDim; ++d) {
    dec[d] = static_cast<float>(tok0) * kTinyDecW[d] +
             static_cast<float>(tok1) * kTinyDecW[kTinyDim + d];
  }

  std::array<float, kTinyDim> act{};
  for (int32_t d = 0; d < kTinyDim; ++d) {
    act[d] = std::tanh(enc_row[d] + dec[d]);
  }

  std::array<float, kTinyVocab> logits{};
  for (int32_t v = 0; v < kTinyVocab; ++v) {
    float s = 0.0f;
    for (int32_t d = 0; d < kTinyDim; ++d) {
      s += act[d] * kTinyJoinerW[d * kTinyVocab + v];
    }
    logits[v] = s;
  }

  if (blank_penalty > 0.0f) {
    logits[0] -= blank_penalty;
  }
  return logits;
}

std::array<float, kTinyVocab> ReferenceLogSoftmax(
    const std::array<float, kTinyVocab> &logits) {
  float m = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (float v : logits) {
    sum += std::exp(static_cast<double>(v) - m);
  }
  float offset = m + static_cast<float>(std::log(sum));
  std::array<float, kTinyVocab> out{};
  for (int32_t v = 0; v < kTinyVocab; ++v) {
    out[v] = logits[v] - offset;
  }
  return out;
}

OfflineTransducerDecoderResult ReferenceGreedySingle(
    const float *enc_utt, int32_t num_frames, int32_t unk_id,
    float blank_penalty) {
  std::vector<int64_t> tokens = {-1, 0};
  OfflineTransducerDecoderResult res;
  for (int32_t t = 0; t < num_frames; ++t) {
    auto logits = ReferenceJoinerLogits(
        enc_utt + t * kTinyDim, tokens[tokens.size() - 2], tokens.back(),
        blank_penalty);
    auto log_probs = ReferenceLogSoftmax(logits);
    auto y = static_cast<int32_t>(std::distance(
        log_probs.begin(),
        std::max_element(log_probs.begin(), log_probs.end())));
    if (y != 0 && y != unk_id) {
      tokens.push_back(y);
      res.tokens.push_back(y);
      res.timestamps.push_back(t);
      res.ys_log_probs.push_back(log_probs[y]);
    }
  }
  return res;
}

OfflineTransducerDecoderResult ReferenceBeamSingle(
    const float *enc_utt, int32_t num_frames, int32_t max_active_paths,
    int32_t unk_id, float blank_penalty, ContextGraph *context_graph) {
  std::vector<int64_t> blanks = {-1, 0};
  const ContextState *root =
      context_graph != nullptr ? context_graph->Root() : nullptr;
  Hypotheses cur({{blanks, 0, root}});

  for (int32_t t = 0; t < num_frames; ++t) {
    std::vector<Hypothesis> prev;
    for (auto &kv : cur) {
      prev.push_back(kv.second);
    }

    int32_t num_hyps = static_cast<int32_t>(prev.size());
    std::vector<float> scores(num_hyps * kTinyVocab);
    for (int32_t h = 0; h < num_hyps; ++h) {
      const auto &ys = prev[h].ys;
      auto logits = ReferenceJoinerLogits(
          enc_utt + t * kTinyDim, ys[ys.size() - 2], ys.back(), blank_penalty);
      auto lp = ReferenceLogSoftmax(logits);
      for (int32_t v = 0; v < kTinyVocab; ++v) {
        scores[h * kTinyVocab + v] =
            lp[v] + static_cast<float>(prev[h].log_prob);
      }
    }

    auto topk = TopkIndex(scores.data(), static_cast<int32_t>(scores.size()),
                          max_active_paths);
    Hypotheses next;
    for (int32_t k : topk) {
      int32_t hi = k / kTinyVocab;
      int32_t tok = k % kTinyVocab;
      Hypothesis nh = prev[hi];
      float context_score = 0.0f;
      if (tok != 0 && tok != unk_id) {
        nh.ys.push_back(tok);
        nh.timestamps.push_back(t);
        nh.ys_probs.push_back(scores[k] -
                              static_cast<float>(prev[hi].log_prob));
        if (context_graph != nullptr) {
          auto cres = context_graph->ForwardOneStep(nh.context_state, tok,
                                                    false);
          context_score = std::get<0>(cres);
          nh.context_state = std::get<1>(cres);
        }
      }
      nh.log_prob = scores[k] + context_score;
      next.Add(std::move(nh));
    }
    cur = std::move(next);
  }

  if (context_graph != nullptr) {
    for (auto it = cur.begin(); it != cur.end(); ++it) {
      auto cres = context_graph->Finalize(it->second.context_state);
      it->second.log_prob += cres.first;
      it->second.context_state = cres.second;
    }
  }

  Hypothesis best = cur.GetMostProbable(true);
  OfflineTransducerDecoderResult res;
  res.tokens = {best.ys.begin() + kTinyContext, best.ys.end()};
  res.timestamps = std::move(best.timestamps);
  res.ys_log_probs = std::move(best.ys_probs);
  return res;
}

TEST(OfflineTransducerConvert, RemoveCjkSpaceEnabled) {
  // "你 好" -> "你好"
  EXPECT_EQ(Decode({2, 4, 3}, true), "你好");
  // Korean keeps its word spaces: "그는 괜" is left untouched
  EXPECT_EQ(Decode({5, 6, 4, 7}, true), "그는 괜");
}

TEST(OfflineTransducerConvert, RemoveCjkSpaceDisabled) {
  // "你 好" keeps its space
  EXPECT_EQ(Decode({2, 4, 3}, false), "你 好");
  EXPECT_EQ(Decode({5, 6, 4, 7}, false), "그는 괜");
}

TEST(OfflineTransducerConvert, RemoveCjkSpaceDefaultsToEnabled) {
  SymbolTable symbols(kSymbols, false);
  OfflineTransducerDecoderResult decoded;
  decoded.tokens = {2, 4, 3};
  EXPECT_EQ(Convert(decoded, symbols, 10, 4).text, "你好");
}

TEST(TransducerDecoderCache, DeduplicatesMissesAndSkipsCachedCalls) {
  Ort::AllocatorWithDefaultOptions allocator;
  int32_t run_calls = 0;
  int32_t evaluated_rows = 0;

  auto fake_run = [&](Ort::Value input) {
    ++run_calls;
    auto shape = input.GetTensorTypeAndShapeInfo().GetShape();
    int32_t batch = static_cast<int32_t>(shape[0]);
    int32_t ctx = static_cast<int32_t>(shape[1]);
    evaluated_rows += batch;

    std::array<int64_t, 2> out_shape{batch, 3};
    Ort::Value out = Ort::Value::CreateTensor<float>(
        allocator, out_shape.data(), out_shape.size());
    const int64_t *src = input.GetTensorData<int64_t>();
    float *dst = out.GetTensorMutableData<float>();
    for (int32_t i = 0; i < batch; ++i) {
      dst[i * 3 + 0] = static_cast<float>(src[i * ctx + 0]);
      dst[i * 3 + 1] = static_cast<float>(src[i * ctx + ctx - 1]);
      dst[i * 3 + 2] = static_cast<float>(src[i * ctx + 0] + src[i * ctx + 1]);
    }
    return out;
  };

  TransducerDecoderCache cache(2);
  std::array<int64_t, 2> c0{-1, 0};
  std::array<int64_t, 2> c1{0, 5};
  std::array<int64_t, 2> c2{5, 9};
  std::vector<int32_t> ids;

  // Duplicate misses in one batch should only invoke decoder once per unique
  // context.
  cache.Resolve({c0.data(), c1.data(), c0.data(), c1.data()}, fake_run, &ids);
  ASSERT_EQ(ids.size(), 4u);
  EXPECT_EQ(ids[0], ids[2]);
  EXPECT_EQ(ids[1], ids[3]);
  EXPECT_NE(ids[0], ids[1]);
  EXPECT_EQ(run_calls, 1);
  EXPECT_EQ(evaluated_rows, 2);
  EXPECT_FLOAT_EQ(cache.Row(ids[0])[0], -1.0f);
  EXPECT_FLOAT_EQ(cache.Row(ids[1])[1], 5.0f);

  // Full cache hit must not call the decoder at all.
  cache.Resolve({c1.data(), c0.data()}, fake_run, &ids);
  EXPECT_EQ(run_calls, 1);
  EXPECT_EQ(evaluated_rows, 2);

  // Partial hit evaluates only the unseen context.
  cache.Resolve({c0.data(), c2.data(), c1.data()}, fake_run, &ids);
  EXPECT_EQ(run_calls, 2);
  EXPECT_EQ(evaluated_rows, 3);
  EXPECT_EQ(cache.NumCached(), 3);
  EXPECT_FLOAT_EQ(cache.Row(ids[1])[2], 14.0f);
}

TEST(TransducerDecoderCache, SupportsContextSizeAboveInlineCapacity) {
  Ort::AllocatorWithDefaultOptions allocator;
  int32_t run_calls = 0;

  auto fake_run = [&](Ort::Value input) {
    ++run_calls;
    auto shape = input.GetTensorTypeAndShapeInfo().GetShape();
    int32_t batch = static_cast<int32_t>(shape[0]);
    int32_t ctx = static_cast<int32_t>(shape[1]);
    std::array<int64_t, 2> out_shape{batch, 2};
    Ort::Value out = Ort::Value::CreateTensor<float>(
        allocator, out_shape.data(), out_shape.size());
    const int64_t *src = input.GetTensorData<int64_t>();
    float *dst = out.GetTensorMutableData<float>();
    for (int32_t i = 0; i < batch; ++i) {
      float sum = 0.0f;
      for (int32_t c = 0; c < ctx; ++c) {
        sum += static_cast<float>(src[i * ctx + c]);
      }
      dst[i * 2 + 0] = sum;
      dst[i * 2 + 1] = static_cast<float>(src[i * ctx + ctx - 1]);
    }
    return out;
  };

  TransducerDecoderCache cache(6);
  std::array<int64_t, 6> a{-1, -1, -1, -1, 0, 2};
  std::array<int64_t, 6> b{-1, -1, -1, -1, 0, 3};
  std::vector<int32_t> ids;

  cache.Resolve({a.data(), b.data(), a.data()}, fake_run, &ids);
  EXPECT_EQ(run_calls, 1);
  EXPECT_EQ(ids[0], ids[2]);
  EXPECT_NE(ids[0], ids[1]);
  EXPECT_FLOAT_EQ(cache.Row(ids[0])[1], 2.0f);
  EXPECT_FLOAT_EQ(cache.Row(ids[1])[1], 3.0f);
}

TEST(DeduplicateFrameJoinerRows, DeduplicatesPerUtteranceOnly) {
  // Utterance 0 has contexts {10, 20, 10}; utterance 1 has {10, 10}.
  // Context 10 in utterance 1 must stay distinct from utterance 0.
  std::vector<int32_t> splits = {0, 3, 5};
  std::vector<int32_t> ctx_ids = {10, 20, 10, 10, 10};
  std::vector<int32_t> hyp_to_row;
  std::vector<int32_t> uniq_utts;
  std::vector<int32_t> uniq_ctxs;

  int32_t num_unique = DeduplicateFrameJoinerRows(
      2, splits, ctx_ids, &hyp_to_row, &uniq_utts, &uniq_ctxs);

  EXPECT_EQ(num_unique, 3);
  EXPECT_EQ(hyp_to_row, (std::vector<int32_t>{0, 1, 0, 2, 2}));
  EXPECT_EQ(uniq_utts, (std::vector<int32_t>{0, 0, 1}));
  EXPECT_EQ(uniq_ctxs, (std::vector<int32_t>{10, 20, 10}));
}

TEST(SelectRowTopK, MatchesTopkIndexAndReusesStorage) {
  std::vector<float> row(64);
  for (int32_t i = 0; i < 64; ++i) {
    row[i] = static_cast<float>((i * 29) % 17) - 8.0f;
  }

  std::vector<TokenScore> out;
  for (int32_t k : {0, 1, 4, 32, 33, 64, 80}) {
    SelectRowTopK(row.data(), static_cast<int32_t>(row.size()), k, &out);
    auto expected =
        TopkIndex(row.data(), static_cast<int32_t>(row.size()), k);
    ASSERT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(out[i].index, expected[i]);
      EXPECT_FLOAT_EQ(out[i].value, row[expected[i]]);
    }
  }
}

TEST(AddOrMergeHypothesis, MergesIdenticalSequencesAcrossLinearAndHashPaths) {
  std::vector<Hypothesis> hyps;
  std::unordered_map<std::vector<int64_t>, size_t, TokenSequenceHash> index;

  for (int32_t i = 0; i < 40; ++i) {
    Hypothesis h({-1, 0, i}, -1.0 - 0.1 * i);
    h.timestamps = {i};
    AddOrMergeHypothesis(std::move(h), &hyps, &index);
  }
  ASSERT_EQ(hyps.size(), 40u);

  // Merge into both an early element (< 32) and a late element (>= 32).
  Hypothesis dup_early({-1, 0, 3}, -2.0);
  dup_early.timestamps = {999};
  AddOrMergeHypothesis(std::move(dup_early), &hyps, &index);

  Hypothesis dup_late({-1, 0, 38}, -3.0);
  dup_late.timestamps = {888};
  AddOrMergeHypothesis(std::move(dup_late), &hyps, &index);

  ASSERT_EQ(hyps.size(), 40u);
  EXPECT_EQ(hyps[3].timestamps, (std::vector<int32_t>{3}));
  EXPECT_NEAR(hyps[3].log_prob, LogAdd<double>()(-1.3, -2.0), 1e-12);
  EXPECT_EQ(hyps[38].timestamps, (std::vector<int32_t>{38}));
  EXPECT_NEAR(hyps[38].log_prob, LogAdd<double>()(-4.8, -3.0), 1e-12);
}

TEST(OfflineTransducerDecoders, GreedyMatchesReferenceSingleAndBatched) {
  TinyTransducerFiles files("sherpa_onnx_tiny_transducer_greedy_tmp");

  OfflineModelConfig config;
  config.transducer.encoder_filename = files.encoder_path;
  config.transducer.decoder_filename = files.decoder_path;
  config.transducer.joiner_filename = files.joiner_path;
  config.tokens = files.tokens_path;
  config.num_threads = 1;
  config.provider = "cpu";

  OfflineTransducerModel model(config);
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // 3 streams with unsorted lengths including an empty stream (0 frames).
  std::vector<int64_t> lengths = {3, 6, 0};
  int32_t max_t = 6;
  std::vector<float> enc_data(3 * max_t * kTinyDim, 0.0f);
  for (int32_t b = 0; b < 3; ++b) {
    for (int32_t t = 0; t < max_t; ++t) {
      for (int32_t d = 0; d < kTinyDim; ++d) {
        enc_data[(b * max_t + t) * kTinyDim + d] =
            std::sin(static_cast<float>(b * 17 + t * 5 + d * 3)) * 2.5f;
      }
    }
  }

  for (float blank_penalty : {0.0f, 0.7f}) {
    OfflineTransducerGreedySearchDecoder decoder(&model, 1 /* unk_id */,
                                                 blank_penalty);

    // Single-stream path (batch_size == 1).
    {
      std::vector<float> single_enc(enc_data.begin() + max_t * kTinyDim,
                                    enc_data.begin() + 2 * max_t * kTinyDim);
      int64_t single_len = lengths[1];
      std::array<int64_t, 3> enc_shape{1, max_t, kTinyDim};
      std::array<int64_t, 1> len_shape{1};
      auto res = decoder.Decode(
          Ort::Value::CreateTensor(memory_info, single_enc.data(),
                                   single_enc.size(), enc_shape.data(), 3),
          Ort::Value::CreateTensor(memory_info, &single_len, 1,
                                   len_shape.data(), 1));
      auto expected = ReferenceGreedySingle(
          single_enc.data(), static_cast<int32_t>(single_len), 1,
          blank_penalty);
      ASSERT_EQ(res.size(), 1u);
      EXPECT_EQ(res[0].tokens, expected.tokens);
      EXPECT_EQ(res[0].timestamps, expected.timestamps);
      ASSERT_EQ(res[0].ys_log_probs.size(), expected.ys_log_probs.size());
      for (size_t i = 0; i < expected.ys_log_probs.size(); ++i) {
        EXPECT_NEAR(res[0].ys_log_probs[i], expected.ys_log_probs[i], 1e-5f);
      }
    }

    // Batched path with unsorted lengths and a zero-length lane.
    {
      std::array<int64_t, 3> enc_shape{3, max_t, kTinyDim};
      std::array<int64_t, 1> len_shape{3};
      auto res = decoder.Decode(
          Ort::Value::CreateTensor(memory_info, enc_data.data(),
                                   enc_data.size(), enc_shape.data(), 3),
          Ort::Value::CreateTensor(memory_info, lengths.data(), 3,
                                   len_shape.data(), 1));
      ASSERT_EQ(res.size(), 3u);
      for (int32_t b = 0; b < 3; ++b) {
        auto expected = ReferenceGreedySingle(
            enc_data.data() + b * max_t * kTinyDim,
            static_cast<int32_t>(lengths[b]), 1, blank_penalty);
        EXPECT_EQ(res[b].tokens, expected.tokens) << "stream " << b;
        EXPECT_EQ(res[b].timestamps, expected.timestamps) << "stream " << b;
        ASSERT_EQ(res[b].ys_log_probs.size(), expected.ys_log_probs.size());
        for (size_t i = 0; i < expected.ys_log_probs.size(); ++i) {
          EXPECT_NEAR(res[b].ys_log_probs[i], expected.ys_log_probs[i],
                      1e-5f);
        }
      }
    }
  }
}

TEST(OfflineTransducerDecoders, ModifiedBeamMatchesReferenceWithHotwords) {
  TinyTransducerFiles files("sherpa_onnx_tiny_transducer_beam_tmp");

  OfflineModelConfig config;
  config.transducer.encoder_filename = files.encoder_path;
  config.transducer.decoder_filename = files.decoder_path;
  config.transducer.joiner_filename = files.joiner_path;
  config.tokens = files.tokens_path;
  config.num_threads = 1;
  config.provider = "cpu";

  OfflineTransducerModel model(config);
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // 4 streams with unsorted lengths including an empty stream (0 frames).
  std::vector<int64_t> lengths = {4, 7, 0, 2};
  int32_t max_t = 7;
  std::vector<float> enc_data(4 * max_t * kTinyDim, 0.0f);
  for (int32_t b = 0; b < 4; ++b) {
    for (int32_t t = 0; t < max_t; ++t) {
      for (int32_t d = 0; d < kTinyDim; ++d) {
        enc_data[(b * max_t + t) * kTinyDim + d] =
            std::cos(static_cast<float>(b * 13 + t * 7 + d * 2)) * 2.0f;
      }
    }
  }

  auto hotwords_graph = std::make_shared<ContextGraph>(
      std::vector<std::vector<int32_t>>{{2, 3}, {4, 5}}, 1.5f,
      std::vector<float>{1.5f, 2.0f});

  FeatureExtractorConfig feat_cfg;
  std::vector<std::unique_ptr<OfflineStream>> streams;
  streams.push_back(std::make_unique<OfflineStream>(feat_cfg, hotwords_graph));
  streams.push_back(std::make_unique<OfflineStream>(feat_cfg, nullptr));
  streams.push_back(std::make_unique<OfflineStream>(feat_cfg, nullptr));
  streams.push_back(std::make_unique<OfflineStream>(feat_cfg, hotwords_graph));
  std::array<OfflineStream *, 4> stream_ptrs{streams[0].get(), streams[1].get(),
                                             streams[2].get(),
                                             streams[3].get()};

  for (float blank_penalty : {0.0f, 0.5f}) {
    OfflineTransducerModifiedBeamSearchDecoder decoder(
        &model, nullptr, 4 /* max_active_paths */, 0.0f, 1 /* unk_id */,
        blank_penalty);

    // Single-stream path with hotwords.
    {
      std::vector<float> single_enc(enc_data.begin(),
                                    enc_data.begin() + max_t * kTinyDim);
      int64_t single_len = lengths[0];
      std::array<int64_t, 3> enc_shape{1, max_t, kTinyDim};
      std::array<int64_t, 1> len_shape{1};
      OfflineStream *one_stream = streams[0].get();
      auto res = decoder.Decode(
          Ort::Value::CreateTensor(memory_info, single_enc.data(),
                                   single_enc.size(), enc_shape.data(), 3),
          Ort::Value::CreateTensor(memory_info, &single_len, 1,
                                   len_shape.data(), 1),
          &one_stream, 1);
      auto expected = ReferenceBeamSingle(
          single_enc.data(), static_cast<int32_t>(single_len), 4, 1,
          blank_penalty, hotwords_graph.get());
      ASSERT_EQ(res.size(), 1u);
      EXPECT_EQ(res[0].tokens, expected.tokens);
      EXPECT_EQ(res[0].timestamps, expected.timestamps);
      ASSERT_EQ(res[0].ys_log_probs.size(), expected.ys_log_probs.size());
      for (size_t i = 0; i < expected.ys_log_probs.size(); ++i) {
        EXPECT_NEAR(res[0].ys_log_probs[i], expected.ys_log_probs[i], 1e-5f);
      }
    }

    // Batched path with mixed hotword / non-hotword streams, unsorted lengths,
    // and a zero-length lane.
    {
      std::array<int64_t, 3> enc_shape{4, max_t, kTinyDim};
      std::array<int64_t, 1> len_shape{4};
      auto res = decoder.Decode(
          Ort::Value::CreateTensor(memory_info, enc_data.data(),
                                   enc_data.size(), enc_shape.data(), 3),
          Ort::Value::CreateTensor(memory_info, lengths.data(), 4,
                                   len_shape.data(), 1),
          stream_ptrs.data(), 4);
      ASSERT_EQ(res.size(), 4u);
      for (int32_t b = 0; b < 4; ++b) {
        ContextGraph *cg = streams[b]->GetContextGraph().get();
        auto expected = ReferenceBeamSingle(
            enc_data.data() + b * max_t * kTinyDim,
            static_cast<int32_t>(lengths[b]), 4, 1, blank_penalty, cg);
        EXPECT_EQ(res[b].tokens, expected.tokens) << "stream " << b;
        EXPECT_EQ(res[b].timestamps, expected.timestamps) << "stream " << b;
        ASSERT_EQ(res[b].ys_log_probs.size(), expected.ys_log_probs.size());
        for (size_t i = 0; i < expected.ys_log_probs.size(); ++i) {
          EXPECT_NEAR(res[b].ys_log_probs[i], expected.ys_log_probs[i],
                      1e-5f);
        }
      }
    }
  }

  // Clamped single-stream length (> encoder_out_shape[1]) and
  // max_active_paths == 0 stay safe without OOB reads or 0-row joiner calls.
  {
    std::vector<float> single_enc(enc_data.begin(),
                                  enc_data.begin() + max_t * kTinyDim);
    int64_t overlong = max_t + 5;
    std::array<int64_t, 3> enc_shape{1, max_t, kTinyDim};
    std::array<int64_t, 1> len_shape{1};

    OfflineTransducerGreedySearchDecoder greedy(&model, 1, 0.0f);
    auto greedy_res = greedy.Decode(
        Ort::Value::CreateTensor(memory_info, single_enc.data(),
                                 single_enc.size(), enc_shape.data(), 3),
        Ort::Value::CreateTensor(memory_info, &overlong, 1, len_shape.data(),
                                 1));
    auto expected_greedy =
        ReferenceGreedySingle(single_enc.data(), max_t, 1, 0.0f);
    ASSERT_EQ(greedy_res.size(), 1u);
    EXPECT_EQ(greedy_res[0].tokens, expected_greedy.tokens);

    OfflineTransducerModifiedBeamSearchDecoder zero_beam(&model, nullptr, 0,
                                                         0.0f, 1, 0.0f);
    auto zero_res = zero_beam.Decode(
        Ort::Value::CreateTensor(memory_info, single_enc.data(),
                                 single_enc.size(), enc_shape.data(), 3),
        Ort::Value::CreateTensor(memory_info, &overlong, 1, len_shape.data(),
                                 1));
    ASSERT_EQ(zero_res.size(), 1u);
    EXPECT_TRUE(zero_res[0].tokens.empty());
  }
}

}  // namespace
}  // namespace sherpa_onnx
