// sherpa-onnx/csrc/nemotron-diarization-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include "sherpa-onnx/csrc/nemotron-diarization.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#if SHERPA_ONNX_ENABLE_C_API
#include "sherpa-onnx/c-api/cxx-api.h"
#endif
#include "sherpa-onnx/csrc/online-speaker-diarization.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace sherpa_onnx::nemotron_diarization {
namespace {

class RecordingStream final : public StreamingDiarizer {
 public:
  using StreamingDiarizer::StreamingDiarizer;
  std::vector<Chunk> chunks;
  std::vector<std::vector<float>> windows;
  bool fail = false;

  std::vector<uint8_t> Feed(const float *samples, int32_t count) {
    AcceptWaveform(samples, count);
    return Drain();
  }

  std::vector<uint8_t> Finish() {
    InputFinished();
    return Drain();
  }

 private:
  std::vector<uint8_t> Drain() {
    std::vector<uint8_t> result;
    while (IsReady()) {
      auto block = Decode();
      result.insert(result.end(), block.begin(), block.end());
    }
    return result;
  }

  void RunChunk(const Chunk &chunk, std::vector<float> window,
                std::vector<uint8_t> *output) override {
    if (fail) {
      throw std::runtime_error("Inference failed");
    }
    chunks.push_back(chunk);
    windows.push_back(std::move(window));
    output->insert(output->end(), chunk.commit,
                   uint8_t{1} << (chunks.size() % 8));
  }
};

TEST(NemotronDiarization, ChunkSizeAndLookahead) {
  struct Expected {
    int32_t latency = 0;
    int32_t chunk = 0;
    int32_t right = 0;
    int32_t fifo = 0;
    int32_t update = 0;
  };
  const Expected profiles[] = {{320, 3, 1, 264, 222},
                               {640, 6, 2, 264, 222},
                               {1040, 9, 4, 264, 222},
                               {30400, 340, 40, 40, 300}};
  for (const auto &expected : profiles) {
    SCOPED_TRACE(expected.latency);
    const auto profile = GetProfile(expected.chunk * 80);
    EXPECT_EQ(profile.chunk, expected.chunk);
    EXPECT_EQ(profile.right, expected.right);
    EXPECT_EQ(profile.fifo, expected.fifo);
    EXPECT_EQ(profile.update, expected.update);
    RecordingStream stream(profile);
    const int32_t samples = expected.latency * 16 + 40;
    std::vector<float> audio(samples, 0.5f);
    EXPECT_TRUE(stream.Feed(audio.data(), samples - 1).empty());
    EXPECT_TRUE(stream.chunks.empty());
    auto masks = stream.Feed(&audio.back(), 1);
    EXPECT_EQ(masks.size(), expected.chunk * 8u);
    ASSERT_EQ(stream.chunks.size(), 1u);
    EXPECT_EQ(stream.chunks[0].valid, expected.latency / 10);
    EXPECT_EQ(stream.chunks[0].frames, expected.latency / 10);
    EXPECT_TRUE(stream.chunks[0].update_cache);
    EXPECT_EQ(stream.Finish().size(), expected.right * 8u + 1);
    ASSERT_EQ(stream.chunks.size(), 2u);
    EXPECT_EQ(stream.chunks[1].valid, expected.right * 8);
    EXPECT_EQ(stream.chunks[1].frames,
              expected.right * 8 + (expected.latency == 30400));
    EXPECT_FALSE(stream.chunks[1].update_cache);
    EXPECT_TRUE(stream.Finish().empty());
  }
}

TEST(NemotronDiarization, IndependentStreamsAndIrregularPackets) {
  for (int32_t chunk_ms : {240, 480, 720, 27200}) {
    SCOPED_TRACE(chunk_ms);
    const auto profile = GetProfile(chunk_ms);
    RecordingStream whole(profile);
    RecordingStream split(profile);
    const int32_t count = 2 * profile.WindowFrames() * kHop + 37;
    std::vector<float> audio(count);
    for (int32_t index = 0; index < count; ++index) {
      audio[index] = (index % 257 - 128) / 128.0f;
    }
    EXPECT_TRUE(split.Feed(audio.data(), 1).empty());
    auto expected = whole.Feed(audio.data(), count);
    auto tail = whole.Finish();
    expected.insert(expected.end(), tail.begin(), tail.end());
    ASSERT_EQ(expected.size(), static_cast<size_t>(count / 160 + 1));
    std::vector<uint8_t> actual;
    for (int32_t offset = 1; offset < count;) {
      const int32_t size = std::min(count - offset, 1 + offset % 977);
      auto part = split.Feed(audio.data() + offset, size);
      actual.insert(actual.end(), part.begin(), part.end());
      offset += size;
    }
    tail = split.Finish();
    actual.insert(actual.end(), tail.begin(), tail.end());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(split.windows, whole.windows);
    ASSERT_GE(split.windows.size(), 2u);
    const int32_t step = profile.CommittedFrames();
    const int32_t end = step * kHop + profile.WindowSamples(false);
    EXPECT_EQ(split.windows[1],
              PrepareWindow(audio.data(), end, step, profile.WindowFrames()));
  }
}

TEST(NemotronDiarization, FinalPartialFrame) {
  const auto profile = GetProfile(240);
  std::vector<float> audio(24 * 160 + 1);
  for (int32_t count : {0, 1, 159, 160, 161, 3839, 3840, 3841}) {
    SCOPED_TRACE(count);
    RecordingStream stream(profile);
    EXPECT_TRUE(stream.Feed(audio.data(), count).empty());
    auto masks = stream.Finish();
    EXPECT_EQ(masks.size(), static_cast<size_t>((count + 159) / 160));
    if (count % kHop != 0) {
      ASSERT_FALSE(masks.empty());
      EXPECT_EQ(masks.back(), 0);
    }
    if (count < kHop) {
      EXPECT_TRUE(stream.chunks.empty());
      EXPECT_EQ(masks, std::vector<uint8_t>(count > 0, 0));
    } else {
      ASSERT_EQ(stream.chunks.size(), 1u);
      EXPECT_EQ(stream.chunks.back().valid, count / kHop);
      EXPECT_EQ(stream.chunks.back().commit, count / kHop);
      EXPECT_FALSE(stream.chunks.back().update_cache);
    }
  }
}

TEST(NemotronDiarization, LastStreamingWindowCommitsAllValidFrames) {
  for (int32_t chunk_ms : {240, 480, 720}) {
    SCOPED_TRACE(chunk_ms);
    const auto profile = GetProfile(chunk_ms);
    const int32_t window = profile.WindowFrames() * kHop;
    const int32_t step = profile.CommittedFrames() * kHop;
    std::vector<float> audio(window + step + 144, 0.25f);
    RecordingStream stream(profile);
    EXPECT_EQ(stream.Feed(audio.data(), window + step + 143).size(),
              static_cast<size_t>(profile.CommittedFrames()));
    EXPECT_EQ(stream.Finish().size(),
              static_cast<size_t>(profile.WindowFrames() + 1));
    ASSERT_EQ(stream.chunks.size(), 2u);
    EXPECT_EQ(stream.chunks.back().commit, profile.WindowFrames());
    EXPECT_EQ(stream.chunks.back().frames, profile.WindowFrames());
    EXPECT_FALSE(stream.chunks.back().update_cache);

    RecordingStream full(profile);
    EXPECT_EQ(full.Feed(audio.data(), audio.size()).size(),
              static_cast<size_t>(2 * profile.CommittedFrames()));
    ASSERT_EQ(full.windows.size(), 2u);
    const auto expected =
        PrepareWindow(audio.data(), audio.size(), profile.CommittedFrames(),
                      profile.WindowFrames());
    EXPECT_EQ(full.windows[1], expected);
  }
}

TEST(NemotronDiarization, CacheAdvancesOnlyForCompleteFrames) {
  for (int32_t chunk_ms : {240, 480, 720, 27200}) {
    SCOPED_TRACE(chunk_ms);
    const auto profile = GetProfile(chunk_ms);
    const int32_t step = profile.CommittedFrames();
    std::vector<float> audio((step + 1) * kHop);
    for (int32_t extra : {0, 1, kHop - 1, kHop}) {
      SCOPED_TRACE(extra);
      RecordingStream stream(profile);
      EXPECT_TRUE(stream.Feed(audio.data(), step * kHop + extra).empty());
      auto masks = stream.Finish();
      ASSERT_EQ(masks.size(), static_cast<size_t>(step + (extra > 0)));
      const bool next_chunk = chunk_ms == 27200 && extra == kHop;
      ASSERT_EQ(stream.chunks.size(), next_chunk ? 2u : 1u);
      EXPECT_EQ(stream.chunks.front().update_cache, next_chunk);
      EXPECT_EQ(masks[step - 1], 2);
      if (extra > 0) {
        EXPECT_EQ(masks.back(), extra == kHop ? (next_chunk ? 4 : 2) : 0);
      }
    }
  }
}

TEST(NemotronDiarization, InvalidInputAndFailure) {
  const auto profile = GetProfile(240);
  RecordingStream stream(profile);
  std::vector<float> audio(5160);
  EXPECT_THROW(stream.Feed(nullptr, 1), std::invalid_argument);
  EXPECT_THROW(stream.Feed(audio.data(), -1), std::invalid_argument);
  EXPECT_TRUE(stream.Feed(nullptr, 0).empty());
  EXPECT_TRUE(stream.Finish().empty());
  EXPECT_THROW(stream.Feed(audio.data(), 1), std::invalid_argument);
  RecordingStream failing(profile);
  failing.fail = true;
  EXPECT_THROW(failing.Feed(audio.data(), audio.size()), std::runtime_error);
  EXPECT_THROW(failing.IsReady(), std::runtime_error);
  EXPECT_THROW(failing.Decode(), std::runtime_error);
  EXPECT_THROW(failing.Finish(), std::runtime_error);
  EXPECT_THROW(failing.Feed(audio.data(), 1), std::runtime_error);
}

TEST(NemotronDiarization, RejectNonFinitePacketWithoutChangingStream) {
  const auto profile = GetProfile(240);
  const int32_t count = profile.WindowSamples(true);
  std::vector<float> audio(count, 0.25f);
  RecordingStream stream(profile);
  stream.AcceptWaveform(audio.data(), count - 1);

  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (float invalid : {infinity, -infinity, nan}) {
    const float packet[] = {0.5f, invalid};
    EXPECT_THROW(stream.AcceptWaveform(packet, 2), std::invalid_argument);
    EXPECT_FALSE(stream.IsReady());
  }

  stream.AcceptWaveform(&audio.back(), 1);
  ASSERT_TRUE(stream.IsReady());
  stream.Decode();
  ASSERT_EQ(stream.windows.size(), 1u);
  EXPECT_EQ(stream.windows.front(),
            PrepareWindow(audio.data(), count, 0, profile.WindowFrames()));
}

TEST(NemotronDiarization, StreamingCacheWarmupAndCompression) {
  EXPECT_THROW(GetProfile(321), std::invalid_argument);
  const auto profile = GetProfile(240);
  SpeakerCache cache(profile);
  std::vector<float> silence(kHidden, -1);
  std::vector<float> embeddings(540 * kHidden);
  std::vector<float> logits(540 * kSpeakers * kFactor, -5);
  for (int32_t index = 0; index < 540; ++index) {
    embeddings[index * kHidden] = index;
  }
  for (int32_t chunk = 1; chunk <= 163; ++chunk) {
    cache.Update(embeddings.data(), logits.data(), silence.data());
    if (chunk == 88) {
      EXPECT_EQ(cache.Cached(), 0);
      EXPECT_EQ(cache.Size(), 264);
    } else if (chunk == 89) {
      EXPECT_EQ(cache.Cached(), 222);
      EXPECT_EQ(cache.Size(), 267);
    }
  }
  EXPECT_EQ(cache.Cached(), 264);
  EXPECT_EQ(cache.Size(), 309);
  EXPECT_EQ(cache.Data()[0], -1);
  EXPECT_EQ(cache.Data()[264 * kHidden], 444);
  EXPECT_EQ(cache.Data()[308 * kHidden], 488);
  for (int32_t chunk = 0; chunk < 74; ++chunk) {
    cache.Update(embeddings.data(), logits.data(), silence.data());
  }
  ASSERT_EQ(cache.Cached(), 264);
  ASSERT_EQ(cache.Size(), 309);
  EXPECT_EQ(cache.Data()[264 * kHidden], 486);
  EXPECT_EQ(cache.Data()[308 * kHidden], 530);
}

TEST(NemotronDiarization, PackedActivityFrameCount) {
  OnlineSpeakerDiarizationResult result;
  EXPECT_EQ(result.NumFrames(), 0);
  result.speaker_activity = {1, 0, 0, 1, 1, 1};
  result.num_speaker_slots = 8;
  EXPECT_EQ(result.NumFrames(), 6);
  result.num_speaker_slots = 9;
  EXPECT_EQ(result.NumFrames(), 3);
  result.num_speaker_slots = 17;
  EXPECT_EQ(result.NumFrames(), 2);
}

TEST(NemotronDiarization, OnlineConfiguration) {
  OnlineSpeakerDiarizationConfig config;
  EXPECT_EQ(config.chunk_size_ms, 0);
  EXPECT_EQ(GetProfile(0).CommittedFrames(), 72);
  EXPECT_EQ(GetProfile(0).WindowFrames(), 104);
  for (int32_t invalid : {-1, 320, 640, 1040, 30400}) {
    EXPECT_THROW(GetProfile(invalid), std::invalid_argument);
  }
  EXPECT_FALSE(config.Validate());
  config.model = __FILE__;
  EXPECT_TRUE(config.Validate());
  config.chunk_size_ms = 320;
  EXPECT_FALSE(config.Validate());
  EXPECT_THROW(OnlineSpeakerDiarization{config}, std::invalid_argument);
  config.chunk_size_ms = 240;
  config.num_threads = -1;
  EXPECT_FALSE(config.Validate());
  EXPECT_THROW(OnlineSpeakerDiarization{config}, std::invalid_argument);
}

TEST(NemotronDiarization, IncrementalInputAndFlush) {
  const char *model = std::getenv("SHERPA_ONNX_NEMOTRON_MODEL");
  const char *wave = std::getenv("SHERPA_ONNX_NEMOTRON_WAVE");
  if (!model || !wave) {
    GTEST_SKIP() << "Set Nemotron model and wave paths";
  }
  int32_t rate = 0;
  bool ok = false;
  auto audio = ReadWave(wave, &rate, &ok);
  ASSERT_TRUE(ok);
  ASSERT_EQ(rate, 16000);
  for (int32_t chunk_ms : {240, 480, 720, 27200}) {
    SCOPED_TRACE(chunk_ms);
    OnlineSpeakerDiarizationConfig config;
    config.model = model;
    config.chunk_size_ms = chunk_ms;
    ASSERT_TRUE(config.Validate());
    OnlineSpeakerDiarization diarizer(config);
    OnlineStream unrelated;
    EXPECT_THROW(diarizer.IsReady(&unrelated), std::invalid_argument);
    EXPECT_THROW(diarizer.DecodeStream(&unrelated), std::invalid_argument);
    EXPECT_THROW(diarizer.GetResult(&unrelated), std::invalid_argument);
    EXPECT_THROW(diarizer.Reset(&unrelated), std::invalid_argument);
    auto stream = diarizer.CreateStream();
    auto second = diarizer.CreateStream();
    EXPECT_FALSE(diarizer.IsReady(stream.get()));
    EXPECT_THROW(diarizer.DecodeStream(stream.get()), std::logic_error);
    EXPECT_THROW(stream->AcceptWaveform(8000, audio.data(), 1),
                 std::invalid_argument);
    EXPECT_THROW(diarizer.IsReady(nullptr), std::invalid_argument);
    stream->InputFinished();
    EXPECT_FALSE(diarizer.IsReady(stream.get()));
    diarizer.Reset(stream.get());
    stream->AcceptWaveform(rate, audio.data(), 1);
    stream->InputFinished();
    ASSERT_TRUE(diarizer.IsReady(stream.get()));
    diarizer.DecodeStream(stream.get());
    EXPECT_EQ(diarizer.GetResult(stream.get()).speaker_activity,
              std::vector<uint8_t>({0}));
    diarizer.Reset(stream.get());
    EXPECT_TRUE(diarizer.GetResult(stream.get()).speaker_activity.empty());
    const auto profile = GetProfile(chunk_ms);
    const int32_t window = profile.WindowSamples(true);
    const int32_t step = chunk_ms / 10;
    const int32_t count = profile.WindowSamples(false) + step * kHop + 1;
    ASSERT_GE(audio.size(), static_cast<size_t>(count));
    stream->AcceptWaveform(rate, audio.data(), window - 1);
    EXPECT_FALSE(diarizer.IsReady(stream.get()));
    second->AcceptWaveform(rate, audio.data(), count);
    second->InputFinished();
    stream->AcceptWaveform(rate, audio.data() + window - 1, 1);
    int64_t frame = 0;
    for (int32_t index = 0; index < 3; ++index) {
      ASSERT_TRUE(diarizer.IsReady(stream.get()));
      ASSERT_TRUE(diarizer.IsReady(second.get()));
      diarizer.DecodeStream(stream.get());
      diarizer.DecodeStream(second.get());
      const auto &block = diarizer.GetResult(stream.get());
      EXPECT_EQ(block.start_frame, frame);
      EXPECT_FLOAT_EQ(block.frame_shift, 0.01f);
      EXPECT_EQ(block.speaker_activity,
                diarizer.GetResult(second.get()).speaker_activity);
      EXPECT_EQ(block.speaker_activity,
                diarizer.GetResult(stream.get()).speaker_activity);
      EXPECT_EQ(block.num_speaker_slots, kSpeakers);
      frame += block.NumFrames();
      EXPECT_FALSE(diarizer.IsReady(stream.get()));
      if (index == 0) {
        EXPECT_EQ(frame, step);
        stream->AcceptWaveform(rate, audio.data() + window, count - window);
      } else if (index == 1) {
        EXPECT_EQ(frame, 2 * step);
        stream->InputFinished();
        stream->InputFinished();
      } else {
        ASSERT_FALSE(block.speaker_activity.empty());
        EXPECT_EQ(block.speaker_activity.back(), 0);
      }
    }
    EXPECT_EQ(frame, (count + kHop - 1) / kHop);
    EXPECT_FALSE(diarizer.IsReady(second.get()));
    EXPECT_THROW(stream->AcceptWaveform(rate, audio.data(), 1),
                 std::invalid_argument);
    diarizer.Reset(stream.get());
    EXPECT_EQ(diarizer.GetResult(stream.get()).start_frame, 0);
    EXPECT_TRUE(diarizer.GetResult(stream.get()).speaker_activity.empty());
    EXPECT_FALSE(diarizer.IsReady(stream.get()));
  }
}

TEST(NemotronDiarization, PreemphasisUsesRealLookbackBeforePadding) {
  std::vector<float> audio(321, 0.5f);
  audio[63] = 1;
  auto first = PrepareWindow(audio.data(), audio.size(), 0, 3);
  auto next = PrepareWindow(audio.data(), audio.size(), 2, 1);
  ASSERT_EQ(first.size(), 832u);
  ASSERT_EQ(next.size(), 512u);
  EXPECT_EQ(first[255], 0);
  EXPECT_EQ(first[256], 0.5f);
  EXPECT_FLOAT_EQ(next[0], 0.5f - 0.97f);
  EXPECT_TRUE(std::equal(next.begin(), next.end(), first.begin() + 320));
  EXPECT_EQ(next[257], 0);
}

TEST(NemotronDiarization, OverlapAndSparseSlotsAcrossChunks) {
  constexpr uint8_t kFirst = 1u << 1;
  constexpr uint8_t kSecond = 1u << 7;
  Segments segments;
  segments.Accept({kFirst, kFirst | kSecond});
  segments.Accept({kFirst | kSecond, kSecond});
  auto result = segments.Finish(560, 0, 0);
  ASSERT_EQ(result.NumSpeakers(), 2);
  auto speakers = result.SortBySpeaker();
  ASSERT_EQ(speakers[0].size(), 1u);
  ASSERT_EQ(speakers[1].size(), 1u);
  EXPECT_FLOAT_EQ(speakers[0][0].Start(), 0);
  EXPECT_FLOAT_EQ(speakers[0][0].End(), 0.03f);
  EXPECT_FLOAT_EQ(speakers[1][0].Start(), 0.01f);
  EXPECT_FLOAT_EQ(speakers[1][0].End(), 0.035f);
}

TEST(NemotronDiarization, ActivityMaskUsesModelThreshold) {
  std::vector<float> logits(kSpeakers, 0);
  logits[0] = -0.1f;
  logits[1] = 0.1f;
  logits[2] = 0.9f;
  EXPECT_EQ(ActivityMask(logits.data()), (uint8_t{1} << 1) | (uint8_t{1} << 2));
  EXPECT_EQ(ActivityMask(logits.data(), 0.2f), uint8_t{1} << 2);
}

TEST(NemotronDiarization, MergeBeforeFiltering) {
  Segments segments;
  segments.Accept({1, 0, 1});
  EXPECT_EQ(segments.Finish(480, 0.03f, 0.02f).NumSegments(), 1);
  EXPECT_EQ(segments.Finish(480, 0.03f, 0.01f).NumSegments(), 0);
  EXPECT_EQ(segments.Finish(480, 0, 0).NumSegments(), 2);
}

TEST(NemotronDiarization, SilenceAndStableTies) {
  std::vector<Probabilities> probs(300);
  auto selected = SelectFrames(probs);
  ASSERT_EQ(selected.size(), static_cast<size_t>(kCache));
  EXPECT_EQ(std::count(selected.begin(), selected.end(), 300), kCache);
  for (auto &row : probs) {
    row[0] = 0.9f;
  }
  selected = SelectFrames(probs);
  EXPECT_EQ(std::count(selected.begin(), selected.end(), 300), kSpeakers);
  EXPECT_EQ(selected[0], 0);
  EXPECT_EQ(selected[219], 219);
  EXPECT_EQ(selected[220], 264);
  EXPECT_EQ(selected[255], 299);
}

TEST(NemotronDiarization, FifoExcludesLookaheadAndKeepsCachedScores) {
  SpeakerCache cache(kLongProfile);
  std::vector<float> silence(kHidden, -1);
  const int32_t rows = kCache + kFifo + kChunk + kLookahead;
  std::vector<float> embeds(rows * kHidden);
  std::vector<float> logits(rows * kFactor * kSpeakers, -12);
  for (int32_t row = 0; row < rows; ++row) {
    embeds[row * kHidden] = row;
  }
  for (int32_t frame = 0; frame < kFactor; ++frame) {
    logits[frame * kSpeakers] = 12;
  }
  cache.Update(embeds.data(), logits.data(), silence.data());
  ASSERT_EQ(cache.Size(), kCache + kFifo);
  EXPECT_EQ(cache.Data()[0], 0);
  EXPECT_EQ(cache.Data()[kHidden], -1);
  EXPECT_EQ(cache.Data()[kCache * kHidden], 300);
  EXPECT_EQ(cache.Data()[(cache.Size() - 1) * kHidden], 339);
  std::fill(logits.begin(), logits.end(), -12);
  cache.Update(embeds.data(), logits.data(), silence.data());
  EXPECT_EQ(cache.Data()[0], 0);
  EXPECT_EQ(cache.Data()[kCache * kHidden], 604);
}

TEST(NemotronDiarization, SuppressOverlapOnlyWithEnoughCleanSpeech) {
  std::vector<Probabilities> probs(300);
  for (int32_t frame = 0; frame < 15; ++frame) {
    probs[frame][0] = 0.9f;
  }
  probs[20][0] = 0.9f;
  probs[20][1] = 0.9f;
  auto selected = SelectFrames(probs);
  EXPECT_EQ(std::count(selected.begin(), selected.end(), 20), 2);

  // Only speaker 0 now has enough positive scores to discard overlap.
  probs[15][0] = 0.9f;
  selected = SelectFrames(probs);
  EXPECT_EQ(std::count(selected.begin(), selected.end(), 20), 1);
  EXPECT_EQ(selected[15], 15);
  EXPECT_EQ(selected[16], 300);
  EXPECT_EQ(selected[17], 20);
}

TEST(NemotronDiarization, EmptyAndSilentRecordings) {
  Segments segments;
  EXPECT_EQ(segments.Finish(0, 0, 0).NumSegments(), 0);
  segments.Accept({0, 0, 0});
  EXPECT_EQ(segments.Finish(480, 0, 0).NumSpeakers(), 0);
}

#if SHERPA_ONNX_ENABLE_C_API
void CheckResultView(const cxx::OnlineSpeakerDiarization &api,
                     const cxx::OnlineStream &stream,
                     const cxx::OnlineSpeakerDiarizationResult &result) {
  SherpaOnnxOnlineSpeakerDiarizationResult view{};
  ASSERT_EQ(SherpaOnnxOnlineSpeakerDiarizationGetResult(api.Get(), stream.Get(),
                                                        &view),
            1);
  EXPECT_EQ(view.start_frame, result.start_frame);
  EXPECT_EQ(view.frame_shift, result.frame_shift);
  ASSERT_EQ(view.num_speaker_slots, result.num_speaker_slots);
  ASSERT_EQ(view.num_frames, result.num_frames);
  if (view.num_frames == 0) {
    EXPECT_EQ(view.speaker_activity, nullptr);
    EXPECT_TRUE(result.speaker_activity.empty());
    return;
  }
  ASSERT_NE(view.speaker_activity, nullptr);
  const size_t stride = (view.num_speaker_slots + 7) / 8;
  ASSERT_EQ(result.speaker_activity.size(), stride * view.num_frames);
  EXPECT_TRUE(std::equal(result.speaker_activity.begin(),
                         result.speaker_activity.end(), view.speaker_activity));
}

TEST(NemotronDiarization, OnlineCApiStreams) {
  EXPECT_EQ(SherpaOnnxCreateOnlineSpeakerDiarization(nullptr), nullptr);
  EXPECT_EQ(SherpaOnnxOnlineSpeakerDiarizationIsReady(nullptr, nullptr), -1);
  const char *model = std::getenv("SHERPA_ONNX_NEMOTRON_MODEL");
  const char *wave = std::getenv("SHERPA_ONNX_NEMOTRON_WAVE");
  if (!model || !wave) {
    GTEST_SKIP() << "Set Nemotron model and wave paths";
  }
  int32_t rate = 0;
  bool ok = false;
  auto audio = ReadWave(wave, &rate, &ok);
  ASSERT_TRUE(ok);
  ASSERT_GE(audio.size(), 5160u);
  SherpaOnnxOnlineSpeakerDiarizationConfig config{};
  config.model = model;
  config.chunk_size_ms = 320;
  EXPECT_EQ(SherpaOnnxCreateOnlineSpeakerDiarization(&config), nullptr);
  config.chunk_size_ms = 240;
  cxx::OnlineSpeakerDiarization api(
      SherpaOnnxCreateOnlineSpeakerDiarization(&config));
  ASSERT_NE(api.Get(), nullptr);
  ASSERT_EQ(api.GetSampleRate(), rate);
  cxx::OnlineStream stream = api.CreateStream();
  ASSERT_NE(stream.Get(), nullptr);
  EXPECT_TRUE(api.GetResult(&stream).speaker_activity.empty());
  EXPECT_THROW(api.DecodeStream(&stream), std::runtime_error);
  EXPECT_THROW(api.IsReady(nullptr), std::runtime_error);
  stream.AcceptWaveform(rate, nullptr, 1);
  const float invalid = std::numeric_limits<float>::quiet_NaN();
  SherpaOnnxOnlineStreamAcceptWaveform(stream.Get(), rate, &invalid, 1);
  stream.AcceptWaveform(8000, audio.data(), 5160);
  stream.AcceptWaveform(rate, audio.data(), 5159);
  EXPECT_FALSE(api.IsReady(&stream));
  stream.AcceptWaveform(rate, audio.data() + 5159, 1);
  ASSERT_TRUE(api.IsReady(&stream));
  api.DecodeStream(&stream);
  auto first = api.GetResult(&stream);
  CheckResultView(api, stream, first);
  EXPECT_EQ(first.start_frame, 0);
  EXPECT_EQ(first.num_frames, 24);
  EXPECT_EQ(first.num_speaker_slots, 8);
  EXPECT_EQ(first.speaker_activity.size(), 24u);
  stream.InputFinished();
  ASSERT_TRUE(api.IsReady(&stream));
  api.DecodeStream(&stream);
  auto tail = api.GetResult(&stream);
  CheckResultView(api, stream, tail);
  EXPECT_EQ(tail.start_frame, 24);
  ASSERT_EQ(tail.speaker_activity.size(), 9u);
  EXPECT_EQ(tail.speaker_activity.back(), 0);
  EXPECT_FALSE(api.IsReady(&stream));
  stream.AcceptWaveform(rate, audio.data(), 1);
  EXPECT_FALSE(api.IsReady(&stream));
  api.Reset(&stream);
  CheckResultView(api, stream, api.GetResult(&stream));
  stream.AcceptWaveform(rate, audio.data(), 5160);
  api.DecodeStream(&stream);
  EXPECT_EQ(api.GetResult(&stream).speaker_activity, first.speaker_activity);
  cxx::OnlineSpeakerDiarizationConfig other_config;
  other_config.model = model;
  auto other = cxx::OnlineSpeakerDiarization::Create(other_config);
  ASSERT_NE(other.Get(), nullptr);
  SherpaOnnxOnlineSpeakerDiarizationResult view{};
  ASSERT_EQ(SherpaOnnxOnlineSpeakerDiarizationGetResult(api.Get(), stream.Get(),
                                                        &view),
            1);
  ASSERT_NE(view.speaker_activity, nullptr);
  ASSERT_EQ(view.num_frames, first.num_frames);
  EXPECT_EQ(SherpaOnnxOnlineSpeakerDiarizationGetResult(other.Get(),
                                                        stream.Get(), &view),
            0);
  EXPECT_EQ(view.speaker_activity, nullptr);
  EXPECT_EQ(view.num_frames, 0);
  EXPECT_THROW(other.IsReady(&stream), std::runtime_error);
  EXPECT_THROW(other.Reset(&stream), std::runtime_error);
  auto other_stream = other.CreateStream();
  constexpr int32_t kDefaultWindow = 1040 * 16 + 40;
  ASSERT_GE(audio.size(), static_cast<size_t>(kDefaultWindow));
  other_stream.AcceptWaveform(rate, audio.data(), kDefaultWindow - 1);
  EXPECT_FALSE(other.IsReady(&other_stream));
  other_stream.AcceptWaveform(rate, audio.data() + kDefaultWindow - 1, 1);
  ASSERT_TRUE(other.IsReady(&other_stream));
  other.DecodeStream(&other_stream);
  auto block = other.GetResult(&other_stream);
  CheckResultView(other, other_stream, block);
  EXPECT_EQ(block.num_frames, 72);
}
#endif

}  // namespace
}  // namespace sherpa_onnx::nemotron_diarization
