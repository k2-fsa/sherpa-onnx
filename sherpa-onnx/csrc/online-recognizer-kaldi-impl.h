// sherpa-onnx/csrc/online-recognizer-kaldi-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_ONLINE_RECOGNIZER_KALDI_IMPL_H_
#define SHERPA_ONNX_CSRC_ONLINE_RECOGNIZER_KALDI_IMPL_H_

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kaldi-decoder/csrc/decoder-wrappers.h"
#include "sherpa-onnx/csrc/endpoint.h"
#include "sherpa-onnx/csrc/kaldi-decoder.h"
#include "sherpa-onnx/csrc/kaldi-model.h"
#include "sherpa-onnx/csrc/kaldi-stream-state.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-recognizer-impl.h"
#include "sherpa-onnx/csrc/online-recognizer.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/utils.h"

namespace sherpa_onnx {

// Streaming recognizer for exported Kaldi nnet3 models. The model and
// decoding graph are shared; KaldiStreamState holds each stream's
// state and this class drives it: chunked looped-computation decoding
// (one i-vector and one AM run per chunk, silence weighting per
// chunk), endpointing and the result text.
class OnlineRecognizerKaldiImpl : public OnlineRecognizerImpl {
 public:
  explicit OnlineRecognizerKaldiImpl(const OnlineRecognizerConfig &config)
      : OnlineRecognizerImpl(config),
        config_(config),
        model_(std::make_unique<KaldiModel>(config.model_config)),
        decoder_(config.model_config.kaldi.model_dir),
        endpoint_(config.endpoint_config) {
    if (decoder_.NumPdfs() != model_->Meta().num_pdfs) {
      SHERPA_ONNX_LOGE(
          "am/transition_model.mdl has %d pdfs, but the acoustic model "
          "outputs num_pdfs=%d",
          decoder_.NumPdfs(), model_->Meta().num_pdfs);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  std::unique_ptr<OnlineStream> CreateStream() const override {
    auto s = std::make_unique<OnlineStream>(model_->Meta().feat);
    s->SetKaldiStreamState(std::make_shared<KaldiStreamState>());
    return s;
  }

  bool IsReady(OnlineStream *s) const override {
    KaldiStreamState *state = s->GetKaldiStreamState().get();
    if (state->finalized) {
      return false;
    }
    StartState(state, s);
    int32_t n_ready = s->NumFramesReady();
    bool flushed = s->IsLastFrame(n_ready - 1);
    return flushed ||
           state->num_rows_decoded <
               DecodableRowsReady(n_ready, false, state->chunk_size,
                                  state->right_context, state->factor);
  }

  void DecodeStreams(OnlineStream **ss, int32_t n) const override {
    for (int32_t i = 0; i != n; ++i) {
      DecodeOne(ss[i]);
    }
  }

  OnlineRecognizerResult GetResult(OnlineStream *s) const override {
    OnlineRecognizerResult r;
    r.segment = s->GetCurrentSegment();
    r.start_time = s->GetNumFramesSinceStart() *
                   model_->Meta().feat.frame_shift_ms / 1000.0f;
    KaldiStreamState *state = s->GetKaldiStreamState().get();
    std::vector<KaldiDecoder::WordSpan> spans;
    r.text = GetText(state, &spans);
    // One token per word, with its start and duration in seconds.  As for
    // the other models, starts are relative to the segment: add
    // r.start_time for the time from the start of the stream.  Left empty
    // if the model has no graph/phones/word_boundary.int.
    float row_seconds =
        state->factor * model_->Meta().feat.frame_shift_ms / 1000.0f;
    for (const auto &span : spans) {
      r.tokens.push_back(span.word);
      r.timestamps.push_back(span.first_row * row_seconds);
      r.durations.push_back((span.end_row - span.first_row) * row_seconds);
    }
    // Per-stream option "remove_cjk_space": use 1 or 0. 0 disables
    // removing spaces between CJK characters; default is enabled.
    if (s->GetOptionInt("remove_cjk_space", 1) != 0) {
      r.text = RemoveSpaceBetweenCjk(r.text);
    }
    r.text = ApplyInverseTextNormalization(std::move(r.text));
    r.text = ApplyHomophoneReplacer(std::move(r.text));
    return r;
  }

  bool IsEndpoint(OnlineStream *s) const override {
    if (!config_.enable_endpoint) {
      return false;
    }
    KaldiStreamState *state = s->GetKaldiStreamState().get();

    float frame_shift_in_seconds = model_->Meta().feat.frame_shift_ms / 1000;

    return endpoint_.IsEndpoint(state->num_rows_decoded * state->factor,
                                TrailingSilenceFrames(state),
                                frame_shift_in_seconds);
  }

  void Reset(OnlineStream *s) const override {
    if (!GetText(s->GetKaldiStreamState().get()).empty()) {
      s->GetCurrentSegment() += 1;
    }
    *s->GetKaldiStreamState() = KaldiStreamState();
    s->Reset();
  }

 private:
  // The per-utterance setup: resolve the options, build the engines.
  void StartState(KaldiStreamState *state, const OnlineStream *s) const {
    if (state->started) {
      return;
    }
    const KaldiModelMetaData &meta = model_->Meta();
    state->opts = ResolveKaldiDecodeOptions(s, meta);

    state->feat_dim = s->FeatureDim();
    state->factor = meta.frame_subsampling_factor;
    state->pad_left = meta.NumLeftPadFrames();
    state->right_context = meta.right_context;
    int32_t frames_per_chunk =
        s->GetOptionInt("frames_per_chunk", meta.frames_per_chunk);
    state->chunk_size =
        GetChunkSize(frames_per_chunk, meta.modulus, state->factor);

    state->ivector = std::make_unique<khg::OnlineIvectorFeature>(
        model_->IvectorConfig(), model_->Extractor(), model_->Ubm());

    // vosk's Recognizer::UpdateSilenceWeights weight
    khg::OnlineSilenceWeightingConfig silence_config;
    silence_config.silence_phones_str = meta.silence_phones;
    silence_config.silence_weight = 1e-3f;
    state->silence = std::make_unique<khg::OnlineSilenceWeighting>(
        decoder_.KhgTransModel(), silence_config, state->factor);
    std::vector<int32_t> silence_phones;
    if (!meta.silence_phones.empty() &&
        !SplitStringToIntegers(meta.silence_phones, ":,", false,
                               &silence_phones)) {
      throw std::invalid_argument("Invalid endpoint.silence-phones");
    }
    state->silence_phones = std::unordered_set<int32_t>(silence_phones.begin(),
                                                        silence_phones.end());

    kaldi_decoder::LatticeFasterDecoderConfig cfg;
    cfg.beam = state->opts.beam;
    cfg.max_active = state->opts.max_active;
    cfg.min_active = state->opts.min_active;
    cfg.lattice_beam = state->opts.lattice_beam;
    state->decoder =
        std::make_unique<kaldi_decoder::LatticeFasterOnlineDecoder>(
            decoder_.Graph(), cfg);
    decoder_.WithGraphLock([&] { state->decoder->InitDecoding(); });
    state->decodable =
        std::make_unique<kaldi_decoder::DecodableMatrixMappedOffset>(
            decoder_.TransModel());

    if (model_->HasStates()) {
      std::array<int64_t, 3> state_shape = {1, meta.state_rows, meta.state_dim};
      state->am_state = Ort::Value::CreateTensor<float>(
          model_->Allocator(), state_shape.data(), state_shape.size());
      std::fill_n(state->am_state.GetTensorMutableData<float>(),
                  state->am_state.GetTensorTypeAndShapeInfo().GetElementCount(),
                  0.0f);
    }

    state->started = true;
  }

  void DecodeOne(OnlineStream *s) const {
    KaldiStreamState *state = s->GetKaldiStreamState().get();
    if (state->finalized) {
      return;
    }
    StartState(state, s);

    int32_t n_ready = s->NumFramesReady();
    bool flushed = s->IsLastFrame(n_ready - 1);
    int32_t target_rows =
        DecodableRowsReady(n_ready, flushed, state->chunk_size,
                           state->right_context, state->factor);

    // Process one chunk per call so callers can check endpointing between
    // chunks even when the stream already has a large amount of audio queued.
    if (state->num_rows_decoded < target_rows) {
      ComputeChunk(state, s, n_ready, target_rows, flushed);
    }
    s->GetNumProcessedFrames() =
        std::min(state->num_rows_decoded * state->factor, n_ready);

    if (flushed && state->num_rows_decoded >= target_rows &&
        !state->finalized) {
      state->decodable->InputIsFinished();
      decoder_.WithGraphLock([&] { state->decoder->FinalizeDecoding(); });
      state->finalized = true;
    }
  }

  void UpdateSilenceWeights(KaldiStreamState *state) const {
    if (!state->silence->Active() || state->ivector->NumFramesReady() == 0) {
      return;
    }
    decoder_.WithGraphLock([&] {
      state->silence->ComputeCurrentTraceback(
          kaldi_decoder::GetBestPathTransitionIds(*state->decoder,
                                                  /*use_final_probs=*/false));
    });
    std::vector<std::pair<int32_t, float>> delta_weights;
    state->silence->GetDeltaWeights(state->ivector->NumFramesReady(), 0,
                                    &delta_weights);
    state->ivector->UpdateFrameWeights(delta_weights);
  }

  void ComputeChunk(KaldiStreamState *state, const OnlineStream *s,
                    int32_t n_ready, int32_t target_rows,
                    bool input_finished) const {
    int32_t start = state->num_chunks * state->chunk_size - state->pad_left;
    int32_t end =
        (state->num_chunks + 1) * state->chunk_size + state->right_context;
    int32_t first = std::max(start, 0);
    int32_t last = std::min(end, n_ready);
    std::vector<float> core = s->GetFrames(first, last - first);

    if (last > state->num_iv_fed) {
      state->ivector->AcceptFeatures(Eigen::Map<const khg::FloatMatrix>(
          core.data() + (state->num_iv_fed - first) * state->feat_dim,
          last - state->num_iv_fed, state->feat_dim));
      state->num_iv_fed = last;
    }
    if (input_finished && last == n_ready && !state->ivector_finished) {
      state->ivector->InputFinished();
      state->ivector_finished = true;
    }
    UpdateSilenceWeights(state);

    // Sample an estimate at this chunk's window completion. The history below
    // preserves estimates assigned to earlier rounded times, as in Kaldi's
    // looped computation, rather than replacing the entire overlapping window.
    khg::FloatVector ivector = khg::FloatVector::Zero(state->ivector->Dim());
    int32_t num_ivector_frames_ready = state->ivector->NumFramesReady();
    if (num_ivector_frames_ready > 0) {
      state->ivector->GetFrame(num_ivector_frames_ready - 1, &ivector);
    }
    khg::FloatMatrix feats = PadFeatures(core, last - first, state->feat_dim,
                                         first - start, end - last);
    khg::FloatMatrix ivectors = state->ivector_history.GetWindow(
        ivector, state->chunk_size, state->right_context, start, feats.rows());

    Ort::Value log_probs = RunAm(state, feats, ivectors);

    // crop the chunk's rows: [pad_left/factor, +chunk_size/factor)
    int32_t first_row = state->pad_left / state->factor;
    int32_t n_rows = state->chunk_size / state->factor;
    n_rows = std::min(n_rows, target_rows - state->num_rows_decoded);

    std::vector<int64_t> output_shape =
        log_probs.GetTensorTypeAndShapeInfo().GetShape();
    if (output_shape.size() != 3 || output_shape[0] != 1 ||
        output_shape[1] < first_row + n_rows ||
        output_shape[2] != model_->Meta().num_pdfs) {
      throw std::runtime_error(
          "Unexpected log_probs shape from the acoustic model");
    }

    const float *p = log_probs.GetTensorData<float>();
    khg::FloatMatrix rows = Eigen::Map<const khg::FloatMatrix>(
        p + first_row * model_->Meta().num_pdfs, n_rows,
        model_->Meta().num_pdfs);
    if (state->opts.acoustic_scale != 1.0f) {
      rows *= state->opts.acoustic_scale;
    }

    int32_t discard = std::max(0, state->decoder->NumFramesDecoded() -
                                      state->decodable->FirstAvailableFrame());
    state->decodable->AcceptLoglikes(&rows, discard);
    state->num_rows_decoded += n_rows;
    decoder_.WithGraphLock(
        [&] { state->decoder->AdvanceDecoding(state->decodable.get()); });
    ++state->num_chunks;
  }

  Ort::Value RunAm(KaldiStreamState *state, khg::FloatMatrix &feats,
                   khg::FloatMatrix &ivector) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> fshape = {1, feats.rows(), feats.cols()};
    std::array<int64_t, 3> ishape = {1, ivector.rows(), ivector.cols()};
    Ort::Value f = Ort::Value::CreateTensor(
        memory_info, feats.data(), feats.size(), fshape.data(), fshape.size());
    Ort::Value iv =
        Ort::Value::CreateTensor(memory_info, ivector.data(), ivector.size(),
                                 ishape.data(), ishape.size());

    if (!model_->HasStates()) {
      return model_->Run(std::move(f), std::move(iv));
    }
    auto out =
        model_->Run(std::move(f), std::move(iv), std::move(state->am_state));
    state->am_state = std::move(out.second);
    return std::move(out.first);
  }

  int32_t TrailingSilenceFrames(const KaldiStreamState *state) const {
    if (!state->decoder || state->silence_phones.empty() ||
        state->decoder->NumFramesDecoded() == 0) {
      return 0;
    }
    std::vector<int32_t> transition_ids;
    decoder_.WithGraphLock([&] {
      transition_ids = kaldi_decoder::GetBestPathTransitionIds(
          *state->decoder, /*use_final_probs=*/state->finalized);
    });
    int32_t trailing = 0;
    for (auto transition = transition_ids.rbegin();
         transition != transition_ids.rend(); ++transition) {
      if (state->silence_phones.count(
              decoder_.KhgTransModel().TransitionIdToPhone(*transition)) == 0) {
        break;
      }
      ++trailing;
    }
    return trailing * state->factor;
  }

  // The 1-best text; with `spans`, also where each of its words lies
  // (see KaldiDecoder::WordSpans()).
  std::string GetText(const KaldiStreamState *state,
                      std::vector<KaldiDecoder::WordSpan> *spans =
                          nullptr) const {
    if (spans) {
      spans->clear();
    }
    if (!state->started || state->decoder->NumFramesDecoded() == 0) {
      return "";
    }
    std::vector<int32_t> alignment;
    std::vector<int32_t> words;
    bool ok = decoder_.WithGraphLock([&]() -> bool {
      fst::Lattice lat;
      if (state->finalized) {
        return state->decoder->GetRawLattice(&lat, true) &&
               kaldi_decoder::LatticeBestPath(lat, state->opts.graph_scale,
                                              1.0f, &alignment, &words,
                                              nullptr);
      }
      return state->decoder->GetBestPath(&lat, false) &&
             kaldi_decoder::LatticeBestPath(lat, 1.0f, 1.0f, &alignment, &words,
                                            nullptr);
    });
    if (!ok) {
      return "";
    }
    if (spans) {
      decoder_.WordSpans(alignment, words, spans);
    }
    return decoder_.WordsToText(words);
  }

  OnlineRecognizerConfig config_;

  // shared, read-only at decode time; held by pointer so the
  // non-const Run() stays callable from the const methods
  std::unique_ptr<KaldiModel> model_;
  KaldiDecoder decoder_;
  Endpoint endpoint_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ONLINE_RECOGNIZER_KALDI_IMPL_H_
