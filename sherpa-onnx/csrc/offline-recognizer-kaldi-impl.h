// sherpa-onnx/csrc/offline-recognizer-kaldi-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_KALDI_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_KALDI_IMPL_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "sherpa-onnx/csrc/kaldi-decoder.h"
#include "sherpa-onnx/csrc/kaldi-ivector.h"
#include "sherpa-onnx/csrc/kaldi-model.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/utils.h"

namespace sherpa_onnx {

// One-shot (non-streaming) recognizer for exported kaldi nnet3
// models.  The pipeline follows scripts/vosk/recognizer.py's
// OfflineRecognizer semantics:
//
//   rows -> whole-utterance i-vector -> ONE AM call on
//   [L'-pad + T + R-pad] (edge-replicated once at both ends) ->
//   cropped rows -> lattice decode (best path).
//
// Everything stateful is per call (thread-safe like the other
// recognizers); model_ / decoder_ are shared read-only.
class OfflineRecognizerKaldiImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerKaldiImpl(const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        model_(std::make_unique<KaldiModel>(config.model_config)),
        decoder_(config.model_config.kaldi.model_dir) {
    if (decoder_.NumPdfs() != model_->Meta().num_pdfs) {
      SHERPA_ONNX_LOGE(
          "am/transition_model.mdl has %d pdfs, but the acoustic model "
          "outputs num_pdfs=%d",
          decoder_.NumPdfs(), model_->Meta().num_pdfs);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    return std::make_unique<OfflineStream>(model_->Meta().feat);
  }

  void DecodeStreams(OfflineStream **ss, int32_t n) const override {
    for (int32_t i = 0; i != n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

  void DecodeStream(OfflineStream *s) const {
    std::vector<float> feats = s->GetFrames();  // flat [T * F]
    int32_t feat_dim = s->FeatureDim();
    int32_t T =
        feat_dim == 0 ? 0 : static_cast<int32_t>(feats.size()) / feat_dim;

    OfflineRecognitionResult result;
    if (T > 0) {
      khg::FloatVector ivector = ComputeIvector(feats, T, feat_dim);
      Ort::Value log_probs = RunAm(feats, ivector, T, feat_dim);
      std::vector<KaldiDecoder::WordSpan> spans;
      result.text = DecodeLogProbs(std::move(log_probs), T, s, &spans);
      // One token per word, with its start and duration in seconds.  Left
      // empty if the model has no graph/phones/word_boundary.int.
      const KaldiModelMetaData &meta = model_->Meta();
      float row_seconds =
          meta.frame_subsampling_factor * meta.feat.frame_shift_ms / 1000.0f;
      for (const auto &span : spans) {
        result.tokens.push_back(span.word);
        result.timestamps.push_back(span.first_row * row_seconds);
        result.durations.push_back((span.end_row - span.first_row) *
                                   row_seconds);
      }
      // Per-stream option "remove_cjk_space": use 1 or 0. 0 disables
      // removing spaces between CJK characters; default is enabled.
      if (s->GetOptionInt("remove_cjk_space", 1) != 0) {
        result.text = RemoveSpaceBetweenCjk(result.text);
      }
      result.text = ApplyInverseTextNormalization(std::move(result.text));
      result.text = ApplyHomophoneReplacer(std::move(result.text));
    }
    s->SetResult(result);
  }

 private:
  // ONE whole-utterance i-vector, repeated over the T frames
  khg::FloatVector ComputeIvector(const std::vector<float> &feats, int32_t T,
                                  int32_t feat_dim) const {
    KaldiIvectorExtractorEngine engine(model_->IvectorConfig(),
                                       model_->Extractor(), model_->Ubm());
    return engine.Compute(feats.data(), T, feat_dim);
  }

  // ONE AM call over the padded window
  Ort::Value RunAm(const std::vector<float> &feats,
                   const khg::FloatVector &ivector, int32_t T,
                   int32_t feat_dim) const {
    const KaldiModelMetaData &meta = model_->Meta();
    int32_t pad_left = meta.NumLeftPadFrames();
    int32_t pad_right = meta.right_context;
    int32_t Tp = pad_left + T + pad_right;
    int32_t S = meta.ivector_dim;

    khg::FloatMatrix fbuf =
        PadFeatures(feats, T, feat_dim, pad_left, pad_right);
    khg::FloatMatrix ibuf = PadIvector(ivector, Tp);

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> fshape = {1, Tp, feat_dim};
    std::array<int64_t, 3> ishape = {1, Tp, S};
    Ort::Value f = Ort::Value::CreateTensor(memory_info, fbuf.data(),
                                            fbuf.size(), fshape.data(),
                                            fshape.size());
    Ort::Value iv = Ort::Value::CreateTensor(memory_info, ibuf.data(),
                                             ibuf.size(), ishape.data(),
                                             ishape.size());

    if (!model_->HasStates()) {
      return model_->Run(std::move(f), std::move(iv));
    }
    std::array<int64_t, 3> sshape = {1, meta.state_rows, meta.state_dim};
    std::vector<float> sbuf(meta.state_rows * meta.state_dim, 0.0f);
    Ort::Value state = Ort::Value::CreateTensor(
        memory_info, sbuf.data(), sbuf.size(), sshape.data(), sshape.size());
    auto out = model_->Run(std::move(f), std::move(iv), std::move(state));
    return std::move(out.first);
  }

  // crop the kept rows: [pad_left/factor, +ceil(T/factor))
  std::string DecodeLogProbs(Ort::Value log_probs, int32_t T,
                             const OfflineStream *s,
                             std::vector<KaldiDecoder::WordSpan> *spans) const {
    const KaldiModelMetaData &meta = model_->Meta();
    int32_t factor = meta.frame_subsampling_factor;
    int32_t first_row = meta.NumLeftPadFrames() / factor;
    int32_t n_rows = (T + factor - 1) / factor;

    std::vector<int64_t> out_shape =
        log_probs.GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 3 || out_shape[2] != meta.num_pdfs ||
        out_shape[1] < first_row + n_rows) {
      SHERPA_ONNX_LOGE(
          "Unexpected log_probs shape from the acoustic model: expected "
          "[1, >= %d, %d] for %d input frames",
          first_row + n_rows, meta.num_pdfs,
          meta.NumLeftPadFrames() + T + meta.right_context);
      return "";
    }

    const float *rows =
        log_probs.GetTensorData<float>() + first_row * meta.num_pdfs;

    KaldiDecodeOptions opts = ResolveKaldiDecodeOptions(s, meta);
    return decoder_.Decode(rows, n_rows, meta.num_pdfs, opts, spans);
  }

  // shared, read-only at decode time; held by pointer so the
  // non-const Run() stays callable from the const DecodeStream()
  std::unique_ptr<KaldiModel> model_;
  KaldiDecoder decoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_KALDI_IMPL_H_
