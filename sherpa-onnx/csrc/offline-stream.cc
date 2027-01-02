// sherpa-onnx/csrc/offline-stream.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-stream.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kaldi-native-fbank/csrc/online-feature.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class OfflineStream::Impl {
 public:
  explicit Impl(const FeatureExtractorConfig &config,
                ContextGraphPtr context_graph)
      : config_(config), context_graph_(std::move(context_graph)) {
    if (config.use_nemo_fbank) {
      nemo_fbank_ = std::make_unique<FeatureExtractor>(config);
    } else if (config.is_mfcc) {
      mfcc_opts_.frame_opts.dither = config_.dither;
      mfcc_opts_.frame_opts.snip_edges = config_.snip_edges;
      mfcc_opts_.frame_opts.samp_freq = config_.sampling_rate;
      mfcc_opts_.frame_opts.frame_shift_ms = config_.frame_shift_ms;
      mfcc_opts_.frame_opts.frame_length_ms = config_.frame_length_ms;
      mfcc_opts_.frame_opts.remove_dc_offset = config_.remove_dc_offset;
      mfcc_opts_.frame_opts.preemph_coeff = config_.preemph_coeff;
      mfcc_opts_.frame_opts.window_type = config_.window_type;
      mfcc_opts_.frame_opts.round_to_power_of_two =
          config_.round_to_power_of_two;

      mfcc_opts_.mel_opts.num_bins = config_.feature_dim;

      mfcc_opts_.mel_opts.high_freq = config_.high_freq;
      mfcc_opts_.mel_opts.low_freq = config_.low_freq;

      mfcc_opts_.mel_opts.is_librosa = config_.is_librosa;

      mfcc_opts_.num_ceps = config_.num_ceps;
      mfcc_opts_.use_energy = config_.use_energy;

      mfcc_ = std::make_unique<knf::OnlineMfcc>(mfcc_opts_);
    } else {
      opts_.frame_opts.dither = config.dither;
      opts_.frame_opts.snip_edges = config.snip_edges;
      opts_.frame_opts.samp_freq = config.sampling_rate;
      opts_.frame_opts.frame_shift_ms = config.frame_shift_ms;
      opts_.frame_opts.frame_length_ms = config.frame_length_ms;
      opts_.frame_opts.remove_dc_offset = config.remove_dc_offset;
      opts_.frame_opts.preemph_coeff = config.preemph_coeff;
      opts_.frame_opts.window_type = config.window_type;
      opts_.frame_opts.round_to_power_of_two = config.round_to_power_of_two;

      opts_.mel_opts.num_bins = config.feature_dim;

      opts_.mel_opts.high_freq = config.high_freq;
      opts_.mel_opts.low_freq = config.low_freq;

      opts_.mel_opts.is_librosa = config.is_librosa;

      // NeMo mel preprocessing uses an additive log-zero guard,
      // log(x + FLT_EPSILON / 2) (2**-24), while knf defaults to the hard
      // floor log(max(x, FLT_EPSILON)). Select the additive guard with
      // NeMo's value so the extracted features match NeMo directly.
      if (!config_.nemo_normalize_type.empty()) {
        opts_.use_log_floor = false;
        opts_.eps = std::numeric_limits<float>::epsilon() / 2;
      }

      fbank_ = std::make_unique<knf::OnlineFbank>(opts_);
    }
  }

  explicit Impl(WhisperTag tag) {
    config_.normalize_samples = true;
    opts_.frame_opts.samp_freq = 16000;
    opts_.mel_opts.num_bins = tag.dim;

    knf::WhisperFeatureOptions whisper_opts;
    whisper_opts.frame_opts = opts_.frame_opts;
    whisper_opts.dim = tag.dim;

    whisper_fbank_ = std::make_unique<knf::OnlineWhisperFbank>(whisper_opts);
    config_.sampling_rate = opts_.frame_opts.samp_freq;

    if (tag.align_to_stft_center) {
      whisper_align_to_stft_center_ = true;
      // The whisper feature computer uses a 10 ms frame shift; prepending
      // half a shift of silence moves each kaldi-placed window midpoint
      // from i * shift + shift / 2 back to i * shift, the centered-STFT
      // convention. GetFrames() drops the one extra trailing frame this
      // produces, so the frame count matches floor(num_samples / shift)
      // exactly as the reference extractor computes it.
      whisper_center_padding_ =
          static_cast<int32_t>(opts_.frame_opts.samp_freq * 0.01f) / 2;
    }
  }

  explicit Impl(CEDTag /*tag*/) : is_ced_(true) {
    // see
    // https://github.com/RicherMans/CED/blob/main/onnx_inference_with_kaldi.py

    opts_.frame_opts.frame_length_ms = 32;
    opts_.frame_opts.dither = 0;
    opts_.frame_opts.preemph_coeff = 0;
    opts_.frame_opts.remove_dc_offset = false;
    opts_.frame_opts.window_type = "hann";
    opts_.frame_opts.snip_edges = false;

    opts_.frame_opts.samp_freq = 16000;  // fixed to 16000
    opts_.mel_opts.num_bins = 64;
    opts_.mel_opts.low_freq = 0;
    opts_.mel_opts.high_freq = 8000;
    opts_.use_log_fbank = false;

    config_.sampling_rate = opts_.frame_opts.samp_freq;

    fbank_ = std::make_unique<knf::OnlineFbank>(opts_);
  }

  explicit Impl(MoonshineTag /*tag*/) : keep_samples_(true) {
    config_.sampling_rate = 16000;
  }

  explicit Impl(OmnilingualAsrTag /*tag*/) : keep_samples_(true) {
    config_.sampling_rate = 16000;
  }

  explicit Impl(SpeakerDiarizationTag tag) : keep_samples_(true) {
    config_.sampling_rate = tag.sample_rate;
  }

  explicit Impl(const FaFeatureConfig &config) {
    // Forced-alignment stream. The extractor handles the kaldi int16
    // scaling and resampling itself.
    fa_ = std::make_unique<FaFeatureExtractor>(config);
    config_.sampling_rate = config.sample_frequency;
  }

  void AcceptWaveform(int32_t sampling_rate, const float *waveform, int32_t n) {
    if (fa_) {
      fa_->AcceptWaveform(sampling_rate, waveform, n);
    } else if (config_.normalize_samples) {
      AcceptWaveformImpl(sampling_rate, waveform, n);
    } else {
      std::vector<float> buf(n);
      for (int32_t i = 0; i != n; ++i) {
        buf[i] = waveform[i] * 32768;
      }
      AcceptWaveformImpl(sampling_rate, buf.data(), n);
    }

    if (n > 0) {
      diarization_cache_.reset();
      ++waveform_revision_;
    }
  }

  void AcceptWaveformImpl(int32_t sampling_rate, const float *waveform,
                          int32_t n) {
    if (sampling_rate != config_.sampling_rate) {
      SHERPA_ONNX_LOGE(
          "Creating a resampler:\n"
          "   in_sample_rate: %d\n"
          "   output_sample_rate: %d\n",
          sampling_rate, static_cast<int32_t>(config_.sampling_rate));

      float min_freq = std::min<int32_t>(sampling_rate, config_.sampling_rate);
      float lowpass_cutoff = 0.99 * 0.5 * min_freq;

      int32_t lowpass_filter_width = 6;
      auto resampler = std::make_unique<LinearResample>(
          sampling_rate, config_.sampling_rate, lowpass_cutoff,
          lowpass_filter_width);
      std::vector<float> samples;
      resampler->Resample(waveform, n, true, &samples);

      if (keep_samples_) {
        samples_.insert(samples_.end(), samples.begin(), samples.end());
      } else if (nemo_fbank_) {
        nemo_fbank_->AcceptWaveform(config_.sampling_rate, samples.data(),
                                  samples.size());
        nemo_fbank_->InputFinished();
      } else if (fbank_) {
        fbank_->AcceptWaveform(config_.sampling_rate, samples.data(),
                               samples.size());
        fbank_->InputFinished();
      } else if (mfcc_) {
        mfcc_->AcceptWaveform(config_.sampling_rate, samples.data(),
                              samples.size());
        mfcc_->InputFinished();
      } else {
        FeedWhisper(samples.data(), samples.size());
      }

      return;
    }  // if (sampling_rate != config_.sampling_rate)

    if (keep_samples_) {
      samples_.insert(samples_.end(), waveform, waveform + n);
    } else if (nemo_fbank_) {
      nemo_fbank_->AcceptWaveform(sampling_rate, waveform, n);
      nemo_fbank_->InputFinished();
    } else if (fbank_) {
      fbank_->AcceptWaveform(sampling_rate, waveform, n);
      fbank_->InputFinished();
    } else if (mfcc_) {
      mfcc_->AcceptWaveform(sampling_rate, waveform, n);
      mfcc_->InputFinished();
    } else {
      FeedWhisper(waveform, n);
    }
  }

  void FeedWhisper(const float *samples, int32_t n) {
    if (whisper_center_padding_ > 0 && n > 0) {
      // Reflect-pad the lead-in the way torch.stft(center=True,
      // pad_mode="reflect") does: sample -i mirrors sample i (the
      // boundary sample itself is not repeated). A first chunk shorter
      // than the padding is zero-padded instead.
      int32_t pad = whisper_center_padding_;
      std::vector<float> padded(static_cast<size_t>(pad) + n);
      if (n > pad) {
        for (int32_t i = 0; i != pad; ++i) {
          padded[i] = samples[pad - i];
        }
      }
      std::copy(samples, samples + n, padded.begin() + pad);
      whisper_fbank_->AcceptWaveform(config_.sampling_rate, padded.data(),
                                     padded.size());
      whisper_center_padding_ = 0;  // pad only before the first chunk
    } else {
      whisper_fbank_->AcceptWaveform(config_.sampling_rate, samples, n);
    }
    whisper_num_samples_ += n;
    whisper_fbank_->InputFinished();
  }

  int32_t FeatureDim() const {
    if (nemo_fbank_) {
      return nemo_fbank_->FeatureDim();
    }
    if (fa_) {
      return fa_->FeatureDim();
    }
    if (keep_samples_) {
      return samples_.size();
    }

    return mfcc_ ? mfcc_opts_.num_ceps : opts_.mel_opts.num_bins;
  }

  std::vector<float> GetFrames() const {
    if (fa_) {
      return fa_->GetFrames();
    }
    if (keep_samples_) {
      return samples_;
    }

    if (nemo_fbank_) {
      int32_t n = nemo_fbank_->NumFramesReady();
      // Sample variance needs at least two frames. Too-short clips have
      // no usable normalized features.
      if (n < 2) {
        return {};
      }
      auto features = nemo_fbank_->GetBufferedFeatures(0, n, true, nullptr);
      NemoNormalizeFeatures(features.data(), n, FeatureDim());
      return features;
    }

    int32_t n = fbank_  ? fbank_->NumFramesReady()
                : mfcc_ ? mfcc_->NumFramesReady()
                        : whisper_fbank_->NumFramesReady();
    // Audio shorter than one frame (25 ms with snip_edges) has none; the
    // recognizer decides what an empty stream gives.
    if (n <= 0) {
      return {};
    }

    if (whisper_align_to_stft_center_) {
      // The half-shift lead-in padding yields extra trailing frames
      // relative to the centered-STFT frame count of
      // floor(num_samples / frame_shift); keep exactly that many.
      int32_t frame_shift =
          static_cast<int32_t>(opts_.frame_opts.samp_freq * 0.01f);
      int32_t target = static_cast<int32_t>(whisper_num_samples_ / frame_shift);
      n = std::min(n, target);
      if (n <= 0) {
        return {};
      }
    }

    int32_t feature_dim = FeatureDim();

    std::vector<float> features(n * feature_dim);

    float *p = features.data();

    for (int32_t i = 0; i != n; ++i) {
      const float *f = fbank_  ? fbank_->GetFrame(i)
                       : mfcc_ ? mfcc_->GetFrame(i)
                               : whisper_fbank_->GetFrame(i);
      std::copy(f, f + feature_dim, p);
      p += feature_dim;
    }

    NemoNormalizeFeatures(features.data(), n, feature_dim);

    if (is_ced_) {
      AmplitudeToDB(features.data(), features.size());
    }

    return features;
  }

  void SetResult(const OfflineRecognitionResult &r) { r_ = r; }

  const OfflineRecognitionResult &GetResult() const { return r_; }

  const ContextGraphPtr &GetContextGraph() const { return context_graph_; }

  void SetOption(const std::string &key, const std::string &value) {
    options_[key] = value;
  }

  bool HasOption(const std::string &key) const {
    return options_.count(key) != 0;
  }

  const std::string &GetOption(const std::string &key) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return it->second;
    }
    static const std::string kEmpty;
    return kEmpty;
  }

  int32_t GetOptionInt(const std::string &key, int32_t default_value) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return ToIntOrDefault(it->second, default_value);
    }
    return default_value;
  }

  float GetOptionFloat(const std::string &key, float default_value) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return ToFloatOrDefault(it->second, default_value);
    }
    return default_value;
  }

  std::shared_ptr<const DiarizationCache> GetDiarizationCache() const {
    return diarization_cache_;
  }

  void SetDiarizationCache(std::shared_ptr<const DiarizationCache> cache) {
    diarization_cache_ = std::move(cache);
  }

  uint64_t GetWaveformRevision() const { return waveform_revision_; }

 private:
  // see
  // https://github.com/pytorch/audio/blob/main/src/torchaudio/functional/functional.py#L359
  void AmplitudeToDB(float *p, int32_t n) const {
    float multiplier = 10;
    float top_db = 120;
    float amin = 1e-10;

    float max_x = std::numeric_limits<float>::min();

    for (int32_t i = 0; i != n; ++i) {
      float x = p[i];
      x = (x > amin) ? x : amin;
      x = log10f(x) * multiplier;

      max_x = (x > max_x) ? x : max_x;
      p[i] = x;
    }

    float d = max_x - top_db;
    for (int32_t i = 0; i != n; ++i) {
      float x = p[i];
      x = (x > d) ? x : d;
      p[i] = x;
    }
  }

  void NemoNormalizeFeatures(float *p, int32_t num_frames,
                             int32_t feature_dim) const {
    if (config_.nemo_normalize_type.empty()) {
      return;
    }

    if (config_.nemo_normalize_type != "per_feature") {
      SHERPA_ONNX_LOGE(
          "Only normalize_type=per_feature is implemented. Given: %s",
          config_.nemo_normalize_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    NemoNormalizePerFeature(p, num_frames, feature_dim,
                            config_.nemo_sample_variance);
  }

 private:
  FeatureExtractorConfig config_;
  std::unique_ptr<knf::OnlineFbank> fbank_;
  std::unique_ptr<FeatureExtractor> nemo_fbank_;
  std::unique_ptr<knf::OnlineMfcc> mfcc_;
  std::unique_ptr<knf::OnlineWhisperFbank> whisper_fbank_;
  std::unique_ptr<FaFeatureExtractor> fa_;
  knf::FbankOptions opts_;
  knf::MfccOptions mfcc_opts_;
  OfflineRecognitionResult r_;
  ContextGraphPtr context_graph_;
  bool is_ced_ = false;
  bool keep_samples_ = false;
  bool whisper_align_to_stft_center_ = false;
  int32_t whisper_center_padding_ = 0;
  int64_t whisper_num_samples_ = 0;

  // used only when keep_samples_ == true
  std::vector<float> samples_;

  std::unordered_map<std::string, std::string> options_;
  std::shared_ptr<const DiarizationCache> diarization_cache_;
  uint64_t waveform_revision_ = 0;
};

OfflineStream::OfflineStream(const FeatureExtractorConfig &config /*= {}*/,
                             ContextGraphPtr context_graph /*= nullptr*/)
    : impl_(std::make_unique<Impl>(config, std::move(context_graph))) {}

OfflineStream::OfflineStream(WhisperTag tag)
    : impl_(std::make_unique<Impl>(tag)) {}

OfflineStream::OfflineStream(CEDTag tag) : impl_(std::make_unique<Impl>(tag)) {}

OfflineStream::OfflineStream(MoonshineTag tag)
    : impl_(std::make_unique<Impl>(tag)) {}

OfflineStream::OfflineStream(OmnilingualAsrTag tag)
    : impl_(std::make_unique<Impl>(tag)) {}

OfflineStream::OfflineStream(SpeakerDiarizationTag tag)
    : impl_(std::make_unique<Impl>(tag)) {}

OfflineStream::OfflineStream(const FaFeatureConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflineStream::~OfflineStream() = default;

void OfflineStream::AcceptWaveform(int32_t sampling_rate, const float *waveform,
                                   int32_t n) const {
  impl_->AcceptWaveform(sampling_rate, waveform, n);
}

int32_t OfflineStream::FeatureDim() const { return impl_->FeatureDim(); }

std::vector<float> OfflineStream::GetFrames() const {
  return impl_->GetFrames();
}

void OfflineStream::SetResult(const OfflineRecognitionResult &r) {
  impl_->SetResult(r);
}

const ContextGraphPtr &OfflineStream::GetContextGraph() const {
  return impl_->GetContextGraph();
}

const OfflineRecognitionResult &OfflineStream::GetResult() const {
  return impl_->GetResult();
}

void OfflineStream::SetOption(const std::string &key,
                              const std::string &value) {
  impl_->SetOption(key, value);
}

bool OfflineStream::HasOption(const std::string &key) const {
  return impl_->HasOption(key);
}

const std::string &OfflineStream::GetOption(const std::string &key) const {
  return impl_->GetOption(key);
}

int32_t OfflineStream::GetOptionInt(const std::string &key,
                                    int32_t default_value) const {
  return impl_->GetOptionInt(key, default_value);
}

float OfflineStream::GetOptionFloat(const std::string &key,
                                    float default_value) const {
  return impl_->GetOptionFloat(key, default_value);
}

std::shared_ptr<const OfflineStream::DiarizationCache>
OfflineStream::GetDiarizationCache() const {
  return impl_->GetDiarizationCache();
}

void OfflineStream::SetDiarizationCache(
    std::shared_ptr<const DiarizationCache> cache) const {
  impl_->SetDiarizationCache(std::move(cache));
}

uint64_t OfflineStream::GetWaveformRevision() const {
  return impl_->GetWaveformRevision();
}

std::string OfflineRecognitionResult::AsJsonString() const {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << "{";

  os << "\"lang\""
     << ": ";
  os << QuoteJsonString(lang) << ", ";

  os << "\"lang_probs\""
     << ": ";
  os << "[";
  {
    // lang probs already filtered by top_k_langs
    std::string lp_sep = "";
    for (const auto &lp : lang_probs) {
      os << lp_sep << "{"
         << "\"lang\": " << QuoteJsonString(lp.first) << ", "
         << "\"prob\": " << std::fixed << std::setprecision(6) << lp.second
         << "}";
      lp_sep = ", ";
    }
  }
  os << "], ";

  os << "\"emotion\""
     << ": ";
  os << QuoteJsonString(emotion) << ", ";

  os << "\"event\""
     << ": ";
  os << QuoteJsonString(event) << ", ";

  os << "\"text\""
     << ": ";
  os << QuoteJsonString(text) << ", ";

  os << "\""
     << "timestamps"
     << "\""
     << ": ";
  os << "[";

  std::string sep = "";
  for (auto t : timestamps) {
    os << sep << std::fixed << std::setprecision(2) << t;
    sep = ", ";
  }
  os << "], ";

  os << "\""
     << "durations"
     << "\""
     << ": ";
  os << "[";
  sep = "";
  for (auto d : durations) {
    os << sep << std::fixed << std::setprecision(2) << d;
    sep = ", ";
  }
  os << "], ";

  os << "\""
     << "tokens"
     << "\""
     << ":";
  os << "[";

  sep = "";
  auto oldFlags = os.flags();
  for (const auto &t : tokens) {
    if (t.size() == 1 && static_cast<uint8_t>(t[0]) > 0x7f) {
      const uint8_t *p = reinterpret_cast<const uint8_t *>(t.c_str());
      os << sep << "\""
         << "<0x" << std::hex << std::uppercase << static_cast<uint32_t>(p[0])
         << ">"
         << "\"";
      os.flags(oldFlags);
    } else {
      os << sep << QuoteJsonString(t);
    }
    sep = ", ";
  }
  os << "], ";

  os << "\""
     << "ys_log_probs"
     << "\""
     << ": ";
  os << "[";
  sep = "";
  for (auto p : ys_log_probs) {
    os << sep << std::fixed << std::setprecision(6) << p;
    sep = ", ";
  }
  os << "], ";

  sep = "";

  os << "\""
     << "words"
     << "\""
     << ": ";
  os << "[";
  for (int32_t w : words) {
    os << sep << w;
    sep = ", ";
  }
  os << "]";

  // Add segment-level data if present (from Whisper timestamp token mode)
  if (!segment_timestamps.empty()) {
    os << ", ";

    os << "\"segment_timestamps\": [";
    sep = "";
    for (auto t : segment_timestamps) {
      os << sep << std::fixed << std::setprecision(2) << t;
      sep = ", ";
    }
    os << "], ";

    os << "\"segment_durations\": [";
    sep = "";
    for (auto d : segment_durations) {
      os << sep << std::fixed << std::setprecision(2) << d;
      sep = ", ";
    }
    os << "], ";

    os << "\"segment_texts\": [";
    sep = "";
    for (const auto &t : segment_texts) {
      os << sep << QuoteJsonString(t);
      sep = ", ";
    }
    os << "]";
  }

  os << "}";

  return os.str();
}
}  // namespace sherpa_onnx
