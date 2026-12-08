// sherpa-onnx/csrc/kaldi-model.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-model.h"

#include <array>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kaldi-hmm-gmm/csrc/diag-gmm.h"
#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "kaldi-hmm-gmm/csrc/ivector-extractor.h"
#include "kaldi-hmm-gmm/csrc/online-ivector-extractor.h"
#include "kaldi_native_io/csrc/io-funcs.h"
#include "kaldi_native_io/csrc/kaldi-matrix.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/online-model-config.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// kaldi ParseOptions "--key=value" lines ("#" starts a comment), like
// scripts/vosk/recognizer.py:read_model_conf.  Every conf file of the
// model dir is optional: a missing file gives an empty map (the caller
// then uses the kaldi defaults).
std::unordered_map<std::string, std::string> ReadModelConf(
    const std::string &path) {
  std::unordered_map<std::string, std::string> conf;
  if (!FileExists(path)) {
    return conf;
  }
  auto is = OpenInputFile(path);
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open %s", path.c_str());
    return conf;
  }
  std::string line;
  while (std::getline(is, line)) {
    auto pos = line.find('#');
    if (pos != std::string::npos) {
      line.erase(pos);
    }
    // Trim() also drops the '\r' of files with CRLF line endings
    line = Trim(line);
    // --key=value
    if (line.rfind("--", 0) != 0) {
      continue;
    }
    auto eq = line.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    conf[Trim(line.substr(2, eq - 2))] = Trim(line.substr(eq + 1));
  }
  return conf;
}

float ConfFloat(const std::unordered_map<std::string, std::string> &conf,
                const std::string &key, float default_value) {
  auto it = conf.find(key);
  return it == conf.end() ? default_value
                          : ToFloatOrDefault(it->second, default_value);
}

int32_t ConfInt(const std::unordered_map<std::string, std::string> &conf,
                const std::string &key, int32_t default_value) {
  auto it = conf.find(key);
  return it == conf.end() ? default_value
                          : ToIntOrDefault(it->second, default_value);
}

std::string ConfString(const std::unordered_map<std::string, std::string> &conf,
                       const std::string &key,
                       const std::string &default_value) {
  auto it = conf.find(key);
  return it == conf.end() ? default_value : it->second;
}

// kaldi's ParseOptions::ToBool is case-insensitive and accepts
// true/1/t/y/yes
bool ParseBool(const std::string &value) {
  std::string v = ToLowerCase(value);
  return v == "true" || v == "1" || v == "t" || v == "y" || v == "yes";
}

bool ConfBool(const std::unordered_map<std::string, std::string> &conf,
              const std::string &key, bool default_value) {
  auto it = conf.find(key);
  return it == conf.end() ? default_value : ParseBool(it->second);
}

// Open a kaldi object file (binary or text) and consume its header.
std::ifstream OpenKaldiInput(const std::string &filename, bool *binary) {
  auto is = OpenInputFile(filename, std::ios::binary);
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open %s", filename.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  if (!kaldiio::InitKaldiInputStream(is, binary)) {
    SHERPA_ONNX_LOGE("Bad kaldi header in %s", filename.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  return is;
}

// Read a kaldi text/binary matrix into an Eigen matrix of type MatrixT
// (khg::FloatMatrix / khg::DoubleMatrix).
template <class MatrixT, class KaldiMatrixT>
MatrixT ReadKaldiMatrix(const std::string &filename) {
  bool binary = false;
  auto is = OpenKaldiInput(filename, &binary);
  KaldiMatrixT mat;
  mat.Read(is, binary);
  // kaldiio rows are padded: NumCols() <= Stride()
  return Eigen::Map<const MatrixT, Eigen::Unaligned, Eigen::OuterStride<>>(
      mat.Data(), mat.NumRows(), mat.NumCols(),
      Eigen::OuterStride<>(mat.Stride()));
}

// conf/mfcc.conf -> FeatureExtractorConfig with is_mfcc set, so that
// OfflineStream computes the features with knf::OnlineMfcc -- the SAME
// extractor the reference uses.  Mirrors the reference's mfcc_options()
// EXACTLY: only use-energy / sample-frequency / num-mel-bins / num-ceps /
// low-freq / high-freq are applied; allow-upsample / allow-downsample /
// dither are ignored (dither is always 0 for determinism); every other
// key is reported and ignored.  Every field starts at the
// knf::MfccOptions default the reference leaves untouched.
FeatureExtractorConfig ParseMfccConf(const std::string &path) {
  FeatureExtractorConfig feat;
  feat.is_mfcc = true;
  feat.dither = 0.0f;  // deterministic, like the reference
  // the reference feeds the extractor kaldi's raw-int16 scale
  // (samples * 32768); FeatureExtractor multiplies when this is false
  feat.normalize_samples = false;
  // knf::MfccOptions defaults (FeatureExtractorConfig defaults differ)
  feat.sampling_rate = 16000;
  feat.feature_dim = 23;
  feat.num_ceps = 13;
  feat.low_freq = 20.0f;
  feat.high_freq = 0.0f;  // 0 = Nyquist
  feat.use_energy = true;
  feat.snip_edges = true;

  auto conf = ReadModelConf(path);
  for (const auto &kv : conf) {
    const auto &key = kv.first;
    const auto &value = kv.second;
    if (key == "use-energy") {
      feat.use_energy = ParseBool(value);
    } else if (key == "sample-frequency") {
      // kaldi's --sample-frequency is a float option ("8000.0" is valid)
      feat.sampling_rate =
          static_cast<int32_t>(ToFloatOrDefault(value, feat.sampling_rate));
    } else if (key == "num-mel-bins") {
      feat.feature_dim = ToIntOrDefault(value, feat.feature_dim);
    } else if (key == "num-ceps") {
      feat.num_ceps = ToIntOrDefault(value, feat.num_ceps);
    } else if (key == "low-freq") {
      feat.low_freq = ToFloatOrDefault(value, feat.low_freq);
    } else if (key == "high-freq") {
      feat.high_freq = ToFloatOrDefault(value, feat.high_freq);
    } else if (key == "allow-upsample" || key == "allow-downsample" ||
               key == "dither") {
      // resampling is done by the caller; dither is always 0
    } else {
      SHERPA_ONNX_LOGE("Ignoring mfcc.conf key %s=%s", key.c_str(),
                       value.c_str());
    }
  }
  return feat;
}

}  // namespace

int32_t KaldiModelMetaData::NumLeftPadFrames() const {
  return ((left_context + frame_subsampling_factor - 1) /
          frame_subsampling_factor) *
         frame_subsampling_factor;
}

std::string KaldiModelMetaData::ToString() const {
  std::ostringstream os;
  os << "KaldiModelMetaData(sample_rate=" << sample_rate
     << ", input_dim=" << input_dim << ", ivector_dim=" << ivector_dim
     << ", num_pdfs=" << num_pdfs
     << ", frame_subsampling_factor=" << frame_subsampling_factor
     << ", left_context=" << left_context << ", right_context=" << right_context
     << ", recurrent=" << recurrent << ", state_rows=" << state_rows
     << ", state_dim=" << state_dim << ", modulus=" << modulus
     << ", beam=" << beam << ", max_active=" << max_active
     << ", min_active=" << min_active << ", lattice_beam=" << lattice_beam
     << ", acoustic_scale=" << acoustic_scale
     << ", frames_per_chunk=" << frames_per_chunk << ", decimated_zone=\""
     << decimated_zone << "\""
     << ", compute_ratio=\"" << compute_ratio << "\""
     << ", num_ceps=" << feat.num_ceps << ", num_mel_bins=" << feat.feature_dim
     << ")";
  return os.str();
}

class KaldiModel::Impl {
 public:
  template <typename ModelConfig>
  explicit Impl(const ModelConfig &config) {
    const std::string &dir = config.kaldi.model_dir;

    LoadSession(config);
    LoadModelMetadata();
    LoadModelConf(dir);
    LoadMfccConf(dir);
    LoadIvectorData(dir);

    if (config.debug) {
      SHERPA_ONNX_LOGE("%s", meta_.ToString().c_str());
      SHERPA_ONNX_LOGE("%s", meta_.feat.ToString().c_str());
    }

    CheckConsistency();
  }

  const KaldiModelMetaData &Meta() const { return meta_; }

  Ort::AllocatorWithDefaultOptions &Allocator() { return allocator_; }

  // the graph itself decides: the exported recurrent nets take the
  // extra "state" input.  CheckConsistency() cross-checks this against
  // the "recurrent" metadata at load, so both sources always agree.
  bool HasStates() const { return input_names_.size() == 3; }

  Ort::Value Run(Ort::Value feats, Ort::Value ivector) {
    if (HasStates()) {
      SHERPA_ONNX_LOGE(
          "This model is recurrent. Please call the Run() with a state.");
      SHERPA_ONNX_EXIT(-1);
    }
    // the exported contract: features/ivector [1,T,*];
    // log_probs [1, ceil(T/factor), num_pdfs]
    std::array<Ort::Value, 2> inputs = {std::move(feats), std::move(ivector)};

    auto outputs = sess_->Run(
        Ort::RunOptions{nullptr}, input_names_ptr_.data(), inputs.data(),
        inputs.size(), output_names_ptr_.data(), output_names_ptr_.size());
    return std::move(outputs[0]);
  }

  std::pair<Ort::Value, Ort::Value> Run(Ort::Value feats, Ort::Value ivector,
                                        Ort::Value state) {
    if (!HasStates()) {
      SHERPA_ONNX_LOGE(
          "This model is not recurrent. Please call the Run() without a "
          "state.");
      SHERPA_ONNX_EXIT(-1);
    }
    // the exported contract: features/ivector [1,T,*], state
    // [1, state_rows, state_dim]; log_probs [1, ceil(T/factor), num_pdfs],
    // state_out
    std::array<Ort::Value, 3> inputs = {std::move(feats), std::move(ivector),
                                        std::move(state)};

    auto outputs = sess_->Run(
        Ort::RunOptions{nullptr}, input_names_ptr_.data(), inputs.data(),
        inputs.size(), output_names_ptr_.data(), output_names_ptr_.size());
    return {std::move(outputs[0]), std::move(outputs[1])};
  }

  const khg::OnlineIvectorExtractorConfig &IvectorConfig() const {
    return ivector_config_;
  }
  const khg::IvectorExtractor &Extractor() const { return extractor_; }
  const khg::DiagGmm &Ubm() const { return ubm_; }

 private:
  // am/final.int8.onnx when present, else am/final.onnx
  template <typename ModelConfig>
  void LoadSession(const ModelConfig &config) {
    const std::string &dir = config.kaldi.model_dir;
    std::string am_path = dir + "/am/final.int8.onnx";
    if (!FileExists(am_path)) {
      am_path = dir + "/am/final.onnx";
    }
    if (config.debug) {
      SHERPA_ONNX_LOGE("Acoustic model: %s", am_path.c_str());
    }

    auto sess_opts = GetSessionOptions(config);
    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(am_path), sess_opts);

    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);
  }

  // the ONNX metadata_props of the acoustic model
  void LoadModelMetadata() {
    Ort::ModelMetadata meta_data = sess_->GetModelMetadata();
    // SHERPA_ONNX_READ_META_DATA reads a local named `allocator`
    Ort::AllocatorWithDefaultOptions &allocator = allocator_;
    SHERPA_ONNX_READ_META_DATA(meta_.sample_rate, "sample_rate");
    SHERPA_ONNX_READ_META_DATA(meta_.input_dim, "input_dim");
    SHERPA_ONNX_READ_META_DATA(meta_.ivector_dim, "ivector_dim");
    SHERPA_ONNX_READ_META_DATA(meta_.num_pdfs, "num_pdfs");
    SHERPA_ONNX_READ_META_DATA(meta_.frame_subsampling_factor,
                               "frame_subsampling_factor");
    SHERPA_ONNX_READ_META_DATA(meta_.left_context, "left_context");
    SHERPA_ONNX_READ_META_DATA(meta_.right_context, "right_context");
    SHERPA_ONNX_READ_META_DATA(meta_.recurrent, "recurrent");
    SHERPA_ONNX_READ_META_DATA(meta_.state_rows, "state_rows");
    SHERPA_ONNX_READ_META_DATA(meta_.state_dim, "state_dim");
    SHERPA_ONNX_READ_META_DATA(meta_.modulus, "modulus");
    {
      // float scalar: the int macros cannot parse floats
      auto value =
          LookupCustomModelMetaData(meta_data, "acoustic_scale", allocator);
      if (!value.empty()) {
        meta_.acoustic_scale = ToFloatOrDefault(value, meta_.acoustic_scale);
      }
      // diagnostics only
      meta_.decimated_zone =
          LookupCustomModelMetaData(meta_data, "decimated_zone", allocator);
      meta_.compute_ratio =
          LookupCustomModelMetaData(meta_data, "compute_ratio", allocator);
    }
  }

  // conf/model.conf: the decode options (kaldi defaults when unset;
  // --endpoint.silence-phones feeds the streaming silence weighting;
  // the other --endpoint.* keys are ignored -- endpointing uses the
  // OnlineRecognizerConfig rules like the other online recognizers)
  void LoadModelConf(const std::string &dir) {
    auto conf = ReadModelConf(dir + "/conf/model.conf");
    meta_.silence_phones =
        ConfString(conf, "endpoint.silence-phones", meta_.silence_phones);
    meta_.beam = ConfFloat(conf, "beam", meta_.beam);
    meta_.max_active = ConfInt(conf, "max-active", meta_.max_active);
    meta_.min_active = ConfInt(conf, "min-active", meta_.min_active);
    meta_.lattice_beam = ConfFloat(conf, "lattice-beam", meta_.lattice_beam);
    meta_.frames_per_chunk =
        ConfInt(conf, "frames-per-chunk", meta_.frames_per_chunk);
    meta_.acoustic_scale = ConfFloat(conf, "acoustic-scale", 0.1f);
    int32_t conf_factor = ConfInt(conf, "frame-subsampling-factor",
                                  meta_.frame_subsampling_factor);
    if (conf_factor != meta_.frame_subsampling_factor) {
      SHERPA_ONNX_LOGE(
          "frame_subsampling_factor: model %d != conf/model.conf %d",
          meta_.frame_subsampling_factor, conf_factor);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  // conf/mfcc.conf -> the stream feature extractor
  void LoadMfccConf(const std::string &dir) {
    meta_.feat = ParseMfccConf(dir + "/conf/mfcc.conf");
  }

  // ivector/: the shared, read-only i-vector data
  void LoadIvectorData(const std::string &dir) {
    ivector_config_.max_count = 100.0;  // vosk's prior scaling threshold
    {
      auto splice = ReadModelConf(dir + "/ivector/splice.conf");
      ivector_config_.left_context = ConfInt(splice, "left-context", 4);
      ivector_config_.right_context = ConfInt(splice, "right-context", 4);
    }
    ivector_config_.lda_mat =
        ReadKaldiMatrix<khg::FloatMatrix, kaldiio::Matrix<float>>(
            dir + "/ivector/final.mat");
    ivector_config_.global_cmvn_stats =
        ReadKaldiMatrix<khg::DoubleMatrix, kaldiio::Matrix<double>>(
            dir + "/ivector/global_cmvn.stats");
    {
      // running-CMVN options of the posterior chain (online_cmvn.conf)
      auto cmvn = ReadModelConf(dir + "/ivector/online_cmvn.conf");
      auto &o = ivector_config_.cmvn_opts;
      o.cmn_window = ConfInt(cmvn, "cmn-window", o.cmn_window);
      o.speaker_frames = ConfInt(cmvn, "speaker-frames", o.speaker_frames);
      o.global_frames = ConfInt(cmvn, "global-frames", o.global_frames);
      o.normalize_mean = ConfBool(cmvn, "norm-means", o.normalize_mean);
      o.normalize_variance = ConfBool(cmvn, "norm-vars", o.normalize_variance);
      o.skip_dims = ConfString(cmvn, "skip-dims", o.skip_dims);
    }
    {
      bool binary = false;
      auto is = OpenKaldiInput(dir + "/ivector/final.ie", &binary);
      extractor_.Read(is, binary);
    }
    {
      bool binary = false;
      auto is = OpenKaldiInput(dir + "/ivector/final.dubm", &binary);
      ubm_.Read(is, binary);
    }
  }

  // The files of a model dir must agree with each other; a mismatch
  // would otherwise read out of bounds at decode time.
  void CheckConsistency() const {
    // Run() feeds the inputs positionally in the exported order
    // features/ivector [/state]; the metadata must agree with the graph
    if (HasStates() != (meta_.recurrent != 0)) {
      SHERPA_ONNX_LOGE(
          "The acoustic model takes %d inputs (%s), but its metadata says "
          "recurrent=%d",
          static_cast<int32_t>(input_names_.size()),
          HasStates() ? "with a state" : "without a state", meta_.recurrent);
      SHERPA_ONNX_EXIT(-1);
    }
    if (meta_.feat.num_ceps != meta_.input_dim) {
      SHERPA_ONNX_LOGE(
          "conf/mfcc.conf gives %d cepstra, but the acoustic model expects "
          "input_dim=%d",
          meta_.feat.num_ceps, meta_.input_dim);
      SHERPA_ONNX_EXIT(-1);
    }
    if (extractor_.IvectorDim() != meta_.ivector_dim) {
      SHERPA_ONNX_LOGE(
          "ivector/final.ie gives i-vector dim %d, but the acoustic model "
          "expects ivector_dim=%d",
          extractor_.IvectorDim(), meta_.ivector_dim);
      SHERPA_ONNX_EXIT(-1);
    }
    const auto &cmvn = ivector_config_.global_cmvn_stats;
    if (cmvn.rows() != 2 || cmvn.cols() - 1 != meta_.input_dim) {
      SHERPA_ONNX_LOGE(
          "ivector/global_cmvn.stats has shape %dx%d, expected 2x%d (the "
          "i-vector extractor reads the same MFCC rows as the acoustic "
          "model)",
          static_cast<int32_t>(cmvn.rows()), static_cast<int32_t>(cmvn.cols()),
          meta_.input_dim + 1);
      SHERPA_ONNX_EXIT(-1);
    }
    if (meta_.feat.sampling_rate != meta_.sample_rate) {
      SHERPA_ONNX_LOGE(
          "conf/mfcc.conf gives sample frequency %d, but the acoustic model "
          "has sample_rate=%d",
          meta_.feat.sampling_rate, meta_.sample_rate);
      SHERPA_ONNX_EXIT(-1);
    }
    if (meta_.frame_subsampling_factor < 1) {
      SHERPA_ONNX_LOGE("Invalid frame_subsampling_factor %d",
                       meta_.frame_subsampling_factor);
      SHERPA_ONNX_EXIT(-1);
    }
    if (meta_.modulus <= 0 || meta_.frames_per_chunk <= 0 ||
        meta_.left_context < 0 || meta_.right_context < 0 ||
        (meta_.recurrent && (meta_.state_rows <= 0 || meta_.state_dim <= 0))) {
      throw std::invalid_argument(
          "Invalid Kaldi chunk, context or state metadata");
    }
  }

  KaldiModelMetaData meta_;
  Ort::Env env_;
  std::unique_ptr<Ort::Session> sess_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;
  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;
  khg::OnlineIvectorExtractorConfig ivector_config_;
  khg::IvectorExtractor extractor_;
  khg::DiagGmm ubm_;
};

KaldiModel::KaldiModel(const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

KaldiModel::KaldiModel(const OnlineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

KaldiModel::~KaldiModel() = default;

const KaldiModelMetaData &KaldiModel::Meta() const { return impl_->Meta(); }

bool KaldiModel::HasStates() const { return impl_->HasStates(); }

Ort::Value KaldiModel::Run(Ort::Value feats, Ort::Value ivector) {
  return impl_->Run(std::move(feats), std::move(ivector));
}

std::pair<Ort::Value, Ort::Value> KaldiModel::Run(Ort::Value feats,
                                                  Ort::Value ivector,
                                                  Ort::Value state) {
  return impl_->Run(std::move(feats), std::move(ivector), std::move(state));
}

Ort::AllocatorWithDefaultOptions &KaldiModel::Allocator() {
  return impl_->Allocator();
}

const khg::OnlineIvectorExtractorConfig &KaldiModel::IvectorConfig() const {
  return impl_->IvectorConfig();
}

const khg::IvectorExtractor &KaldiModel::Extractor() const {
  return impl_->Extractor();
}

const khg::DiagGmm &KaldiModel::Ubm() const { return impl_->Ubm(); }

}  // namespace sherpa_onnx
