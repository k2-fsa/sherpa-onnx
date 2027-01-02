// sherpa-onnx/csrc/offline-speaker-diarization-pyannote-impl.h
//
// Copyright (c)  2024  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_SPEAKER_DIARIZATION_PYANNOTE_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_SPEAKER_DIARIZATION_PYANNOTE_IMPL_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "sherpa-onnx/csrc/fast-clustering.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-speaker-diarization-impl.h"
#include "sherpa-onnx/csrc/offline-speaker-segmentation-pyannote-model.h"
#include "sherpa-onnx/csrc/speaker-embedding-extractor.h"
#include "sherpa-onnx/csrc/timer.h"

namespace sherpa_onnx {

namespace {  // NOLINT

// copied from https://github.com/k2-fsa/k2/blob/master/k2/csrc/host/util.h#L41
template <class T>
inline void hash_combine(std::size_t *seed, const T &v) {  // NOLINT
  std::hash<T> hasher;
  *seed ^= hasher(v) + 0x9e3779b9 + ((*seed) << 6) + ((*seed) >> 2);  // NOLINT
}

// copied from https://github.com/k2-fsa/k2/blob/master/k2/csrc/host/util.h#L47
struct PairHash {
  template <class T1, class T2>
  std::size_t operator()(const std::pair<T1, T2> &pair) const {
    std::size_t result = 0;
    hash_combine(&result, pair.first);
    hash_combine(&result, pair.second);
    return result;
  }
};
}  // namespace

using Matrix2D = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                               Eigen::RowMajor>;  // NOLINT

using Matrix2DInt32 = Eigen::Matrix<int32_t, Eigen::Dynamic, Eigen::Dynamic,
                                    Eigen::RowMajor>;  // NOLINT

using FloatRowVector = Eigen::Matrix<float, 1, Eigen::Dynamic>;
using Int32RowVector = Eigen::Matrix<int32_t, 1, Eigen::Dynamic>;

using Int32Pair = std::pair<int32_t, int32_t>;

// One sample interval holding that embedding's silhouette coefficient.
struct SilhouetteInterval {
  int32_t start_sample;
  int32_t end_sample;
  float silhouette;
};

class OfflineSpeakerDiarizationPyannoteImpl
    : public OfflineSpeakerDiarizationImpl {
 public:
  ~OfflineSpeakerDiarizationPyannoteImpl() override = default;

  explicit OfflineSpeakerDiarizationPyannoteImpl(
      const OfflineSpeakerDiarizationConfig &config)
      : config_(config),
        segmentation_model_(config_.segmentation),
        embedding_extractor_(config_.embedding),
        clustering_(std::make_unique<FastClustering>(config_.clustering)) {
    Init(ReadFile(config_.segmentation.pyannote.model));
  }

  template <typename Manager>
  OfflineSpeakerDiarizationPyannoteImpl(
      Manager *mgr, const OfflineSpeakerDiarizationConfig &config)
      : config_(config),
        segmentation_model_(mgr, config_.segmentation),
        embedding_extractor_(mgr, config_.embedding),
        clustering_(std::make_unique<FastClustering>(config_.clustering)) {
    Init(ReadFile(mgr, config_.segmentation.pyannote.model));
  }

  int32_t SampleRate() const override {
    const auto &meta_data = segmentation_model_.GetModelMetaData();

    return meta_data.sample_rate;
  }

  void SetConfig(const OfflineSpeakerDiarizationConfig &config) override {
    if (!config.clustering.Validate()) {
      SHERPA_ONNX_LOGE("Invalid clustering config. Skip it");
      return;
    }
    clustering_ = std::make_unique<FastClustering>(config.clustering);
    config_.clustering = config.clustering;
  }

  OfflineSpeakerDiarizationResult Process(
      const float *audio, int32_t n,
      OfflineSpeakerDiarizationProgressCallback callback = nullptr,
      void *callback_arg = nullptr) const override {
    return ProcessImpl(audio, n, DefaultOptions(), std::move(callback),
                       callback_arg);
  }

  OfflineSpeakerDiarizationResult Process(
      const OfflineStream *stream,
      OfflineSpeakerDiarizationProgressCallback callback = nullptr,
      void *callback_arg = nullptr) const override {
    Options opts = GetOptions(*stream);
    std::vector<float> samples = stream->GetFrames();
    return ProcessImpl(samples.data(), static_cast<int32_t>(samples.size()),
                       opts, std::move(callback), callback_arg);
  }

 private:
  struct Options {
    float min_active_ratio = 0;
    float min_duration_on = 0;
    float min_duration_off = 0;
    int32_t window_shift = 0;
  };

  OfflineSpeakerDiarizationResult ProcessImpl(
      const float *audio, int32_t n, const Options &opts,
      OfflineSpeakerDiarizationProgressCallback callback,
      void *callback_arg) const {
    Timer total_timer(config_.segmentation.debug);
    Timer segmentation_timer(config_.segmentation.debug);
    std::vector<Matrix2D> segmentations =
        RunSpeakerSegmentationModel(audio, n, opts.window_shift);
    // segmentations[i] is for chunk_i
    // Each matrix is of shape (num_frames, num_powerset_classes)
    if (segmentations.empty()) {
      // Timings are intentionally not logged since n can be non-positive.
      return {};
    }
    segmentation_timer.Log("OfflineSpeakerDiarization: segmentation");

    std::vector<Matrix2DInt32> labels;
    labels.reserve(segmentations.size());

    for (const auto &m : segmentations) {
      labels.push_back(ToMultiLabel(m));
    }

    segmentations.clear();

    if (labels.size() == 1) {
      if (callback && callback(1, 1, callback_arg)) {
        return {};
      }

      OfflineSpeakerDiarizationResult result =
          HandleOneChunkSpecialCase(labels[0], n, opts);

      if (config_.segmentation.debug) {
        LogTotal(static_cast<float>(total_timer.Elapsed()), n);
      }

      return result;
    }

    // labels[i] is a 0-1 matrix of shape (num_frames, num_speakers)

    // speaker count per frame
    Int32RowVector speakers_per_frame =
        ComputeSpeakersPerFrame(labels, opts.window_shift);

    if (speakers_per_frame.maxCoeff() == 0) {
      if (config_.segmentation.debug) {
        LogTotal(static_cast<float>(total_timer.Elapsed()), n);
      }
      SHERPA_ONNX_LOGE("No speakers found in the audio samples");
      return {};
    }

    auto chunk_speaker_samples_list_pair =
        GetChunkSpeakerSampleIndexes(labels, opts.window_shift);

    // The embedding model may output NaN. valid_indexes contains indexes
    // in chunk_speaker_samples_list_pair.second that don't lead to
    // NaN embeddings.
    std::vector<int32_t> valid_indexes;
    valid_indexes.reserve(chunk_speaker_samples_list_pair.second.size());

    Timer embedding_timer(config_.segmentation.debug);
    bool stopped = false;
    Matrix2D embeddings = ComputeEmbeddings(
        audio, n, chunk_speaker_samples_list_pair.second, &valid_indexes,
        std::move(callback), callback_arg, &stopped);
    embedding_timer.Log("OfflineSpeakerDiarization: embedding");

    if (stopped) {
      return {};
    }

    if (valid_indexes.size() != chunk_speaker_samples_list_pair.second.size()) {
      std::vector<Int32Pair> chunk_speaker_pair;
      std::vector<std::vector<Int32Pair>> sample_indexes;

      chunk_speaker_pair.reserve(valid_indexes.size());
      sample_indexes.reserve(valid_indexes.size());
      for (auto i : valid_indexes) {
        if (i < 0 || i >= static_cast<int32_t>(
                              chunk_speaker_samples_list_pair.first.size())) {
          SHERPA_ONNX_LOGE("valid_indexes: index %d out of range [0, %d)", i,
                           static_cast<int32_t>(
                               chunk_speaker_samples_list_pair.first.size()));
          continue;
        }
        chunk_speaker_pair.push_back(chunk_speaker_samples_list_pair.first[i]);
        sample_indexes.push_back(
            std::move(chunk_speaker_samples_list_pair.second[i]));
      }

      chunk_speaker_samples_list_pair.first = std::move(chunk_speaker_pair);
      chunk_speaker_samples_list_pair.second = std::move(sample_indexes);
    }

    Timer clustering_timer(config_.segmentation.debug);
    std::vector<float> silhouettes;
    std::vector<int32_t> cluster_labels = ClusterEmbeddings(
        &embeddings, chunk_speaker_samples_list_pair.second, n,
        opts.min_active_ratio,
        config_.clustering.compute_confidence ? &silhouettes : nullptr);
    clustering_timer.Log("OfflineSpeakerDiarization: clustering");

    if (cluster_labels.empty()) {
      if (config_.segmentation.debug) {
        LogTotal(static_cast<float>(total_timer.Elapsed()), n);
      }
      SHERPA_ONNX_LOGE("No speakers found in the audio samples");
      return {};
    }

    int32_t max_cluster_index =
        *std::max_element(cluster_labels.begin(), cluster_labels.end());

    auto chunk_speaker_to_cluster = ConvertChunkSpeakerToCluster(
        chunk_speaker_samples_list_pair.first, cluster_labels);

    auto new_labels =
        ReLabel(labels, max_cluster_index, chunk_speaker_to_cluster);

    Matrix2DInt32 speaker_count =
        ComputeSpeakerCount(new_labels, n, opts.window_shift);

    Matrix2DInt32 final_labels =
        FinalizeLabels(speaker_count, speakers_per_frame);

    // For each cluster, we keep the list of sample intervals with their
    // embedding's silhouette value. When we assign the segments, we calculate
    // the mean of the intervals's silhouettes that overlap the segment.
    std::unordered_map<int32_t, std::vector<SilhouetteInterval>>
        cluster_intervals;
    if (!silhouettes.empty() && silhouettes.size() == cluster_labels.size()) {
      cluster_intervals = BuildClusterIntervals(
          chunk_speaker_samples_list_pair.second, cluster_labels, silhouettes);
    }

    auto result = ComputeResult(final_labels, opts, cluster_intervals);

    if (config_.segmentation.debug) {
      LogTotal(static_cast<float>(total_timer.Elapsed()), n);
    }

    return result;
  }

  Options DefaultOptions() const {
    Options opts;
    opts.min_active_ratio = kMinActiveRatio;
    opts.min_duration_on = config_.min_duration_on;
    opts.min_duration_off = config_.min_duration_off;
    opts.window_shift = segmentation_model_.GetModelMetaData().window_shift;
    return opts;
  }

  // The checks are written so that NaN, which fails every comparison, is
  // rejected too
  Options GetOptions(const OfflineStream &stream) const {
    Options opts = DefaultOptions();

    if (stream.HasOption("min_active_ratio")) {
      float v =
          stream.GetOptionFloat("min_active_ratio", opts.min_active_ratio);
      if (v >= 0 && v <= 1) {
        opts.min_active_ratio = v;
      } else {
        SHERPA_ONNX_LOGE("min_active_ratio %f is not in [0, 1]. Use %.1f", v,
                         opts.min_active_ratio);
      }
    }

    if (stream.HasOption("min_duration_on")) {
      float v = stream.GetOptionFloat("min_duration_on", opts.min_duration_on);
      if (v >= 0) {
        opts.min_duration_on = v;
      } else {
        SHERPA_ONNX_LOGE("min_duration_on %f is not >= 0. Use %.3f", v,
                         opts.min_duration_on);
      }
    }

    if (stream.HasOption("min_duration_off")) {
      float v =
          stream.GetOptionFloat("min_duration_off", opts.min_duration_off);
      if (v >= 0) {
        opts.min_duration_off = v;
      } else {
        SHERPA_ONNX_LOGE("min_duration_off %f is not >= 0. Use %.3f", v,
                         opts.min_duration_off);
      }
    }

    if (stream.HasOption("window_shift_ratio")) {
      const auto &meta_data = segmentation_model_.GetModelMetaData();
      float ratio = stream.GetOptionFloat("window_shift_ratio", 0);
      if (ratio > 0 && ratio <= 1) {
        opts.window_shift =
            std::max(1, static_cast<int32_t>(static_cast<double>(ratio) *
                                             meta_data.window_size));
      } else {
        SHERPA_ONNX_LOGE("window_shift_ratio %f is not in (0, 1]. Use %.3f",
                         ratio,
                         config_.segmentation.pyannote.window_shift_ratio);
      }
    }

    return opts;
  }

  void LogTotal(float total_seconds, int32_t num_samples) const {
    float audio_duration = static_cast<float>(num_samples) / SampleRate();

#if __OHOS__
    SHERPA_ONNX_LOGE(
        "OfflineSpeakerDiarization: total %{public}.3f s, audio "
        "%{public}.3f s, RTF %{public}.3f",
        total_seconds, audio_duration, total_seconds / audio_duration);
#else
    SHERPA_ONNX_LOGE(
        "OfflineSpeakerDiarization: total %.3f s, audio %.3f s, RTF %.3f",
        total_seconds, audio_duration, total_seconds / audio_duration);
#endif
  }

  void Init(const std::vector<char> &model) {
    InitPowersetMapping();
    // Batching is bit-identical on CPU. On CUDA it changed the final
    // segments in testing, so other providers keep one window per call.
    batch_segmentation_ = config_.segmentation.provider == "cpu" &&
                          !model.empty() && !IsQuantized(model);
  }

  // Dynamically quantized models compute one quantization scale over the
  // whole input tensor, so batching windows changes their outputs (see #3853).
  // Keep those on the one-window path.
  static bool IsQuantized(const std::vector<char> &model) {
    const std::string bytes(model.begin(), model.end());
    for (const char *op :
         {"QuantizeLinear", "DequantizeLinear", "MatMulInteger", "ConvInteger",
          "MatMulNBits", "QLinear", "QGemm"}) {
      if (bytes.find(op) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  // see also
  // https://github.com/pyannote/pyannote-audio/blob/develop/pyannote/audio/utils/powerset.py#L68
  void InitPowersetMapping() {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t num_classes = meta_data.num_classes;
    int32_t powerset_max_classes = meta_data.powerset_max_classes;
    int32_t num_speakers = meta_data.num_speakers;

    powerset_mapping_ = Matrix2DInt32(num_classes, num_speakers);
    powerset_mapping_.setZero();

    int32_t k = 1;
    for (int32_t i = 1; i <= powerset_max_classes; ++i) {
      if (i == 1) {
        for (int32_t j = 0; j != num_speakers; ++j, ++k) {
          powerset_mapping_(k, j) = 1;
        }
      } else if (i == 2) {
        for (int32_t j = 0; j != num_speakers; ++j) {
          for (int32_t m = j + 1; m < num_speakers; ++m, ++k) {
            powerset_mapping_(k, j) = 1;
            powerset_mapping_(k, m) = 1;
          }
        }
      } else {
#if __OHOS__
        SHERPA_ONNX_LOGE(
            "powerset_max_classes = %{public}d is currently not supported!", i);
#else
        SHERPA_ONNX_LOGE(
            "powerset_max_classes = %d is currently not supported!", i);
#endif
        SHERPA_ONNX_EXIT(-1);
      }
    }
  }

  std::vector<Matrix2D> RunSpeakerSegmentationModel(
      const float *audio, int32_t n, int32_t window_shift) const {
    std::vector<Matrix2D> ans;

    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;

    if (n <= 0) {
#if __OHOS__
      SHERPA_ONNX_LOGE(
          "number of audio samples is %{public}d (<= 0). Please provide a "
          "positive number",
          n);
#else
      SHERPA_ONNX_LOGE(
          "number of audio samples is %d (<= 0). Please provide a positive "
          "number",
          n);
#endif
      return {};
    }

    if (n <= window_size) {
      std::vector<float> buf(window_size);
      // NOTE: buf is zero initialized by default

      std::copy(audio, audio + n, buf.data());

      Matrix2D m = ProcessChunk(buf.data());

      ans.push_back(std::move(m));

      return ans;
    }

    int32_t num_chunks = (n - window_size) / window_shift + 1;
    bool has_last_chunk = ((n - window_size) % window_shift) > 0;

    ans.reserve(num_chunks + has_last_chunk);

    if (batch_segmentation_) {
      constexpr int32_t batch_size = 16;
      std::vector<float> buf(batch_size * window_size);
      auto memory_info =
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      // Set to false if the model rejects a batch, e.g. an export with a
      // fixed batch size of 1. The rest of the windows then run one by one.
      bool batched = true;
      for (int32_t i = 0; i < num_chunks; i += batch_size) {
        int32_t count = std::min(batch_size, num_chunks - i);
        if (count == 1 || !batched) {
          for (int32_t j = 0; j < count; ++j) {
            ans.push_back(ProcessChunk(audio + (i + j) * window_shift));
          }
          continue;
        }
        for (int32_t j = 0; j < count; ++j) {
          float *dst = buf.data() + j * window_size;
          const float *src = audio + (i + j) * window_shift;
          std::copy(src, src + window_size, dst);
        }

        std::array<int64_t, 3> shape = {count, 1, window_size};
        Ort::Value x = Ort::Value::CreateTensor(
            memory_info, buf.data(), count * window_size, shape.data(),
            shape.size());
        Ort::Value out{nullptr};
        try {
          out = segmentation_model_.Forward(std::move(x));
        } catch (const Ort::Exception &e) {
          SHERPA_ONNX_LOGE("Batched segmentation failed (%s). Running one "
                           "window at a time.", e.what());
        }
        auto out_shape = out ? out.GetTensorTypeAndShapeInfo().GetShape()
                             : std::vector<int64_t>{};
        if (out_shape.size() != 3 || out_shape[0] != count) {
          batched = false;
          i -= batch_size;  // redo this batch one window at a time
          continue;
        }
        int64_t output_size = out_shape[1] * out_shape[2];
        const float *data = out.GetTensorData<float>();
        for (int32_t j = 0; j < count; ++j) {
          Matrix2D m(out_shape[1], out_shape[2]);
          std::copy(data + j * output_size, data + (j + 1) * output_size,
                    &m(0, 0));
          ans.push_back(std::move(m));
        }
      }
      if (has_last_chunk) {
        std::vector<float> tail(window_size);
        const float *p = audio + num_chunks * window_shift;
        std::copy(p, audio + n, tail.data());
        ans.push_back(ProcessChunk(tail.data()));
      }
    } else {
      const float *p = audio;
      for (int32_t i = 0; i != num_chunks; ++i, p += window_shift) {
        ans.push_back(ProcessChunk(p));
      }
      if (has_last_chunk) {
        std::vector<float> buf(window_size);
        std::copy(p, audio + n, buf.data());
        ans.push_back(ProcessChunk(buf.data()));
      }
    }

    return ans;
  }

  Matrix2D ProcessChunk(const float *p) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> shape = {1, 1, window_size};

    Ort::Value x =
        Ort::Value::CreateTensor(memory_info, const_cast<float *>(p),
                                 window_size, shape.data(), shape.size());

    Ort::Value out = segmentation_model_.Forward(std::move(x));
    std::vector<int64_t> out_shape = out.GetTensorTypeAndShapeInfo().GetShape();
    Matrix2D m(out_shape[1], out_shape[2]);
    std::copy(out.GetTensorData<float>(), out.GetTensorData<float>() + m.size(),
              &m(0, 0));
    return m;
  }

  Matrix2DInt32 ToMultiLabel(const Matrix2D &m) const {
    int32_t num_rows = m.rows();
    Matrix2DInt32 ans(num_rows, powerset_mapping_.cols());

    std::ptrdiff_t col_id = 0;

    for (int32_t i = 0; i != num_rows; ++i) {
      m.row(i).maxCoeff(&col_id);
      ans.row(i) = powerset_mapping_.row(col_id);
    }

    return ans;
  }

  // See also
  // https://github.com/pyannote/pyannote-audio/blob/develop/pyannote/audio/pipelines/utils/diarization.py#L122
  Int32RowVector ComputeSpeakersPerFrame(
      const std::vector<Matrix2DInt32> &labels, int32_t window_shift) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;
    int32_t receptive_field_shift = meta_data.receptive_field_shift;

    int32_t num_chunks = labels.size();

    int32_t num_frames = (window_size + (num_chunks - 1) * window_shift) /
                             receptive_field_shift +
                         1;

    FloatRowVector count(num_frames);
    FloatRowVector weight(num_frames);
    count.setZero();
    weight.setZero();

    for (int32_t i = 0; i != num_chunks; ++i) {
      int32_t start = static_cast<int32_t>(std::lround(
          static_cast<float>(i) * window_shift / receptive_field_shift));

      auto seq = Eigen::seqN(start, labels[i].rows());

      count(seq).array() += labels[i].rowwise().sum().array().cast<float>();

      weight(seq).array() += 1;
    }

    return ((count.array() / (weight.array() + 1e-12f)) + 0.5).cast<int32_t>();
  }

  // ans.first: a list of (chunk_id, speaker_id)
  // ans.second: a list of list of (start_sample_index, end_sample_index)
  //
  // ans.first[i] corresponds to ans.second[i]
  std::pair<std::vector<Int32Pair>, std::vector<std::vector<Int32Pair>>>
  GetChunkSpeakerSampleIndexes(const std::vector<Matrix2DInt32> &labels,
                               int32_t window_shift) const {
    auto new_labels = ExcludeOverlap(labels);

    std::vector<Int32Pair> chunk_speaker_list;
    std::vector<std::vector<Int32Pair>> samples_index_list;

    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;
    int32_t receptive_field_shift = meta_data.receptive_field_shift;
    int32_t num_speakers = meta_data.num_speakers;

    int32_t chunk_index = 0;
    for (const auto &label : new_labels) {
      Matrix2DInt32 tmp = label.transpose();
      // tmp: (num_speakers, num_frames)
      int32_t num_frames = tmp.cols();

      int32_t sample_offset = chunk_index * window_shift;

      for (int32_t speaker_index = 0; speaker_index != num_speakers;
           ++speaker_index) {
        auto d = tmp.row(speaker_index);
        if (d.sum() < 10) {
          // skip segments less than 10 frames
          continue;
        }

        Int32Pair this_chunk_speaker = {chunk_index, speaker_index};
        std::vector<Int32Pair> this_speaker_samples;

        bool is_active = false;
        int32_t start_index = 0;

        for (int32_t k = 0; k != num_frames; ++k) {
          if (d[k] != 0) {
            if (!is_active) {
              is_active = true;
              start_index = k;
            }
          } else if (is_active) {
            is_active = false;

            int32_t start_samples =
                static_cast<float>(start_index) / num_frames * window_size +
                sample_offset;
            int32_t end_samples =
                static_cast<float>(k) / num_frames * window_size +
                sample_offset;

            this_speaker_samples.emplace_back(start_samples, end_samples);
          }
        }

        if (is_active) {
          int32_t start_samples =
              static_cast<float>(start_index) / num_frames * window_size +
              sample_offset;
          int32_t end_samples =
              static_cast<float>(num_frames - 1) / num_frames * window_size +
              sample_offset;
          this_speaker_samples.emplace_back(start_samples, end_samples);
        }

        chunk_speaker_list.push_back(std::move(this_chunk_speaker));
        samples_index_list.push_back(std::move(this_speaker_samples));
      }  // for (int32_t speaker_index = 0;
      chunk_index += 1;
    }  // for (const auto &label : new_labels)

    return {chunk_speaker_list, samples_index_list};
  }

  // If there are multiple speakers at a frame, then this frame is excluded.
  std::vector<Matrix2DInt32> ExcludeOverlap(
      const std::vector<Matrix2DInt32> &labels) const {
    int32_t num_chunks = labels.size();
    std::vector<Matrix2DInt32> ans;
    ans.reserve(num_chunks);

    for (const auto &label : labels) {
      Matrix2DInt32 new_label(label.rows(), label.cols());
      new_label.setZero();
      Int32RowVector v = label.rowwise().sum();

      for (int32_t i = 0; i != v.cols(); ++i) {
        if (v[i] < 2) {
          new_label.row(i) = label.row(i);
        }
      }

      ans.push_back(std::move(new_label));
    }

    return ans;
  }

  /**
   * @param sample_indexes[i] contains the sample segment start and end indexes
   *                          for the i-th (chunk, speaker) pair
   * @param stopped Set to true if the callback returns non-zero; the returned
   *                matrix is then empty.
   * @return Return a matrix of shape (sample_indexes.size(), embedding_dim)
   *         where ans.row[i] contains the embedding for the
   *         i-th (chunk, speaker) pair
   */
  Matrix2D ComputeEmbeddings(
      const float *audio, int32_t n,
      const std::vector<std::vector<Int32Pair>> &sample_indexes,
      std::vector<int32_t> *valid_indexes,
      OfflineSpeakerDiarizationProgressCallback callback, void *callback_arg,
      bool *stopped) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t sample_rate = meta_data.sample_rate;
    Matrix2D ans(sample_indexes.size(), embedding_extractor_.Dim());

    auto IsNaNWrapper = [](float f) -> bool { return std::isnan(f); };

    int32_t k = 0;
    int32_t cur_row_index = 0;
    for (const auto &v : sample_indexes) {
      auto stream = embedding_extractor_.CreateStream();
      for (const auto &p : v) {
        int32_t end = (p.second <= n) ? p.second : n;
        int32_t num_samples = end - p.first;

        if (num_samples > 0) {
          stream->AcceptWaveform(sample_rate, audio + p.first, num_samples);
        }
      }

      stream->InputFinished();

      // A speaker that the segmentation model finds only in the zero padding
      // of the last chunk passes the 10-frame filter in
      // GetChunkSpeakerSampleIndexes(), but its samples are clipped at n
      // above, so there may be too few of them for an embedding. We skip it
      // as we skip a NaN embedding.
      // See https://github.com/k2-fsa/sherpa-onnx/issues/4288
      bool is_ready = embedding_extractor_.IsReady(stream.get());
      if (!is_ready && config_.segmentation.debug) {
        SHERPA_ONNX_LOGE(
            "Skip (chunk, speaker) pair %d: too few samples for an embedding",
            k);
      }

      std::vector<float> embedding;
      if (is_ready) {
        embedding = embedding_extractor_.Compute(stream.get());
      }

      if (is_ready &&
          std::none_of(embedding.begin(), embedding.end(), IsNaNWrapper)) {
        // a valid embedding
        std::copy(embedding.begin(), embedding.end(), &ans(cur_row_index, 0));
        cur_row_index += 1;
        valid_indexes->push_back(k);
      }

      k += 1;

      if (callback && callback(k, ans.rows(), callback_arg)) {
        *stopped = true;
        return {};
      }
    }

    if (k != cur_row_index) {
      ans.conservativeResize(cur_row_index, ans.cols());
    }

    return ans;
  }

  // An embedding computed from little clean speech is not reliable, and a few
  // of them can take a whole cluster. As in pyannote, we cluster only the
  // embeddings with at least min_active_ratio of the window as clean speech,
  // and then assign each of the others to the closest cluster centroid.
  std::vector<int32_t> ClusterEmbeddings(
      Matrix2D *embeddings,
      const std::vector<std::vector<Int32Pair>> &sample_indexes, int32_t n,
      float min_active_ratio, std::vector<float> *silhouettes) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t min_samples = min_active_ratio * meta_data.window_size;
    int32_t num_rows = embeddings->rows();

    std::vector<int32_t> keep;
    for (int32_t i = 0; i != num_rows; ++i) {
      int32_t num_samples = 0;
      for (const auto &p : sample_indexes[i]) {
        num_samples += std::max(0, std::min(p.second, n) - p.first);
      }

      if (num_samples >= min_samples) {
        keep.push_back(i);
      }
    }

    int32_t num_keep = keep.size();
    if (num_keep == num_rows ||
        num_keep <= std::max(2, config_.clustering.num_clusters)) {
      return clustering_->Cluster(embeddings->data(), num_rows,
                                  embeddings->cols(), silhouettes);
    }

    embeddings->rowwise().normalize();

    Matrix2D kept(num_keep, embeddings->cols());
    for (int32_t i = 0; i != num_keep; ++i) {
      kept.row(i) = embeddings->row(keep[i]);
    }

    std::vector<float> kept_silhouettes;
    std::vector<int32_t> kept_labels =
        clustering_->Cluster(kept.data(), kept.rows(), kept.cols(),
                             silhouettes ? &kept_silhouettes : nullptr);

    int32_t num_clusters =
        *std::max_element(kept_labels.begin(), kept_labels.end()) + 1;
    Matrix2D sums = Matrix2D::Zero(num_clusters, kept.cols());
    FloatRowVector counts = FloatRowVector::Zero(num_clusters);
    for (int32_t i = 0; i != num_keep; ++i) {
      sums.row(kept_labels[i]) += kept.row(i);
      counts[kept_labels[i]] += 1;
    }

    Matrix2D similarity =
        (*embeddings) * sums.rowwise().normalized().transpose();

    std::vector<int32_t> labels(num_rows);
    for (int32_t i = 0; i != num_rows; ++i) {
      similarity.row(i).maxCoeff(&labels[i]);
    }

    if (silhouettes) {
      // Mean cosine distance from each embedding to each cluster
      Matrix2D distance =
          1 - (((*embeddings) * sums.transpose()).array().rowwise() /
               counts.array());

      silhouettes->assign(num_rows, kSilhouetteUnavailable);
      for (int32_t i = 0; num_clusters > 1 && i != num_rows; ++i) {
        float a = distance(i, labels[i]);
        distance(i, labels[i]) = std::numeric_limits<float>::infinity();
        float b = distance.row(i).minCoeff();
        float denom = std::max(a, b);
        (*silhouettes)[i] = denom > 0 ? (b - a) / denom : 0;
      }
    }

    for (int32_t i = 0; i != num_keep; ++i) {
      labels[keep[i]] = kept_labels[i];
      if (silhouettes) {
        (*silhouettes)[keep[i]] = kept_silhouettes[i];
      }
    }

    return labels;
  }

  std::unordered_map<Int32Pair, int32_t, PairHash> ConvertChunkSpeakerToCluster(
      const std::vector<Int32Pair> &chunk_speaker_pair,
      const std::vector<int32_t> &cluster_labels) const {
    std::unordered_map<Int32Pair, int32_t, PairHash> ans;

    int32_t k = 0;
    for (const auto &p : chunk_speaker_pair) {
      if (k >= static_cast<int32_t>(cluster_labels.size())) {
        SHERPA_ONNX_LOGE("cluster_labels size mismatch: k=%d, size=%d", k,
                         static_cast<int32_t>(cluster_labels.size()));
        break;
      }
      ans[p] = cluster_labels[k];
      k += 1;
    }

    return ans;
  }

  std::vector<Matrix2DInt32> ReLabel(
      const std::vector<Matrix2DInt32> &labels, int32_t max_cluster_index,
      std::unordered_map<Int32Pair, int32_t, PairHash> chunk_speaker_to_cluster)
      const {
    std::vector<Matrix2DInt32> new_labels;
    new_labels.reserve(labels.size());

    int32_t chunk_index = 0;
    for (const auto &label : labels) {
      Matrix2DInt32 new_label(label.rows(), max_cluster_index + 1);
      new_label.setZero();

      Matrix2DInt32 t = label.transpose();
      // t: (num_speakers, num_frames)

      for (int32_t speaker_index = 0; speaker_index != t.rows();
           ++speaker_index) {
        if (chunk_speaker_to_cluster.count({chunk_index, speaker_index}) == 0) {
          continue;
        }

        int32_t new_speaker_index =
            chunk_speaker_to_cluster.at({chunk_index, speaker_index});

        if (new_speaker_index < 0 || new_speaker_index >= new_label.cols()) {
          SHERPA_ONNX_LOGE(
              "ReLabel: new_speaker_index %d out of range [0, %d), skipping",
              new_speaker_index, static_cast<int32_t>(new_label.cols()));
          continue;
        }

        for (int32_t k = 0; k != t.cols(); ++k) {
          if (t(speaker_index, k) == 1) {
            new_label(k, new_speaker_index) = 1;
          }
        }
      }

      new_labels.push_back(std::move(new_label));

      chunk_index += 1;
    }

    return new_labels;
  }

  Matrix2DInt32 ComputeSpeakerCount(const std::vector<Matrix2DInt32> &labels,
                                    int32_t num_samples,
                                    int32_t window_shift) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;
    int32_t receptive_field_shift = meta_data.receptive_field_shift;

    int32_t num_chunks = labels.size();

    int32_t num_frames = (window_size + (num_chunks - 1) * window_shift) /
                             receptive_field_shift +
                         1;

    Matrix2DInt32 count(num_frames, labels[0].cols());
    count.setZero();

    for (int32_t i = 0; i != num_chunks; ++i) {
      int32_t start = static_cast<int32_t>(std::lround(
          static_cast<float>(i) * window_shift / receptive_field_shift));

      auto seq = Eigen::seqN(start, labels[i].rows());

      count(seq, Eigen::placeholders::all).array() += labels[i].array();
    }

    bool has_last_chunk = ((num_samples - window_size) % window_shift) > 0;

    if (!has_last_chunk) {
      return count;
    }

    int32_t last_frame = num_samples / receptive_field_shift;
    if (last_frame >= count.rows()) {
      last_frame = count.rows() - 1;
    }
    return count(Eigen::seqN(0, last_frame + 1), Eigen::placeholders::all);
  }

  Matrix2DInt32 FinalizeLabels(const Matrix2DInt32 &count,
                               const Int32RowVector &speakers_per_frame) const {
    int32_t num_rows = count.rows();
    int32_t num_cols = count.cols();

    Matrix2DInt32 ans(num_rows, num_cols);
    ans.setZero();

    for (int32_t i = 0; i != num_rows; ++i) {
      int32_t k = speakers_per_frame[i];
      if (k == 0) {
        continue;
      }
      auto top_k = TopkIndex(&count(i, 0), num_cols, k);

      for (int32_t m : top_k) {
        if (m >= 0 && m < num_cols) {
          ans(i, m) = 1;
        }
      }
    }

    return ans;
  }

  OfflineSpeakerDiarizationResult ComputeResult(
      const Matrix2DInt32 &final_labels, const Options &opts,
      const std::unordered_map<int32_t, std::vector<SilhouetteInterval>>
          &cluster_intervals = {}) const {
    Matrix2DInt32 final_labels_t = final_labels.transpose();
    int32_t num_speakers = final_labels_t.rows();
    int32_t num_frames = final_labels_t.cols();

    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t receptive_field_shift = meta_data.receptive_field_shift;
    int32_t receptive_field_size = meta_data.receptive_field_size;
    int32_t sample_rate = meta_data.sample_rate;

    float scale = static_cast<float>(receptive_field_shift) / sample_rate;
    float scale_offset = 0.5 * receptive_field_size / sample_rate;

    OfflineSpeakerDiarizationResult ans;

    for (int32_t speaker_index = 0; speaker_index != num_speakers;
         ++speaker_index) {
      std::vector<OfflineSpeakerDiarizationSegment> this_speaker;

      bool is_active = final_labels_t(speaker_index, 0) > 0;
      int32_t start_index = is_active ? 0 : -1;

      for (int32_t frame_index = 1; frame_index != num_frames; ++frame_index) {
        if (is_active) {
          if (final_labels_t(speaker_index, frame_index) == 0) {
            float start_time = start_index * scale + scale_offset;
            float end_time = frame_index * scale + scale_offset;

            OfflineSpeakerDiarizationSegment segment(start_time, end_time,
                                                     speaker_index);
            this_speaker.push_back(segment);

            is_active = false;
          }
        } else if (final_labels_t(speaker_index, frame_index) == 1) {
          is_active = true;
          start_index = frame_index;
        }
      }

      if (is_active) {
        float start_time = start_index * scale + scale_offset;
        float end_time = (num_frames - 1) * scale + scale_offset;

        OfflineSpeakerDiarizationSegment segment(start_time, end_time,
                                                 speaker_index);
        this_speaker.push_back(segment);
      }

      // merge segments if the gap between them is less than min_duration_off
      MergeSegments(&this_speaker, opts.min_duration_off);

      // Add the per-segment confidence (if it was at all computed).
      auto cluster_it = cluster_intervals.find(speaker_index);
      bool has_intervals = cluster_it != cluster_intervals.end();

      for (auto &seg : this_speaker) {
        if (seg.Duration() > opts.min_duration_on) {
          if (has_intervals) {
            seg.SetConfidence(
                ComputeSegmentConfidence(cluster_it->second, seg, sample_rate));
          }
          ans.Add(seg);
        }
      }
    }  // for (int32_t speaker_index = 0; speaker_index != num_speakers;

    return ans;
  }

  // Expand each embedding's (chunk, speaker) pairs into its sample
  // interval ranges with their respectives silhouette values.
  static std::unordered_map<int32_t, std::vector<SilhouetteInterval>>
  BuildClusterIntervals(
      const std::vector<std::vector<Int32Pair>> &sample_indexes,
      const std::vector<int32_t> &cluster_labels,
      const std::vector<float> &silhouettes) {
    std::unordered_map<int32_t, std::vector<SilhouetteInterval>> flattened;
    for (size_t i = 0; i < cluster_labels.size(); ++i) {
      int32_t cluster = cluster_labels[i];
      float silhouette = silhouettes[i];
      auto &bucket = flattened[cluster];
      for (const auto &interval : sample_indexes[i]) {
        bucket.push_back({interval.first, interval.second, silhouette});
      }
    }
    return flattened;
  }

  // Returns the mean silhouette of every embedding-interval (in this segment's
  // cluster) whose sample range overlaps the segment. Returns -2 (outside the
  // valid [-1, 1] range) as the unavailable sentinel when no interval
  // overlaps.
  static float ComputeSegmentConfidence(
      const std::vector<SilhouetteInterval> &cluster_bucket,
      const OfflineSpeakerDiarizationSegment &segment, int32_t sample_rate) {
    int32_t seg_start = static_cast<int32_t>(segment.Start() * sample_rate);
    int32_t seg_end = static_cast<int32_t>(segment.End() * sample_rate);

    double sum = 0.0;
    int32_t count = 0;
    for (const auto &interval : cluster_bucket) {
      if (interval.end_sample > seg_start && interval.start_sample < seg_end) {
        sum += interval.silhouette;
        count += 1;
      }
    }

    if (count == 0) {
      return kUnavailableConfidence;
    }
    return static_cast<float>(sum / count);
  }

  OfflineSpeakerDiarizationResult HandleOneChunkSpecialCase(
      const Matrix2DInt32 &final_labels, int32_t num_samples,
      const Options &opts) const {
    const auto &meta_data = segmentation_model_.GetModelMetaData();
    int32_t window_size = meta_data.window_size;
    int32_t receptive_field_shift = meta_data.receptive_field_shift;

    bool has_last_chunk = (num_samples - window_size) % opts.window_shift > 0;
    if (!has_last_chunk) {
      return ComputeResult(final_labels, opts);
    }

    int32_t num_frames = final_labels.rows();

    int32_t new_num_frames = num_samples / receptive_field_shift;

    int32_t num_frames_to_keep = std::min(new_num_frames, num_frames);

    return ComputeResult(final_labels(Eigen::seqN(0, num_frames_to_keep),
                                      Eigen::placeholders::all),
                         opts);
  }

  void MergeSegments(std::vector<OfflineSpeakerDiarizationSegment> *segments,
                     float min_duration_off) const {
    bool changed = true;
    while (changed) {
      changed = false;
      for (int32_t i = 0; i < static_cast<int32_t>(segments->size()) - 1; ++i) {
        auto s = (*segments)[i].Merge((*segments)[i + 1], min_duration_off);
        if (s) {
          (*segments)[i] = s.value();
          segments->erase(segments->begin() + i + 1);

          changed = true;
          break;
        }
      }
    }
  }

 private:
  static constexpr float kMinActiveRatio = 0.2;

  OfflineSpeakerDiarizationConfig config_;
  OfflineSpeakerSegmentationPyannoteModel segmentation_model_;
  SpeakerEmbeddingExtractor embedding_extractor_;
  std::unique_ptr<FastClustering> clustering_;
  Matrix2DInt32 powerset_mapping_;
  bool batch_segmentation_ = false;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_SPEAKER_DIARIZATION_PYANNOTE_IMPL_H_
