// sherpa-onnx/csrc/fa-ciada-model.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/fa-ciada-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>  // NOLINT
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/fa-ciada-features.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

// Every recording has another length. With an arena, onnxruntime would keep
// memory for each of them.
static Ort::SessionOptions GetFaSessionOptions(
    const ForcedAlignerConfig &config) {
  Ort::SessionOptions opts = GetSessionOptions(config);
  opts.DisableMemPattern();
  // The three networks run one after another. Without this option, the idle
  // threads of one of them keep the cores busy while the next one runs.
  opts.AddConfigEntry("session.force_spinning_stop", "1");
  return opts;
}

class FaCiadaModel::Impl {
 public:
  explicit Impl(const ForcedAlignerConfig &config)
      : Impl(config,
             [](const std::string &filename) { return ReadFile(filename); }) {}

  template <typename Manager>
  Impl(Manager *mgr, const ForcedAlignerConfig &config)
      : Impl(config, [mgr](const std::string &filename) {
          return ReadFile(mgr, filename);
        }) {}

  FaCiadaSpeech RunSpeech(const float *samples, int32_t n) const {
    static constexpr int32_t kWindow = 10 * kCiadaSampleRate;
    static constexpr int32_t kContext = 2 * kCiadaSampleRate;

    if (n <= kWindow + 2 * kContext) {
      return RunSpeechOnce(samples, n);
    }

    // A long recording is processed in windows of 10 s, each with 2 s of
    // context on both sides, so that the memory does not grow with its length.
    int32_t num_windows = (n - kContext) / kWindow + 1;
    auto run = [this, samples, n, num_windows](int32_t i) {
      bool is_last = i + 1 == num_windows;
      int32_t left = std::max(0, i * kWindow - kContext);
      int32_t right = is_last ? n : (i + 1) * kWindow + kContext;
      return RunSpeechOnce(samples + left, right - left, is_last);
    };

    FaCiadaSpeech ans;
    ans.log_probs.reserve((n / kCiadaRowSamples + 1) * vocab_size_);
    ans.layers.reserve((n / kCiadaRowSamples + 1) * layer_dim_);
    auto append = [&](int32_t i, const FaCiadaSpeech &s) {
      int32_t first_row = i == 0 ? 0 : kContext / kCiadaRowSamples;
      int32_t last_row = i + 1 == num_windows
                             ? s.num_rows
                             : first_row + kWindow / kCiadaRowSamples;
      ans.log_probs.insert(ans.log_probs.end(),
                           s.log_probs.begin() + first_row * vocab_size_,
                           s.log_probs.begin() + last_row * vocab_size_);
      ans.layers.insert(ans.layers.end(),
                        s.layers.begin() + first_row * layer_dim_,
                        s.layers.begin() + last_row * layer_dim_);
      ans.num_rows += last_row - first_row;
    };

    // Two windows at the same time make better use of the threads than one
    auto policy = num_threads_ > 1 ? std::launch::async : std::launch::deferred;
    for (int32_t i = 0; i < num_windows; i += 2) {
      std::future<FaCiadaSpeech> next;
      if (i + 1 != num_windows) {
        next = std::async(policy, run, i + 1);
      }
      append(i, run(i));
      if (next.valid()) {
        append(i + 1, next.get());
      }
    }
    return ans;
  }

  FaCiadaScores RunScores(const std::vector<float> &mel,
                          const FaCiadaSpeech &speech,
                          const std::vector<std::string> &phones,
                          const std::vector<int32_t> &word_ids,
                          const FaCiadaBand &band) const {
    auto num_steps = static_cast<int32_t>(mel.size() / kCiadaMelDim);
    auto num_phones = static_cast<int32_t>(phones.size());
    std::vector<std::vector<float>> heard = RunListen(mel, num_steps, speech);

    // The last output of listen.onnx is the score of a pause
    FaCiadaScores ans;
    ans.num_phones = num_phones;
    ans.num_steps = num_steps;
    ans.band = band;
    ans.pause = std::move(heard.back());
    heard.pop_back();

    ans.change.resize(band.offset[num_phones]);
    ans.to_pause.resize(band.offset[num_phones + 1]);
    ans.from_pause.resize(band.offset[num_phones]);
    std::array<std::vector<float> *, 3> scores = {&ans.change, &ans.to_pause,
                                                  &ans.from_pause};

    // pairs.onnx looks at every step on its own. We give it 15 s at a time, so
    // that it does not need much memory for a long recording. Most of its work
    // is reading the descriptions, which it does once per chunk.
    constexpr int32_t kChunk = 15 * kCiadaSampleRate / kCiadaStepSamples;
    for (int32_t begin = 0; begin < num_steps; begin += kChunk) {
      int32_t n = std::min(kChunk, num_steps - begin);

      // The rows [first, last) have steps in this chunk. The scores of a phone
      // depend also on the two phones before it and on the next one.
      auto first = static_cast<int32_t>(
          std::upper_bound(band.end.begin(), band.end.end(), begin) -
          band.end.begin());
      auto last = static_cast<int32_t>(
          std::lower_bound(band.begin.begin(), band.begin.end(), begin + n) -
          band.begin.begin());
      int32_t left = std::max(first - 2, 0);
      int32_t right = std::min(last + 1, num_phones);

      // One description for each of these phones, with a pause at both ends
      std::array<int64_t, 2> phones_shape{right - left + 2, description_dim_};
      std::vector<float> descriptions(phones_shape[0] * phones_shape[1]);
      std::vector<float> is_word_start(right - left);
      float *p = descriptions.data();
      p[description_dim_ - 1] = 1;
      for (int32_t k = left; k != right; ++k) {
        p += description_dim_;
        Describe(phones[k], p);
        is_word_start[k - left] = k == 0 || word_ids[k] != word_ids[k - 1];
      }
      p += description_dim_;
      p[description_dim_ - 1] = 1;

      std::vector<std::vector<float>> parts;
      parts.reserve(heard.size());
      for (auto &h : heard) {
        parts.push_back(GetColumns(h, num_steps, begin, n));
      }
      std::vector<Ort::Value> inputs;
      for (auto &part : parts) {
        std::array<int64_t, 2> shape{static_cast<int64_t>(part.size()) / n, n};
        inputs.push_back(ToTensor(&part, shape));
      }
      std::array<int64_t, 1> start_shape{right - left};
      inputs.push_back(ToTensor(&descriptions, phones_shape));
      inputs.push_back(ToTensor(&is_word_start, start_shape));

      std::vector<Ort::Value> out = Run(pairs_, &inputs, Ort::RunOptions{});
      for (size_t i = 0; i != scores.size(); ++i) {
        const float *src = out[i].GetTensorData<float>();
        // Only to_pause has a row after the last phone
        int32_t num_rows = scores[i] == &ans.to_pause ? last : right;
        for (int32_t k = first; k < std::min(last, num_rows); ++k) {
          int32_t from = std::max(begin, band.begin[k]);
          int32_t to = std::min(begin + n, band.end[k]);
          const float *row = src + static_cast<size_t>(k - left) * n;
          std::copy(row + from - begin, row + to - begin,
                    scores[i]->data() + band.offset[k] + from - band.begin[k]);
        }
      }
    }
    return ans;
  }

  std::vector<int32_t> GetUnits(const std::string &phone) const {
    std::vector<int32_t> ans;
    for (char32_t c : Expand(phone)) {
      auto it = char2unit_.find(c);
      if (it != char2unit_.end() && IsPhone(it->second)) {
        ans.push_back(it->second);
      }
    }
    return ans;
  }

  const std::string &GetPhone(int32_t unit) const { return units_[unit]; }

  bool IsPhone(int32_t unit) const {
    // The first feature marks the blank and the special symbols. The last but
    // one marks symbols that belong to a letter, e.g., length and aspiration.
    const float *f = features_.data() + unit * feature_dim_;
    return f[0] == 0 && f[feature_dim_ - 2] == 0;
  }

  FaCiadaPhoneLength GetLength(const std::string &phone) const {
    std::u32string without_stress;
    for (char32_t c : Utf8ToUtf32(phone)) {
      if (c != U'ˈ' && c != U'ˌ') {
        without_stress += c;
      }
    }
    auto it = lengths_.find(Utf32ToUtf8(without_stress));
    if (it != lengths_.end()) {
      return it->second;
    }

    // Try it without its marks, and then only its first letter
    std::vector<int32_t> units = GetUnits(phone);
    std::string letters;
    for (int32_t u : units) {
      letters += units_[u];
    }
    it = lengths_.find(letters);
    if (it != lengths_.end()) {
      return it->second;
    }
    if (!units.empty()) {
      it = lengths_.find(units_[units[0]]);
      if (it != lengths_.end()) {
        return it->second;
      }
    }
    return other_length_;
  }

  int32_t VocabSize() const { return vocab_size_; }

 private:
  struct Network {
    std::unique_ptr<Ort::Session> sess;
    std::vector<std::string> input_names;
    std::vector<const char *> input_names_ptr;
    std::vector<std::string> output_names;
    std::vector<const char *> output_names_ptr;
  };

  template <typename Read>
  Impl(const ForcedAlignerConfig &config, const Read &read)
      : env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetFaSessionOptions(config)),
        num_threads_(config.num_threads) {
    auto load = [&](const std::string &filename, Network *net) {
      std::string path = config.model_dir + "/" + filename;
      std::vector<char> buf = read(path);
      if (buf.empty()) {
        throw std::runtime_error("ForcedAligner: missing required file: '" +
                                 path + "'");
      }
      Load(buf, net);
    };
    load("speech.onnx", &speech_);
    load("listen.onnx", &listen_);
    load("pairs.onnx", &pairs_);
    ReadMetaData(config.debug);
  }

  void Load(const std::vector<char> &buf, Network *net) {
    net->sess = std::make_unique<Ort::Session>(env_, buf.data(), buf.size(),
                                               sess_opts_);
    GetInputNames(net->sess.get(), &net->input_names, &net->input_names_ptr);
    GetOutputNames(net->sess.get(), &net->output_names, &net->output_names_ptr);
  }

  void ReadMetaData(bool debug) {
    Ort::ModelMetadata meta_data = pairs_.sess->GetModelMetadata();
    if (debug) {
      std::ostringstream os;
      PrintModelMetadata(os, meta_data);
#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s", os.str().c_str());
#endif
    }

    Ort::AllocatorWithDefaultOptions allocator;  // used in the macros below
    // The files in the Python package ciada have the same names, but there is
    // nothing in the metadata of its pairs.onnx
    std::string model_type =
        LookupCustomModelMetaData(meta_data, "model_type", allocator);
    if (model_type != "ciada") {
      throw std::runtime_error(
          "ForcedAligner: expect model_type 'ciada' in the metadata of "
          "pairs.onnx. Given: '" +
          model_type + "'. Please use scripts/ciada/export.py to make it");
    }

    SHERPA_ONNX_READ_META_DATA_VEC_STRING(units_, "units");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(features_, "unit_features");
    vocab_size_ = static_cast<int32_t>(units_.size());
    feature_dim_ = static_cast<int32_t>(features_.size()) / vocab_size_;
    if (feature_dim_ < 2 || features_.size() % units_.size() != 0) {
      throw std::runtime_error("ForcedAligner: incorrect unit_features");
    }

    for (int32_t i = 0; i != vocab_size_; ++i) {
      std::u32string s = Utf8ToUtf32(units_[i]);
      if (s.size() == 1) {
        char2unit_[s[0]] = i;
      }
    }

    std::vector<std::string> marks;
    SHERPA_ONNX_READ_META_DATA_VEC_STRING(marks, "marks");
    for (const auto &m : marks) {
      marks_ += Utf8ToUtf32(m);
    }
    description_dim_ =
        3 * feature_dim_ + static_cast<int32_t>(marks_.size()) + 3;

    // aliases[2 * i] is a character and aliases[2 * i + 1] is what it means
    std::vector<std::string> aliases;
    SHERPA_ONNX_READ_META_DATA_VEC_STRING(aliases, "aliases");
    for (size_t i = 0; i + 1 < aliases.size(); i += 2) {
      aliases_[Utf8ToUtf32(aliases[i])[0]] = Utf8ToUtf32(aliases[i + 1]);
    }

    std::vector<std::string> length_phones;
    std::vector<float> length_mean;
    std::vector<float> length_stddev;
    SHERPA_ONNX_READ_META_DATA_VEC_STRING(length_phones, "length_phones");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(length_mean, "length_mean");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(length_stddev, "length_stddev");
    if (length_mean.size() != length_phones.size() ||
        length_stddev.size() != length_phones.size()) {
      throw std::runtime_error(
          "ForcedAligner: incorrect length_mean or length_stddev");
    }
    for (size_t i = 0; i != length_phones.size(); ++i) {
      lengths_[length_phones[i]] = {length_mean[i], length_stddev[i]};
    }
    // The entry <unk> is for all phones that are not in the list
    other_length_ = lengths_["<unk>"];

    layer_dim_ = GetLastDim(speech_, 1);
    if (GetLastDim(speech_, 0) != vocab_size_ || layer_dim_ < 1) {
      throw std::runtime_error(
          "ForcedAligner: speech.onnx and pairs.onnx are not from the same "
          "model");
    }
  }

  // Returns the number of columns of an output.
  static int32_t GetLastDim(const Network &net, size_t i) {
    auto shape =
        net.sess->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
    return shape.empty() ? 0 : static_cast<int32_t>(shape.back());
  }

  // Replaces characters by what they mean, e.g., ɚ by ə˞. The letter ç may be
  // written as c and a cedilla.
  std::u32string Expand(const std::string &phone) const {
    std::u32string ans;
    for (char32_t c : Utf8ToUtf32(phone)) {
      constexpr char32_t kCedilla = 0x327;
      if (c == kCedilla && !ans.empty() && ans.back() == U'c') {
        ans.back() = U'ç';
        continue;
      }
      auto it = aliases_.find(c);
      if (it != aliases_.end()) {
        ans += it->second;
      } else {
        ans += c;
      }
    }
    return ans;
  }

  // Writes the description of a phone: the features of its first letter, of its
  // last letter, their mean over all letters, which marks it has, whether it
  // has more than one letter, whether it is unknown, and whether it is a pause.
  void Describe(const std::string &phone, float *p) const {
    std::vector<int32_t> units = GetUnits(phone);
    if (units.empty()) {
      p[description_dim_ - 2] = 1;
      return;
    }

    const float *first = features_.data() + units.front() * feature_dim_;
    const float *last = features_.data() + units.back() * feature_dim_;
    std::copy(first, first + feature_dim_, p);
    std::copy(last, last + feature_dim_, p + feature_dim_);
    for (int32_t u : units) {
      for (int32_t i = 0; i != feature_dim_; ++i) {
        p[2 * feature_dim_ + i] +=
            features_[u * feature_dim_ + i] / units.size();
      }
    }

    std::u32string s = Expand(phone);
    for (size_t i = 0; i != marks_.size(); ++i) {
      p[3 * feature_dim_ + i] = s.find(marks_[i]) != std::u32string::npos;
    }
    p[description_dim_ - 3] = units.size() > 1;
  }

  template <typename T, size_t N>
  Ort::Value ToTensor(std::vector<T> *v,
                      const std::array<int64_t, N> &shape) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(memory_info, v->data(), v->size(),
                                       shape.data(), shape.size());
  }

  template <typename T>
  static std::vector<T> ToVector(const Ort::Value &value) {
    const T *p = value.GetTensorData<T>();
    return {p, p + value.GetTensorTypeAndShapeInfo().GetElementCount()};
  }

  static std::vector<Ort::Value> Run(const Network &net,
                                     std::vector<Ort::Value> *inputs,
                                     const Ort::RunOptions &options) {
    return net.sess->Run(options, net.input_names_ptr.data(), inputs->data(),
                         inputs->size(), net.output_names_ptr.data(),
                         net.output_names_ptr.size());
  }

  // Calls run(options).
  //
  // @param release True to give back the memory of the network afterwards. The
  //                next run is a bit slower then.
  template <typename F>
  static void RunWithOptions(bool release, const F &run) {
    if (release) {
      Ort::RunOptions options;
      options.AddConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0");

      // onnxruntime has no arena on 32-bit systems, and one can turn it off. It
      // keeps no memory then, but it does not accept this option. It says so
      // before it runs anything.
      bool is_accepted = true;
      try {
        run(options);
      } catch (const Ort::Exception &) {
        is_accepted = false;
      }

      if (is_accepted) {
        return;
      }
    }

    run(Ort::RunOptions{});
  }

  FaCiadaSpeech RunSpeechOnce(const float *samples, int32_t n,
                              bool release = false) const {
    std::vector<float> features = ComputeCiadaFbank(samples, n, num_threads_);
    std::vector<int64_t> num_frames = {
        static_cast<int64_t>(features.size() / kCiadaFbankDim)};

    std::array<int64_t, 3> shape{1, num_frames[0], kCiadaFbankDim};
    std::array<int64_t, 1> length_shape{1};
    std::vector<Ort::Value> inputs;
    inputs.push_back(ToTensor(&features, shape));
    inputs.push_back(ToTensor(&num_frames, length_shape));

    std::vector<Ort::Value> out;
    RunWithOptions(release, [&](const Ort::RunOptions &options) {
      out = Run(speech_, &inputs, options);
    });

    FaCiadaSpeech ans;
    ans.log_probs = ToVector<float>(out[0]);
    ans.layers = ToVector<int8_t>(out[1]);
    ans.num_rows = static_cast<int32_t>(ans.log_probs.size() / vocab_size_);
    return ans;
  }

  // Returns the columns [begin, begin + n) of a matrix.
  static std::vector<float> GetColumns(const std::vector<float> &matrix,
                                       int32_t num_columns, int32_t begin,
                                       int32_t n) {
    std::vector<float> ans;
    ans.reserve(matrix.size() / num_columns * n);
    for (size_t i = 0; i != matrix.size(); i += num_columns) {
      auto p = matrix.begin() + i + begin;
      ans.insert(ans.end(), p, p + n);
    }
    return ans;
  }

  // Returns the outputs of listen.onnx. Each has num_steps columns.
  std::vector<std::vector<float>> RunListen(const std::vector<float> &mel,
                                            int32_t num_steps,
                                            const FaCiadaSpeech &speech) const {
    // Step t lies between two rows of the speech model
    constexpr float kFirstRowSeconds = 0.035f;
    constexpr float kRowSeconds = 0.02f;
    std::vector<int64_t> left(num_steps);
    std::vector<int64_t> right(num_steps);
    std::vector<float> weight(num_steps);
    auto last_row = static_cast<float>(speech.num_rows - 1);
    for (int32_t t = 0; t != num_steps; ++t) {
      float row = (t * kCiadaStepSeconds - kFirstRowSeconds) / kRowSeconds;
      row = std::min(std::max(row, 0.0f), last_row);
      left[t] = static_cast<int64_t>(row);
      right[t] = std::min<int64_t>(left[t] + 1, speech.num_rows - 1);
      weight[t] = row - left[t];
    }

    std::vector<float> layers(speech.layers.begin(), speech.layers.end());
    for (float &x : layers) {
      x /= 32;
    }
    std::vector<float> log_probs = speech.log_probs;
    for (float &x : log_probs) {
      x = std::max(x, -60.0f);
    }

    std::vector<float> mel_copy = mel;
    std::array<int64_t, 2> mel_shape{num_steps, kCiadaMelDim};
    std::array<int64_t, 2> layers_shape{speech.num_rows, layer_dim_};
    std::array<int64_t, 2> log_probs_shape{speech.num_rows, vocab_size_};
    std::array<int64_t, 1> steps_shape{num_steps};

    std::vector<Ort::Value> inputs;
    inputs.push_back(ToTensor(&mel_copy, mel_shape));
    inputs.push_back(ToTensor(&layers, layers_shape));
    inputs.push_back(ToTensor(&log_probs, log_probs_shape));
    inputs.push_back(ToTensor(&left, steps_shape));
    inputs.push_back(ToTensor(&right, steps_shape));
    inputs.push_back(ToTensor(&weight, steps_shape));

    // The outputs are in our own memory, so that all of the memory of the
    // network can be given back after a long recording
    size_t num_outputs = listen_.output_names.size();
    std::vector<std::vector<float>> ans(num_outputs);
    std::vector<Ort::Value> outputs;
    for (size_t i = 0; i != num_outputs; ++i) {
      std::vector<int64_t> shape = listen_.sess->GetOutputTypeInfo(i)
                                       .GetTensorTypeAndShapeInfo()
                                       .GetShape();
      if (shape.size() == 1) {
        ans[i].resize(num_steps);
        outputs.push_back(ToTensor(&ans[i], steps_shape));
      } else {
        ans[i].resize(shape[0] * num_steps);
        std::array<int64_t, 2> matrix_shape{shape[0], num_steps};
        outputs.push_back(ToTensor(&ans[i], matrix_shape));
      }
    }
    constexpr int32_t kLongSteps = 15 * kCiadaSampleRate / kCiadaStepSamples;
    RunWithOptions(num_steps > kLongSteps, [&](const Ort::RunOptions &options) {
      listen_.sess->Run(options, listen_.input_names_ptr.data(), inputs.data(),
                        inputs.size(), listen_.output_names_ptr.data(),
                        outputs.data(), num_outputs);
    });
    return ans;
  }

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  int32_t num_threads_ = 1;

  Network speech_;
  Network listen_;
  Network pairs_;

  std::vector<std::string> units_;  // symbols of the output of speech_
  std::vector<float> features_;     // (vocab_size_, feature_dim_)
  std::unordered_map<char32_t, int32_t> char2unit_;
  std::unordered_map<char32_t, std::u32string> aliases_;
  std::u32string marks_;
  std::unordered_map<std::string, FaCiadaPhoneLength> lengths_;
  FaCiadaPhoneLength other_length_;

  int32_t vocab_size_ = 0;
  int32_t feature_dim_ = 0;
  int32_t layer_dim_ = 0;
  int32_t description_dim_ = 0;
};

FaCiadaModel::FaCiadaModel(const ForcedAlignerConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
FaCiadaModel::FaCiadaModel(Manager *mgr, const ForcedAlignerConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

FaCiadaModel::~FaCiadaModel() = default;

FaCiadaSpeech FaCiadaModel::RunSpeech(const float *samples, int32_t n) const {
  return impl_->RunSpeech(samples, n);
}

FaCiadaScores FaCiadaModel::RunScores(const std::vector<float> &mel,
                                      const FaCiadaSpeech &speech,
                                      const std::vector<std::string> &phones,
                                      const std::vector<int32_t> &word_ids,
                                      const FaCiadaBand &band) const {
  return impl_->RunScores(mel, speech, phones, word_ids, band);
}

std::vector<int32_t> FaCiadaModel::GetUnits(const std::string &phone) const {
  return impl_->GetUnits(phone);
}

const std::string &FaCiadaModel::GetPhone(int32_t unit) const {
  return impl_->GetPhone(unit);
}

bool FaCiadaModel::IsPhone(int32_t unit) const { return impl_->IsPhone(unit); }

FaCiadaPhoneLength FaCiadaModel::GetLength(const std::string &phone) const {
  return impl_->GetLength(phone);
}

int32_t FaCiadaModel::VocabSize() const { return impl_->VocabSize(); }

#if __ANDROID_API__ >= 9
template FaCiadaModel::FaCiadaModel(AAssetManager *mgr,
                                    const ForcedAlignerConfig &config);
#endif

#if __OHOS__
template FaCiadaModel::FaCiadaModel(NativeResourceManager *mgr,
                                    const ForcedAlignerConfig &config);
#endif

}  // namespace sherpa_onnx
