// sherpa-onnx/csrc/fa-ciada-search.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/fa-ciada-search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>  // NOLINT
#include <limits>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "sherpa-onnx/csrc/fa-ciada-features.h"
#include "sherpa-onnx/csrc/math.h"

namespace sherpa_onnx {

namespace {

using RowArray = Eigen::Array<float, 1, Eigen::Dynamic>;
using DoubleRow = Eigen::Array<double, 1, Eigen::Dynamic>;
using DoubleRowMap = Eigen::Map<DoubleRow>;
using ConstDoubleRowMap = Eigen::Map<const DoubleRow>;

constexpr double kInf = std::numeric_limits<double>::infinity();

// An edge goes where most of its weight is within +- 8 steps, i.e., 40 ms.
constexpr int32_t kReach = 8;

// It is as sure as the weight within +- 4 steps of it, i.e., 20 ms.
constexpr int32_t kNear = 4;

// The logarithms of the numbers in one part of a running sum are at most this
// far apart.
constexpr double kMaxRange = 400;

// A phone that lasts longer than this has probably swallowed something.
constexpr float kMaxHold = 0.8f / kCiadaStepSeconds;

// What a step in a pause scores at least in the second search.
constexpr float kMinPauseScore = 0.01f;

// A word takes its times from the second search only if it gives up more than
// this number of steps at one end.
constexpr float kMinMove = 0.1f / kCiadaStepSeconds;

// Below this mean certainty, phone lengths help to place the edges.
constexpr float kUnsure = 0.85f;

// A phone lasts at most this number of steps if its length counts.
constexpr int32_t kMaxLength = 300;

double Exp(double x) { return std::exp(std::min(x, 700.0)); }

double Log(double x) { return x > 0 ? std::log(x) : -kInf; }

// The weights of one state at all steps. The true weight is x[t] * exp(log).
struct Row {
  double *x = nullptr;
  double log = 0;
};

// Keeps the numbers of a row in the range of a double. top is its maximum.
void Scale(Row *row, int32_t n, double top) {
  if ((top > 1e-30 && top < 1e30) || !(top > 0 && top < kInf)) {
    return;
  }
  for (int32_t t = 0; t != n; ++t) {
    row->x[t] /= top;
  }
  row->log += std::log(top);
}

// Staying in a state for any number of steps, where every step has a score.
//
// The weight of being in the state is a running sum, so we need only O(T) and
// no logarithms. The sum is cut into parts, each of which fits into a double.
class Stay {
 public:
  explicit Stay(const std::vector<double> &score)
      : up_(score.size()), down_(score.size()) {
    auto n = static_cast<int32_t>(score.size());
    double base = 0;  // sum of the scores before the current part
    double sum = 0;
    double low = 0;
    double high = 0;
    for (int32_t t = 0; t != n; ++t) {
      double before = sum;
      sum += score[t];
      if (begins_.empty()) {
        begins_.push_back(0);
        low = high = sum;
      }
      low = std::min(low, sum);
      high = std::max(high, sum);
      if (high - low > kMaxRange && t > begins_.back()) {
        begins_.push_back(t);
        base = before;
        low = high = sum;
      }
      up_[t] = std::exp(sum - base);
      down_[t] = t == begins_.back() ? 1 : 1 / up_[t - 1];
    }
    begins_.push_back(n);
  }

  // On input, x[i] is the weight of entering the state at step first + i.
  // On return, x[i] is the weight of being in the state at that step.
  void Forward(int32_t first, int32_t n, double *x) const {
    double before = 0;
    for (size_t i = 0; i + 1 < begins_.size(); ++i) {
      int32_t begin = std::max(begins_[i], first);
      int32_t end = std::min(begins_[i + 1], first + n);
      if (begin >= end) {
        continue;
      }
      double sum = before;
      for (int32_t t = begin; t != end; ++t) {
        sum += x[t - first] * down_[t];
        x[t - first] = sum * up_[t];
      }
      before = x[end - 1 - first];
    }
  }

  // On input, x[i] is the weight of leaving the state after step first + i.
  // On return, x[i] is the weight of entering it at that step and going on.
  void Backward(int32_t first, int32_t n, double *x) const {
    double after = 0;
    for (size_t i = begins_.size() - 1; i > 0; --i) {
      int32_t begin = std::max(begins_[i - 1], first);
      int32_t end = std::min(begins_[i], first + n);
      if (begin >= end) {
        continue;
      }
      double sum = after * up_[end - 1];
      for (int32_t t = end - 1; t >= begin; --t) {
        sum += x[t - first] * up_[t];
        x[t - first] = sum * down_[t];
      }
      after = x[begin - first];
    }
  }

 private:
  std::vector<int32_t> begins_;  // the first step of each part, and num_steps
  std::vector<double> up_;       // exp(sum of the scores in the part up to t)
  std::vector<double> down_;     // 1 / up_[t - 1]
};

// Returns the score of the best way through the pauses: score[t] if step t
// is in a long silence, and 0 otherwise.
std::vector<double> FindSilence(const std::vector<double> &score) {
  constexpr int32_t kBlock = 10;      // steps
  constexpr double kChangeCost = 10;  // of going from silence to speech or back
  auto n = static_cast<int32_t>(score.size());

  double quiet = 0;
  double loud = 0;
  // For every block, whether the best way to be quiet (first) and to be loud
  // (second) was quiet before it
  std::vector<std::pair<bool, bool>> from_quiet;
  for (int32_t begin = 0; begin < n; begin += kBlock) {
    double sum = 0;
    for (int32_t t = begin; t < std::min(begin + kBlock, n); ++t) {
      sum += score[t];
    }
    bool a = quiet >= loud - kChangeCost;
    bool b = quiet - kChangeCost > loud;
    from_quiet.emplace_back(a, b);
    double next_quiet = (a ? quiet : loud - kChangeCost) + sum;
    loud = b ? quiet - kChangeCost : loud;
    quiet = next_quiet;
  }

  std::vector<double> ans(n);
  bool is_quiet = quiet > loud;
  for (auto i = static_cast<int32_t>(from_quiet.size()) - 1; i >= 0; --i) {
    if (is_quiet) {
      for (int32_t t = i * kBlock; t < std::min((i + 1) * kBlock, n); ++t) {
        ans[t] = score[t];
      }
    }
    is_quiet = is_quiet ? from_quiet[i].first : from_quiet[i].second;
  }
  return ans;
}

// Returns the time that keeps most of the weight q within kReach steps.
//
// @param first The step of q[0].
// @param sureness On return, the weight within kNear steps of that time.
float Place(const std::vector<double> &q, int32_t first, double total,
            float default_time, float *sureness) {
  if (total <= 0.01) {
    *sureness = 1;
    return default_time;
  }

  // near(t) is the sum of 2 * kReach + 1 values around step t, made from sums
  // of 2, 4, 8, and 16 values. Each pass reads only what it has not written
  // yet.
  auto n = static_cast<int32_t>(q.size());
  static_assert(kReach == 8, "The sums below are for 8 steps on both sides");
  DoubleRow padded = DoubleRow::Zero(n + 2 * kReach);
  padded.segment(kReach, n) = ConstDoubleRowMap(q.data(), n);
  DoubleRow near = padded.head(n + 15) + padded.tail(n + 15);
  near.head(n + 13) += near.segment(2, n + 13);
  near.head(n + 9) += near.segment(4, n + 9);
  near.head(n + 1) += near.segment(8, n + 1);
  int32_t center = 0;
  (near.head(n) + padded.tail(n)).maxCoeff(&center);

  double weight = 0;
  double weighted = 0;
  for (int32_t t = std::max(center - kReach, 0);
       t <= std::min(center + kReach, n - 1); ++t) {
    weight += q[t];
    weighted += q[t] * t;
  }
  double mean = weighted / std::max(weight, 1e-9);

  auto nearest = static_cast<int32_t>(std::nearbyint(mean));
  double sure = 0;
  for (int32_t t = std::max(nearest - kNear, 0);
       t <= std::min(nearest + kNear, n - 1); ++t) {
    sure += q[t];
  }
  *sureness = static_cast<float>(sure);
  return static_cast<float>(first + mean);
}

struct SureCiadaPath : public FaCiadaPath {
  std::vector<float> sureness;  // of the start of each phone
};

// The states are, in order, a pause before every word, the phones of the word,
// and a pause after the last word. Pauses can be skipped except for the first
// and the last one, before and after which there is nothing.
class Lattice {
 public:
  Lattice(const FaCiadaScores &scores, const std::vector<int32_t> &word_ids)
      : num_phones_(scores.num_phones), num_steps_(scores.num_steps) {
    int32_t K = num_phones_;
    const FaCiadaBand &band = scores.band;
    auto row = [&band](const std::vector<float> &v, int32_t k) -> RowArray {
      return Eigen::Map<const RowArray>(v.data() + band.offset[k],
                                        band.Width(k))
          .exp();
    };
    for (int32_t k = 0; k != K; ++k) {
      int32_t first = band.begin[k];
      if (k == 0 || word_ids[k] != word_ids[k - 1]) {
        states_.push_back({-1,
                           first,
                           band.Width(k),
                           k ? row(scores.to_pause, k) : RowArray(),
                           {}});
        states_.push_back({k, first, band.Width(k), row(scores.from_pause, k),
                           k ? row(scores.change, k) : RowArray()});
      } else {
        states_.push_back({k, first, band.Width(k), row(scores.change, k), {}});
      }
    }
    states_.push_back(
        {-1, band.begin[K], band.Width(K), row(scores.to_pause, K), {}});
  }

  // @param pause The score of a pause at each step.
  // @return Return false if there is no alignment.
  bool Search(const std::vector<float> &pause, SureCiadaPath *path) const {
    auto n = static_cast<int32_t>(states_.size());
    int32_t T = num_steps_;

    // Over a long silence, the weights grow beyond the range of a double. We
    // divide the weights of all states by what the silence is worth. It does
    // not change the share of any alignment.
    std::vector<double> in_pause(pause.begin(), pause.end());
    std::vector<double> worth = FindSilence(in_pause);
    double level = 0;
    for (double w : worth) {
      level += w;
    }
    bool has_level = level > kMaxRange / 2;
    if (has_level) {
      for (int32_t t = 0; t != T; ++t) {
        in_pause[t] -= worth[t];
        worth[t] = -worth[t];
      }
    } else {
      level = 0;
      worth.clear();
    }
    Stay stay_in_pause(in_pause);
    Stay stay_in_phone(worth);  // not used if has_level is false

    // Forward
    size_t size = 0;
    int32_t max_width = 0;
    for (const State &s : states_) {
      size += s.width;
      max_width = std::max(max_width, s.width);
    }
    std::vector<double> forward(size);
    size = 0;
    std::vector<Row> a(n);
    for (int32_t j = 0; j != n; ++j) {
      int32_t W = states_[j].width;
      a[j].x = forward.data() + size;
      size += W;
      double *x = a[j].x;
      std::fill(x, x + W, 0.0);
      if (j == 0) {
        x[0] = 1;
      } else {
        a[j].log = a[j - 1].log;
        Change c = GetChange(j - 1, j);
        DoubleRowMap(x + c.to, c.size) =
            ConstDoubleRowMap(a[j - 1].x + c.from, c.size) *
            states_[j].enter.segment(c.to, c.size).cast<double>();
        if (states_[j].skip.size()) {
          double scale = Exp(a[j - 2].log - a[j - 1].log);
          c = GetChange(j - 2, j);
          DoubleRowMap(x + c.to, c.size) +=
              ConstDoubleRowMap(a[j - 2].x + c.from, c.size) *
              states_[j].skip.segment(c.to, c.size).cast<double>() * scale;
        }
        if (j == 1) {
          // The first phone may be there from the first step
          x[0] = Exp(-a[0].log);
        }
      }

      if (states_[j].phone < 0) {
        stay_in_pause.Forward(states_[j].first, W, x);
      } else if (has_level) {
        stay_in_phone.Forward(states_[j].first, W, x);
      } else {
        for (int32_t t = 1; t != W; ++t) {
          x[t] += x[t - 1];
        }
      }
      Scale(&a[j], W, GetTop(j, x, x[W - 1], has_level));
    }

    // Log of the weight of all alignments, without the level
    double total = a[n - 1].log + Log(a[n - 1].x[states_[n - 1].width - 1] +
                                      a[n - 2].x[states_[n - 2].width - 1] *
                                          Exp(a[n - 2].log - a[n - 1].log));
    if (!(total + level > -5e8)) {
      return false;
    }

    path->start.assign(num_phones_, 0);
    path->end.assign(num_phones_, static_cast<float>(T));
    path->sureness.assign(num_phones_, 1);

    // Backward. b[j] is the weight of every way to go on after entering state j
    // at step t. We need only three rows at a time.
    std::array<std::vector<double>, 3> buffer;
    for (auto &v : buffer) {
      v.resize(max_width);
    }
    std::vector<Row> b(n);
    std::vector<double> start;
    std::vector<double> word_end(states_[n - 1].width);
    double word_end_sum = 0;
    for (int32_t j = n - 1; j > 0; --j) {
      int32_t W = states_[j].width;
      b[j].x = buffer[j % 3].data();
      double *x = b[j].x;
      std::fill(x, x + W, 0.0);
      if (j == n - 1) {
        x[W - 1] = 1;
      } else {
        const Row &after = b[j + 1];
        b[j].log = after.log;
        Change c = GetChange(j, j + 1);
        DoubleRowMap(x + c.from, c.size) =
            ConstDoubleRowMap(after.x + c.to, c.size) *
            states_[j + 1].enter.segment(c.to, c.size).cast<double>();
        if (j + 2 < n && states_[j + 2].skip.size()) {
          double scale = Exp(b[j + 2].log - after.log);
          c = GetChange(j, j + 2);
          DoubleRowMap(x + c.from, c.size) +=
              ConstDoubleRowMap(b[j + 2].x + c.to, c.size) *
              states_[j + 2].skip.segment(c.to, c.size).cast<double>() * scale;
        }
        if (j == n - 2) {
          x[W - 1] = Exp(-after.log);
        }
      }

      if (states_[j].phone < 0) {
        stay_in_pause.Backward(states_[j].first, W, x);
      } else if (has_level) {
        stay_in_phone.Backward(states_[j].first, W, x);
      } else {
        for (int32_t t = W - 2; t >= 0; --t) {
          x[t] += x[t + 1];
        }
      }
      Scale(&b[j], W, GetTop(j, x, x[0], has_level));

      // The weight of every change into state j
      start.assign(W, 0);
      double sum = AddChanges(a[j - 1], states_[j].enter, b[j], total,
                              GetChange(j - 1, j), &start);
      int32_t k = states_[j].phone;
      int32_t first = states_[j].first;
      if (k < 0) {
        // The last phone of a word ends here, or it changes straight into the
        // first phone of the next word, which has been added to word_end
        // already. That phone has the same steps as this pause.
        for (int32_t t = 0; t != W; ++t) {
          word_end[t] += start[t];
        }
        word_end_sum += sum;
        float unused = 0;
        path->end[states_[j - 1].phone] = Place(word_end, first, word_end_sum,
                                                static_cast<float>(T), &unused);
        word_end_sum = 0;
        continue;
      }
      if (states_[j].skip.size()) {
        word_end.assign(W, 0);
        word_end_sum += AddChanges(a[j - 2], states_[j].skip, b[j], total,
                                   GetChange(j - 2, j), &word_end);
        sum += word_end_sum;
        for (int32_t t = 0; t != W; ++t) {
          start[t] += word_end[t];
        }
      }
      path->start[k] = Place(start, first, sum, 0, &path->sureness[k]);
      if (states_[j - 1].phone >= 0) {
        path->end[k - 1] = path->start[k];
      }
    }
    return true;
  }

 private:
  // A change from one state into another leaves the first at one step and
  // enters the second at the next step. The entries [from, from + size) of the
  // row of the first state go with the entries [to, to + size) of the second.
  struct Change {
    int32_t from = 0;
    int32_t to = 0;
    int32_t size = 0;
  };

  Change GetChange(int32_t i, int32_t j) const {
    int32_t shift = states_[j].first - states_[i].first;
    int32_t to = shift > 0 ? 0 : 1;
    int32_t from = std::min(to + shift - 1, states_[i].width);
    int32_t size = std::min(states_[i].width - from, states_[j].width - to);
    return {from, to, std::max(size, 0)};
  }

  // Adds the share of the alignments that change from one state into another at
  // each step. Returns its sum.
  double AddChanges(const Row &from, const RowArray &weight, const Row &to,
                    double total, const Change &c,
                    std::vector<double> *q) const {
    double scale = Exp(from.log + to.log - total);
    // Small parts stay in the cache between the two passes over them
    constexpr int32_t kPart = 256;
    Eigen::Array<double, 1, Eigen::Dynamic, Eigen::RowMajor, 1, kPart> w;
    double sum = 0;
    for (int32_t t = 0; t < c.size; t += kPart) {
      int32_t m = std::min(kPart, c.size - t);
      w = ConstDoubleRowMap(from.x + c.from + t, m) *
          weight.segment(c.to + t, m).cast<double>() *
          ConstDoubleRowMap(to.x + c.to + t, m) * scale;
      DoubleRowMap(q->data() + c.to + t, m) += w;
      sum += w.sum();
    }
    return sum;
  }

  // Returns the maximum of a row. The weights of a phone are a running sum, so
  // the last one is the largest.
  double GetTop(int32_t j, const double *x, double last, bool has_level) const {
    if (states_[j].phone >= 0 && !has_level) {
      return last;
    }
    return ConstDoubleRowMap(x, states_[j].width).maxCoeff();
  }

  struct State {
    // -1 for a pause
    int32_t phone = -1;

    // The first step at which it can be entered
    int32_t first = 0;

    // Number of steps at which it can be entered
    int32_t width = 0;

    // Weight of entering it from the previous state
    RowArray enter;

    // Weight of entering it over a pause that is not there
    RowArray skip;
  };

  int32_t num_phones_ = 0;
  int32_t num_steps_ = 0;
  std::vector<State> states_;
};

// Searches again where a phone may have swallowed a noise.
//
// Holding a phone costs nothing, while a pause full of noise (e.g., laughter)
// scores a bit below zero at every step, so the phone beside it spreads over
// it. We make the pause free wherever a phone is too long. Then we compare it
// with a search in which all pauses are free. Only words that shrink within the
// span they had take their times from the latter.
//
// @param other The path of the search in which all pauses are free. It is empty
//              if there is none.
void LetGo(const Lattice &lattice, const std::vector<int32_t> &word_ids,
           std::vector<float> pause, const SureCiadaPath &other,
           SureCiadaPath *path) {
  auto num_phones = static_cast<int32_t>(word_ids.size());
  auto num_steps = static_cast<int32_t>(pause.size());

  for (int32_t i = 0; i != 2; ++i) {
    bool found = false;
    for (int32_t k = 0; k != num_phones; ++k) {
      if (path->end[k] - path->start[k] <= kMaxHold) {
        continue;
      }
      found = true;
      int32_t end = std::min(static_cast<int32_t>(path->end[k] + 1), num_steps);
      for (auto t = static_cast<int32_t>(path->start[k]); t < end; ++t) {
        pause[t] = std::max(pause[t], kMinPauseScore);
      }
    }
    if (!found) {
      break;
    }
    SureCiadaPath next;
    if (lattice.Search(pause, &next)) {
      *path = std::move(next);
    }
  }

  if (other.start.empty()) {
    return;
  }

  int32_t begin = 0;
  while (begin != num_phones) {
    int32_t end = begin + 1;
    while (end != num_phones && word_ids[end] == word_ids[begin]) {
      ++end;
    }
    float low = path->start[begin];
    float high = path->end[end - 1];
    float left = other.start[begin] - low;
    float right = high - other.end[end - 1];
    bool take = std::min(left, right) > -1 && std::max(left, right) > kMinMove;
    const SureCiadaPath &from = take ? other : *path;
    for (int32_t k = begin; k != end; ++k) {
      path->start[k] = std::min(std::max(from.start[k], low), high);
      path->end[k] = std::min(std::max(from.end[k], low), high);
      path->sureness[k] = from.sureness[k];
    }
    begin = end;
  }
}

// weights[i] is the log weight of an edge at step first + i. total is the log
// of their sum.
float PlaceLog(const std::vector<double> &weights, int32_t first,
               double total) {
  std::vector<double> q(weights.size());
  for (size_t t = 0; t != q.size(); ++t) {
    q[t] = std::exp(std::min(weights[t] - total, 0.0));
  }
  float unused = 0;
  return Place(q, first, 1, 0, &unused);
}

// Places the edges again and weighs also how long each phone usually lasts. It
// is for noisy recordings, where the changes between phones are hard to hear.
//
// Everything is in log space. Time num_steps is the end of the recording. The
// vectors of phone k have one entry more than row k of the scores. The first
// one is for the first step of that row.
void SearchWithLengths(const FaCiadaScores &scores,
                       const std::vector<int32_t> &word_ids,
                       const std::vector<FaCiadaPhoneLength> &lengths,
                       const std::vector<float> &pause, FaCiadaPath *path) {
  int32_t K = scores.num_phones;
  int32_t T = scores.num_steps;
  const FaCiadaBand &band = scores.band;

  // length_weights[k][d] is the weight of phone k if it lasts d + 1 steps
  std::vector<float> sorted(K);
  for (int32_t k = 0; k != K; ++k) {
    sorted[k] = std::max(path->end[k] - path->start[k], 1.0f);
  }
  std::sort(sorted.begin(), sorted.end());
  double middle = std::log((sorted[(K - 1) / 2] + sorted[K / 2]) / 2.0);
  std::vector<std::vector<double>> length_weights(K);
  for (int32_t k = 0; k != K; ++k) {
    length_weights[k].resize(kMaxLength);
    for (int32_t d = 0; d != kMaxLength; ++d) {
      double x =
          (std::log(d + 1.0) - middle - lengths[k].mean) / lengths[k].stddev;
      length_weights[k][d] = std::exp(-0.5 * x * x);
    }
  }

  auto is_first = [&](int32_t k) {
    return k == 0 || k == K || word_ids[k] != word_ids[k - 1];
  };
  auto at = [&](const std::vector<float> &v, int32_t k, int32_t t) -> double {
    return t == T            ? 0
           : t < band.end[k] ? v[band.offset[k] + t - band.begin[k]]
                             : -kInf;
  };

  // silent[t] is the score of a pause from the first step up to step t
  std::vector<double> silent(T + 1);
  for (int32_t t = 0; t != T; ++t) {
    silent[t + 1] = silent[t] + pause[t];
  }

  // in[t] is the log weight of entering a phone at t. Returns that of leaving
  // it. direction is 1 to go forward in time and -1 to go backward.
  //
  // In a long recording, the weights spread by e^1000 and more, which does not
  // fit into a double. So we sum block by block, each relative to its own best
  // weight.
  auto last = [](const std::vector<double> &in,
                 const std::vector<double> &weights, int32_t direction) {
    auto W = static_cast<int32_t>(in.size()) - 1;
    auto index = [&](int32_t i) { return direction > 0 ? i : W - i; };
    std::vector<double> out(W + 1, -kInf);
    std::vector<double> sum;
    for (int32_t begin = 0; begin < W; begin += kMaxLength) {
      int32_t end = std::min(begin + kMaxLength, W);
      double top = -kInf;
      for (int32_t i = begin; i != end; ++i) {
        top = std::max(top, in[index(i)]);
      }
      if (top == -kInf) {
        continue;
      }
      // sum[i] is the weight of leaving the phone at begin + 1 + i
      sum.assign(2 * kMaxLength, 0);
      for (int32_t i = begin; i != end; ++i) {
        double x = std::exp(in[index(i)] - top);
        if (x < 1e-290) {
          continue;
        }
        double *p = sum.data() + i - begin;
        for (int32_t d = 0; d != kMaxLength; ++d) {
          p[d] += x * weights[d];
        }
      }
      int32_t n = std::min(2 * kMaxLength, W - begin);
      for (int32_t i = 0; i != n; ++i) {
        double &o = out[index(begin + 1 + i)];
        o = LogAdd<double>()(o, Log(sum[i]) + top);
      }
    }
    return out;
  };

  std::vector<std::vector<double>> phone_in(K);   // log weight of its start
  std::vector<std::vector<double>> phone_out(K);  // log weight of its end
  std::vector<double> pause_in(band.Width(0) + 1, -kInf);
  pause_in[0] = 0;
  for (int32_t k = 0; k != K; ++k) {
    int32_t W = band.Width(k);
    std::vector<double> in(W + 1, -kInf);
    int32_t f = band.begin[k];
    if (k) {
      int32_t g = band.begin[k - 1];
      for (int32_t t = f; t < std::min(T, band.end[k - 1] + 1); ++t) {
        in[t - f] = phone_out[k - 1][t - g] + at(scores.change, k, t);
      }
    } else {
      in[0] = 0;
    }
    if (is_first(k)) {
      double sum = -kInf;
      for (int32_t i = 1; i < W; ++i) {
        int32_t t = f + i;
        sum = LogAdd<double>()(sum, pause_in[i - 1] - silent[t - 1]);
        in[i] = LogAdd<double>()(in[i],
                                 sum + silent[t] + at(scores.from_pause, k, t));
      }
    }
    phone_out[k] = last(in, length_weights[k], 1);
    phone_in[k] = std::move(in);
    if (is_first(k + 1)) {
      pause_in.assign(band.Width(k + 1) + 1, -kInf);
      int32_t g = band.begin[k + 1];
      for (int32_t t = g; t < std::min(T, f + W + 1); ++t) {
        pause_in[t - g] = phone_out[k][t - f] + at(scores.to_pause, k + 1, t);
      }
    }
  }
  // The last rows end at T
  double total = phone_out[K - 1].back();
  std::vector<double> pause_on(band.Width(K) + 1, -kInf);  // from a pause at t
  for (int32_t i = 0; i != band.Width(K); ++i) {
    pause_on[i] = silent[T] - silent[band.begin[K] + i];
    total = LogAdd<double>()(total, pause_in[i] + pause_on[i]);
  }
  if (!(total > -5e8)) {
    return;
  }

  std::vector<double> next;  // going on from the start of the next phone
  std::vector<double> q;
  for (int32_t k = K - 1; k >= 0; --k) {
    int32_t W = band.Width(k);
    std::vector<double> out(W + 1, -kInf);
    int32_t f = band.begin[k];
    int32_t g = band.begin[k + 1];
    if (k == K - 1) {
      out[W] = 0;
    } else {
      for (int32_t t = g; t <= f + W; ++t) {
        out[t - f] = at(scores.change, k + 1, t) + next[t - g];
      }
    }
    if (is_first(k + 1)) {
      for (int32_t t = g; t < std::min(T, f + W + 1); ++t) {
        out[t - f] = LogAdd<double>()(
            out[t - f], at(scores.to_pause, k + 1, t) + pause_on[t - g]);
      }
    }
    next = last(out, length_weights[k], -1);
    if (is_first(k)) {
      double sum = -kInf;
      pause_on.assign(W + 1, -kInf);
      for (int32_t i = W - 1; i >= 0; --i) {
        int32_t t = f + i;
        sum = LogAdd<double>()(
            sum, at(scores.from_pause, k, t + 1) + next[i + 1] + silent[t + 1]);
        pause_on[i] = sum - silent[t];
      }
    }

    q.resize(W + 1);
    for (int32_t i = 0; i <= W; ++i) {
      q[i] = phone_in[k][i] + next[i];
    }
    path->start[k] = PlaceLog(q, f, total);
    for (int32_t i = 0; i <= W; ++i) {
      q[i] = phone_out[k][i] + out[i];
    }
    path->end[k] = PlaceLog(q, f, total);
  }
}

}  // namespace

bool SearchCiadaPath(const FaCiadaScores &scores,
                     const std::vector<int32_t> &word_ids,
                     const std::vector<FaCiadaPhoneLength> &lengths,
                     FaCiadaPath *path, int32_t num_threads /*= 1*/) {
  if (scores.num_phones == 0 || scores.num_steps < 2) {
    return false;
  }

  Lattice lattice(scores, word_ids);
  std::vector<float> free_pause = scores.pause;
  for (float &p : free_pause) {
    p = std::max(p, kMinPauseScore);
  }

  // Two searches that do not depend on each other. If Search() fails, it leaves
  // the path empty.
  SureCiadaPath other;
  auto search_free =
      std::async(num_threads > 1 ? std::launch::async : std::launch::deferred,
                 [&]() { return lattice.Search(free_pause, &other); });
  SureCiadaPath best;
  if (!lattice.Search(scores.pause, &best)) {
    return false;
  }
  search_free.get();

  LetGo(lattice, word_ids, scores.pause, other, &best);

  float sureness = 0;
  for (float s : best.sureness) {
    sureness += s;
  }
  if (sureness / scores.num_phones < kUnsure) {
    SearchWithLengths(scores, word_ids, lengths, free_pause, &best);
  }

  path->start = std::move(best.start);
  path->end = std::move(best.end);
  return true;
}

std::vector<FaCiadaChoice> ChooseCiadaPronunciations(
    const float *log_probs, int32_t num_rows, int32_t vocab_size,
    const std::vector<std::vector<std::vector<int32_t>>> &words,
    int32_t first_phone) {
  // How much better the recording must fit a pronunciation than the usual one
  constexpr float kUnusualCost = 2;
  // Cost of a phone in a word that is not in the lexicon. It leaves the phones
  // of the words next to it to them.
  constexpr float kUnknownCost = 0.7f;
  constexpr float kNever = -1e30f;
  constexpr int32_t kUnknown = -1;

  struct Arc {
    int32_t from = 0;
    float score = 0;
  };

  struct Node {
    int32_t unit = 0;

    // -1 for the blank between two words
    int32_t word = -1;

    int32_t pronunciation = -1;
    std::vector<Arc> arcs;
    bool is_start = false;
  };

  std::vector<Node> nodes;
  std::vector<int32_t> ends;  // the last nodes of the previous word

  auto add_blank_between_words = [&nodes, &ends]() {
    Node node{0, -1, -1, {}, ends.empty()};
    for (int32_t e : ends) {
      node.arcs.push_back({e, 0});
    }
    nodes.push_back(std::move(node));
    return static_cast<int32_t>(nodes.size()) - 1;
  };

  for (size_t w = 0; w != words.size(); ++w) {
    int32_t blank = add_blank_between_words();
    std::vector<int32_t> next_ends;
    auto add_first = [&](int32_t unit, int32_t pronunciation, float score) {
      Node node{unit, static_cast<int32_t>(w), pronunciation, {}, ends.empty()};
      node.arcs.push_back({blank, score});
      for (int32_t e : ends) {
        if (unit == kUnknown || nodes[e].unit != unit) {
          node.arcs.push_back({e, score});
        }
      }
      nodes.push_back(std::move(node));
    };

    if (words[w].empty()) {
      add_first(kUnknown, -1, 0);
      next_ends.push_back(static_cast<int32_t>(nodes.size()) - 1);
    }
    for (size_t p = 0; p != words[w].size(); ++p) {
      const std::vector<int32_t> &units = words[w][p];
      if (units.empty()) {
        continue;
      }
      auto pronunciation = static_cast<int32_t>(p);
      add_first(units[0], pronunciation, p == 0 ? 0 : -kUnusualCost);
      for (size_t i = 1; i != units.size(); ++i) {
        auto before = static_cast<int32_t>(nodes.size()) - 1;
        nodes.push_back(
            {0, static_cast<int32_t>(w), pronunciation, {{before, 0}}, false});
        Node node{units[i],
                  static_cast<int32_t>(w),
                  pronunciation,
                  {{before + 1, 0}},
                  false};
        if (units[i] != units[i - 1]) {
          node.arcs.push_back({before, 0});
        }
        nodes.push_back(std::move(node));
      }
      next_ends.push_back(static_cast<int32_t>(nodes.size()) - 1);
    }
    ends = std::move(next_ends);
  }
  ends.push_back(add_blank_between_words());

  auto num_nodes = static_cast<int32_t>(nodes.size());
  std::vector<float> score(num_nodes, kNever);
  std::vector<float> next(num_nodes);

  // Goes on by row r in the nodes [begin, end). from[i - begin] is the node
  // before node i, if from is not null.
  auto advance = [&](int32_t r, int32_t begin, int32_t end, int32_t *from) {
    const float *p = log_probs + static_cast<size_t>(r) * vocab_size;
    float unknown =
        std::max(p[0], *std::max_element(p + first_phone, p + vocab_size) -
                           kUnknownCost);
    for (int32_t i = begin; i != end; ++i) {
      const Node &node = nodes[i];
      float best = score[i];
      int32_t best_from = i;
      for (const Arc &arc : node.arcs) {
        if (score[arc.from] + arc.score > best) {
          best = score[arc.from] + arc.score;
          best_from = arc.from;
        }
      }
      if (from) {
        from[i - begin] = best_from;
      }
      if (r == 0) {
        best = !node.is_start           ? kNever
               : node.pronunciation > 0 ? -kUnusualCost
                                        : 0;
      }
      next[i] = std::max(
          best + (node.unit == kUnknown ? unknown : p[node.unit]), kNever);
    }
    std::swap(score, next);
  };

  // To keep where each node was entered from in each row would take a lot of
  // memory for a long recording. We keep the scores before every 256th row and
  // compute the rows between them once more on the way back, but only the nodes
  // that can matter.
  constexpr int32_t kBlock = 256;
  std::vector<std::vector<float>> saved;
  for (int32_t r = 0; r != num_rows; ++r) {
    if (r % kBlock == 0) {
      saved.push_back(score);
    }
    advance(r, 0, num_nodes, nullptr);
  }

  int32_t node = ends[0];
  for (int32_t e : ends) {
    if (score[e] > score[node]) {
      node = e;
    }
  }
  if (num_rows == 0 || score[node] <= kNever / 2) {
    return {};
  }

  // The first node that can come right before node i or a later one
  std::vector<int32_t> first(num_nodes);
  for (int32_t i = num_nodes - 1; i >= 0; --i) {
    first[i] = i + 1 == num_nodes ? i : std::min(i, first[i + 1]);
    for (const Arc &arc : nodes[i].arcs) {
      first[i] = std::min(first[i], arc.from);
    }
  }

  std::vector<FaCiadaChoice> ans(words.size());
  std::vector<int32_t> from;
  int32_t end_row = num_rows;
  while (!saved.empty()) {
    int32_t begin_row = (static_cast<int32_t>(saved.size()) - 1) * kBlock;
    int32_t end = node + 1;
    int32_t begin = node;
    for (int32_t r = begin_row; r != end_row; ++r) {
      begin = first[begin];
    }
    int32_t n = end - begin;
    from.resize(static_cast<size_t>(end_row - begin_row) * n);
    score = std::move(saved.back());
    saved.pop_back();
    for (int32_t r = begin_row; r != end_row; ++r) {
      advance(r, begin, end,
              from.data() + static_cast<size_t>(r - begin_row) * n);
    }

    for (int32_t r = end_row - 1; r >= begin_row; --r) {
      int32_t w = nodes[node].word;
      if (w >= 0) {
        if (ans[w].end_row == 0) {
          ans[w].end_row = r + 1;
        }
        ans[w].begin_row = r;
        ans[w].pronunciation = nodes[node].pronunciation;
      }
      node = from[static_cast<size_t>(r - begin_row) * n + node - begin];
    }
    end_row = begin_row;
  }
  return ans;
}

// Fills in the offsets from begin and end. They stay at the largest size_t
// instead of starting again from 0, which could happen on 32-bit platforms.
static void SetOffsets(FaCiadaBand *band) {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  band->offset.assign(1, 0);
  for (size_t k = 0; k != band->begin.size(); ++k) {
    size_t last = band->offset.back();
    auto width = static_cast<size_t>(band->Width(static_cast<int32_t>(k)));
    band->offset.push_back(width > kMax - last ? kMax : last + width);
  }
}

FaCiadaBand MakeFullCiadaBand(int32_t num_phones, int32_t num_steps) {
  FaCiadaBand band;
  band.begin.assign(num_phones + 1, 0);
  band.end.assign(num_phones + 1, num_steps);
  SetOffsets(&band);
  return band;
}

FaCiadaBand MakeCiadaBand(const std::vector<FaCiadaChoice> &phones,
                          int32_t num_steps, int32_t margin) {
  auto K = static_cast<int32_t>(phones.size());
  FaCiadaBand band;
  // A phone and the pause before it lie between the two phones next to it
  for (int32_t k = 0; k <= K; ++k) {
    int32_t begin = k == 0 ? 0 : phones[k - 1].begin_row * kCiadaStepsPerRow;
    int32_t end =
        k + 1 >= K ? num_steps : phones[k + 1].end_row * kCiadaStepsPerRow;
    band.begin.push_back(std::max(begin - margin, 0));
    band.end.push_back(std::min(end + margin, num_steps));
  }
  SetOffsets(&band);
  return band;
}

bool IsInsideBand(const FaCiadaPath &path, const FaCiadaBand &band,
                  int32_t num_steps) {
  constexpr float kNear = 1 / kCiadaStepSeconds;
  for (size_t k = 0; k != path.start.size(); ++k) {
    if ((band.begin[k] > 0 && path.start[k] < band.begin[k] + kNear) ||
        (band.end[k] < num_steps && path.end[k] > band.end[k] - kNear)) {
      return false;
    }
  }
  return true;
}

}  // namespace sherpa_onnx
