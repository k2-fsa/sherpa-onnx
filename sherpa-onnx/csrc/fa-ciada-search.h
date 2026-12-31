// sherpa-onnx/csrc/fa-ciada-search.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FA_CIADA_SEARCH_H_
#define SHERPA_ONNX_CSRC_FA_CIADA_SEARCH_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace sherpa_onnx {

// The steps [begin[k], end[k]) in which we look for phone k and for the pause
// before it. The last entry is for the pause after the last phone.
struct FaCiadaBand {
  // The first step for each phone. It never decreases.
  std::vector<int32_t> begin;

  // One past the last step for each phone. It never decreases.
  std::vector<int32_t> end;

  // Row k of the scores has the entries [offset[k], offset[k + 1])
  std::vector<size_t> offset;

  int32_t Width(int32_t k) const { return end[k] - begin[k]; }
};

// Returns a band in which every phone may be anywhere.
FaCiadaBand MakeFullCiadaBand(int32_t num_phones, int32_t num_steps);

// Scores of num_phones phones on num_steps steps of 5 ms.
struct FaCiadaScores {
  // Number of phones in the text
  int32_t num_phones = 0;

  // Number of steps of 5 ms in the recording
  int32_t num_steps = 0;

  // The rows below have only the steps in the band
  FaCiadaBand band;

  // num_phones rows. Phone k-1 changes into phone k at step t.
  std::vector<float> change;

  // num_phones + 1 rows. Phone k-1 ends and a pause starts at step t.
  std::vector<float> to_pause;

  // num_phones rows. A pause ends and phone k starts at step t.
  std::vector<float> from_pause;

  // (num_steps,). Step t is in a pause.
  std::vector<float> pause;
};

// Mean and standard deviation of the logarithm of the length of a phone,
// relative to the median phone length of the recording.
struct FaCiadaPhoneLength {
  // Mean of the logarithm
  float mean = 0;

  // Standard deviation of the logarithm
  float stddev = 1;
};

// Times in steps. They have fractions.
struct FaCiadaPath {
  // Where each phone starts
  std::vector<float> start;

  // Where each phone ends
  std::vector<float> end;
};

// Finds the start and the end of every phone.
//
// An alignment is the list of steps at which one phone changes into the next,
// with an optional pause before and after every word. Its score is the sum of
// the scores of its changes. We do not return the best alignment. Instead, all
// alignments are weighed, and every edge is put at the time that keeps
// most of the weight within 40 ms.
//
// @param scores Scores of the phones.
// @param word_ids word_ids[k] is the index of the word that phone k is in.
// @param lengths The usual length of every phone. It is used only for
//                recordings in which the changes are hard to hear.
// @param path On return, the times of the phones.
// @param num_threads With more than one, two searches run at the same time.
//
// @return Return false if the recording is too short for the phones.
bool SearchCiadaPath(const FaCiadaScores &scores,
                     const std::vector<int32_t> &word_ids,
                     const std::vector<FaCiadaPhoneLength> &lengths,
                     FaCiadaPath *path, int32_t num_threads = 1);

struct FaCiadaChoice {
  // Index of the pronunciation, or -1 for a word without pronunciations
  int32_t pronunciation = -1;

  // The first row in which the word is said
  int32_t begin_row = 0;

  // One past the last row in which the word is said
  int32_t end_row = 0;
};

// Finds which pronunciation of every word is said, with a CTC Viterbi search
// over all of them. The first pronunciation of a word is its usual one. Another
// one must fit the recording clearly better.
//
// @param log_probs Pointer to a matrix of shape (num_rows, vocab_size).
// @param words words[i][j] contains the units of the j-th pronunciation of the
//              i-th word. words[i] is empty if the word is not in the lexicon.
//              Such a word matches anything.
// @param first_phone Columns before it are not phones. Column 0 is the blank.
//
// @return Return one entry per word. It is empty if the recording is too short.
std::vector<FaCiadaChoice> ChooseCiadaPronunciations(
    const float *log_probs, int32_t num_rows, int32_t vocab_size,
    const std::vector<std::vector<std::vector<int32_t>>> &words,
    int32_t first_phone);

// Finds where to look for each phone of a long recording, so that the time and
// the memory of the search do not grow with the square of its length. Only the
// phones next to a long pause get a wide range.
//
// @param phones phones[k] tells where the speech model has phone k.
// @param num_steps Number of steps of the recording.
// @param margin Number of steps to add on both sides.
FaCiadaBand MakeCiadaBand(const std::vector<FaCiadaChoice> &phones,
                          int32_t num_steps, int32_t margin);

// Whether every phone is well inside the band, so that a wider band would not
// change the path.
bool IsInsideBand(const FaCiadaPath &path, const FaCiadaBand &band,
                  int32_t num_steps);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FA_CIADA_SEARCH_H_
