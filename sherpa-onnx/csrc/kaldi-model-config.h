// sherpa-onnx/csrc/kaldi-model-config.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_KALDI_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

// Config of an exported kaldi nnet3 model (scripts/vosk output: the
// original vosk model dir layout with the ONNX acoustic model added).
// Just the model directory: every other setting is read from the dir
// at load time.  Expected layout ([required]/[optional] per file):
//
//   model_dir/
//   |-- am/
//   |   |-- final.onnx           [required*] float32 acoustic model.
//   |   |                        Inputs: "features" [1, T, F],
//   |   |                        "ivector" [1, T, S], and "state"
//   |   |                        [1, state_rows, state_dim] for
//   |   |                        recurrent nets; output "log_probs"
//   |   |                        [1, ceil(T/factor), num_pdfs] (+
//   |   |                        "state_out").  The dims and the
//   |   |                        receptive field are in the ONNX
//   |   |                        metadata_props (see
//   |   |                        KaldiModelMetaData).
//   |   |                        * may be replaced by the int8 file
//   |   |-- final.int8.onnx      [optional] used INSTEAD of
//   |   |                        final.onnx when present
//   |   `-- transition_model.mdl [required] kaldi TransitionModel
//   |                            (the HMM half of final.mdl)
//   |-- conf/
//   |   |-- model.conf           [optional] kaldi "--key=value"
//   |   |                        options: --beam, --max-active,
//   |   |                        --min-active, --lattice-beam,
//   |   |                        --acoustic-scale,
//   |   |                        --frames-per-chunk.  kaldi defaults
//   |   |                        when absent
//   |   `-- mfcc.conf            [optional] feature options:
//   |                            --use-energy, --sample-frequency,
//   |                            --num-mel-bins, --num-ceps,
//   |                            --low-freq, --high-freq.  extractor
//   |                            defaults when absent
//   |-- ivector/
//   |   |-- final.ie             [required] i-vector extractor
//   |   |-- final.dubm           [required] UBM (DiagGmm)
//   |   |-- final.mat            [required] LDA matrix
//   |   |-- global_cmvn.stats    [required] global CMVN stats
//   |   |-- splice.conf          [optional] --left-context/
//   |   |                        --right-context (default 4/4)
//   |   `-- online_cmvn.conf     [optional] running-CMVN options
//   |                            (--cmn-window, --speaker-frames,
//   |                            --global-frames, --norm-means,
//   |                            --norm-vars)
//   `-- graph/
//       |-- HCLG.fst             [required*] materialized decoding
//       |                        graph (big models)
//       |                        * or the lgraph trio below
//       |-- HCLr.fst             [required] lgraph models: composed
//       |-- Gr.fst               [required] lazily as HCLr o Gr at
//       |                        load time
//       |-- disambig_tid.int     [required] disambiguation tids
//       `-- words.txt            [optional] fallback word symbols,
//                                used only when the graph FST has no
//                                embedded output symbol table
//
// Both graph forms keep the word symbols in the graph's embedded
// output symbol table when present (that table is authoritative;
// words.txt is only a fallback).
struct KaldiModelConfig {
  // The model directory described above.
  std::string model_dir;

  KaldiModelConfig() = default;
  explicit KaldiModelConfig(const std::string &model_dir)
      : model_dir(model_dir) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for files given by a resource manager (Android asset
  // manager / OHOS native resource manager): paths are relative to the
  // resource root.  A kaldi model cannot be loaded through a resource
  // manager (its files are read from a directory on the file system), so
  // this always rejects.
  template <typename Manager>
  bool Validate(Manager *mgr) const {
    SHERPA_ONNX_LOGE(
        "Kaldi models are read from a directory on the file system and "
        "cannot be loaded through an asset manager. Please copy the model "
        "directory to the file system and pass its path without an asset "
        "manager.");
    return false;
  }

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_MODEL_CONFIG_H_
