// sherpa-onnx/csrc/fast-clustering-config.h
//
// Copyright (c)  2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FAST_CLUSTERING_CONFIG_H_
#define SHERPA_ONNX_CSRC_FAST_CLUSTERING_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct FastClusteringConfig {
  // If greater than 0, then threshold is ignored.
  //
  // We strongly recommend that you set it if you know the number of clusters
  // in advance
  //
  // If it is larger than the number of points to cluster, then each point gets
  // its own cluster.
  int32_t num_clusters = -1;

  // distance threshold.
  //
  // The smaller, the more clusters it will generate.
  // The larger, the fewer clusters it will generate.
  float threshold = 0.5;

  // When true, we compute the confidence value for every clustered
  // embedding and surface it on each returned diarization segment.
  bool compute_confidence = false;

  FastClusteringConfig() = default;

  FastClusteringConfig(int32_t num_clusters, float threshold,
                       bool compute_confidence = false)
      : num_clusters(num_clusters),
        threshold(threshold),
        compute_confidence(compute_confidence) {}

  std::string ToString() const;

  void Register(ParseOptions *po);
  bool Validate() const;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_FAST_CLUSTERING_CONFIG_H_
