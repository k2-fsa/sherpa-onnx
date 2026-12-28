// sherpa-onnx/csrc/fst-utils.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/fst-utils.h"

#include <exception>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fst/extensions/far/far.h"
#include "kaldifst/csrc/kaldi-fst-io.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

// This function is copied from kaldi.
//
// @param filename Path to a StdVectorFst or StdConstFst graph
// @return The caller should free the returned pointer using `delete` to
//         avoid memory leak.
fst::Fst<fst::StdArc> *ReadGraph(const std::string &filename) {
  // read decoding network FST
  auto is = OpenInputFile(filename, std::ios::binary);
  if (!is.good()) {
    SHERPA_ONNX_LOGE("Could not open decoding-graph FST %s", filename.c_str());
  }

  fst::FstHeader hdr;
  if (!hdr.Read(is, "<unknown>")) {
    SHERPA_ONNX_LOGE("Reading FST: error reading FST header.");
  }

  if (hdr.ArcType() != fst::StdArc::Type()) {
    SHERPA_ONNX_LOGE("FST with arc type %s not supported",
                     hdr.ArcType().c_str());
  }
  fst::FstReadOptions ropts("<unspecified>", &hdr);

  fst::Fst<fst::StdArc> *decode_fst = nullptr;

  if (hdr.FstType() == "vector") {
    decode_fst = fst::VectorFst<fst::StdArc>::Read(is, ropts);
  } else if (hdr.FstType() == "const") {
    decode_fst = fst::ConstFst<fst::StdArc>::Read(is, ropts);
  } else {
    SHERPA_ONNX_LOGE("Reading FST: unsupported FST type: %s",
                     hdr.FstType().c_str());
  }

  if (decode_fst == nullptr) {  // fst code will warn.
    SHERPA_ONNX_LOGE("Error reading FST (after reading header).");
    return nullptr;
  } else {
    return decode_fst;
  }
}

std::shared_ptr<const fst::Fst<fst::StdArc>> ReadCtcGraph(
    const std::string &filename) {
  std::shared_ptr<const fst::Fst<fst::StdArc>> graph;
  try {
    graph.reset(ReadGraph(filename));
  } catch (const std::exception &e) {
    // e.g., OpenFst throws if the number of states in the file is corrupted
    SHERPA_ONNX_LOGE("%s", e.what());
  }

  if (!graph) {
    SHERPA_ONNX_LOGE("Failed to read the decoding graph '%s'",
                     filename.c_str());
    return nullptr;
  }

  if (graph->Start() == fst::kNoStateId) {
    SHERPA_ONNX_LOGE("The decoding graph '%s' has no start state",
                     filename.c_str());
    return nullptr;
  }

  return graph;
}

std::vector<std::unique_ptr<fst::StdConstFst>> ReadFstsFromFar(
    const std::vector<char> &buffer) {
  std::vector<std::unique_ptr<fst::StdConstFst>> ans;

  auto stream = std::make_unique<std::istringstream>(
      std::string(buffer.data(), buffer.size()), std::ios::binary);

  std::unique_ptr<fst::FarReader<fst::StdArc>> reader(
      fst::FarReader<fst::StdArc>::Open(std::move(stream)));
  if (!reader) {
    SHERPA_ONNX_LOGE("Failed to open FAR data");
    SHERPA_ONNX_EXIT(-1);
  }

  for (; !reader->Done(); reader->Next()) {
    ans.emplace_back(fst::CastOrConvertToConstFst(reader->GetFst()->Copy()));
  }

  return ans;
}

}  // namespace sherpa_onnx
