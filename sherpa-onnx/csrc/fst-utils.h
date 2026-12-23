// sherpa-onnx/csrc/fst-utils.h
//
// Copyright (c)  2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FST_UTILS_H_
#define SHERPA_ONNX_CSRC_FST_UTILS_H_

#include <memory>
#include <string>
#include <vector>

#include "fst/fstlib.h"

namespace sherpa_onnx {

fst::Fst<fst::StdArc> *ReadGraph(const std::string &filename);

/** Read a decoding graph that streams of a CTC model can share.
 *
 *  @param filename Path to an H.fst, HL.fst, or HLG.fst.
 *
 *  @return Return nullptr if the file cannot be read as a graph or the graph
 *          has no start state. It does not throw. It does not check that the
 *          arcs are valid.
 */
std::shared_ptr<const fst::Fst<fst::StdArc>> ReadCtcGraph(
    const std::string &filename);

std::vector<std::unique_ptr<fst::StdConstFst>> ReadFstsFromFar(
    const std::vector<char> &buffer);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FST_UTILS_H_
