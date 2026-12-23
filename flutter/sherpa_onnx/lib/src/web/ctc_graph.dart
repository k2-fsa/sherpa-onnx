// Copyright (c)  2026  Xiaomi Corporation
// Web stub for the CTC decoding graph. It is not yet implemented, since
// OnlineRecognizer is not yet supported on web.

/// Decoding graph for CTC models.
class CtcGraph {
  CtcGraph.fromPtr({required this.ptr});

  factory CtcGraph(String filename) {
    throw UnsupportedError('CtcGraph is not yet supported on web');
  }

  void free() {}

  dynamic ptr;
}
