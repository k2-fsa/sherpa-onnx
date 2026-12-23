// Copyright (c)  2026  Xiaomi Corporation
import 'dart:ffi';
import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';

/// Decoding graph for CTC models.
///
/// It is read-only, so many streams can share it. Each stream created with it
/// keeps the native graph alive, so you can free this object before the
/// streams.
class CtcGraph {
  CtcGraph.fromPtr({required this.ptr});

  /// Load an `H.fst`, `HL.fst`, or `HLG.fst`. An [Exception] is thrown if it
  /// cannot be read.
  ///
  /// The user has to call [free] to avoid memory leak.
  factory CtcGraph(String filename) {
    if (SherpaOnnxBindings.createCtcGraph == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final pFilename = filename.toNativeUtf8();
    final ptr = SherpaOnnxBindings.createCtcGraph?.call(pFilename) ?? nullptr;
    calloc.free(pFilename);

    if (ptr == nullptr) {
      throw Exception("Failed to read the decoding graph '$filename'");
    }

    return CtcGraph.fromPtr(ptr: ptr);
  }

  /// Release the native graph.
  void free() {
    if (SherpaOnnxBindings.destroyCtcGraph == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyCtcGraph?.call(ptr);
    ptr = nullptr;
  }

  Pointer<SherpaOnnxCtcGraph> ptr;
}
