// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

/** Receives each decoded chunk; return zero to stop before the next chunk. */
@FunctionalInterface
public interface OfflineTranslationCallback {
  /** Return zero to stop before the next source chunk; nonzero continues. */
  int onChunk(OfflineTranslationChunkResult result, float progress);
}
