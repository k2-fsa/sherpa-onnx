// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineMachineTranslation {
  private long ptr;

  public OfflineMachineTranslation(OfflineMachineTranslationConfig config) {
    LibraryLoader.maybeLoad();
    ptr = newFromFile(config);
    if (ptr == 0) {
      throw new IllegalArgumentException(
          "Invalid OfflineMachineTranslationConfig: failed to create native translator");
    }
  }

  /** Create an empty stream for one translation request. */
  public OfflineTextStream createStream() {
    return new OfflineTextStream(createStreamImpl(ptr));
  }

  /** Translate a stream synchronously and return a copied result. */
  public OfflineTranslationResult translateStream(OfflineTextStream stream) {
    return translateStream(stream, null);
  }

  /**
   * Translate source text in chunks. The callback runs synchronously after each decoded chunk and
   * returns zero to stop before the next chunk. Do not release or reuse the translator or stream
   * from the callback.
   */
  public OfflineTranslationResult translateStream(
      OfflineTextStream stream, OfflineTranslationCallback callback) {
    return translateStreamImpl(ptr, stream.ptr, callback);
  }

  public void release() {
    if (ptr != 0) {
      delete(ptr);
      ptr = 0;
    }
  }

  @Override
  protected void finalize() throws Throwable {
    try {
      release();
    } finally {
      super.finalize();
    }
  }

  private native long newFromFile(OfflineMachineTranslationConfig config);

  private native long createStreamImpl(long ptr);

  private native OfflineTranslationResult translateStreamImpl(
      long ptr, long streamPtr, OfflineTranslationCallback callback);

  private native void delete(long ptr);
}
