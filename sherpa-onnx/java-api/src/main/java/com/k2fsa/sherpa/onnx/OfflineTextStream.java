// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

/** A reusable request stream that owns source text, options, and its result. */
public class OfflineTextStream {
  long ptr;

  OfflineTextStream(long ptr) {
    if (ptr == 0) {
      throw new IllegalArgumentException("Failed to create native OfflineTextStream");
    }
    this.ptr = ptr;
  }

  /** Replace source text and clear any previous translation result. */
  public void setSourceText(String text) {
    setSourceTextImpl(ptr, text);
  }

  /** Return the source text currently owned by this stream. */
  public String getSourceText() {
    return getSourceTextImpl(ptr);
  }

  /** Set a string-valued option that overrides the translator config. */
  public void setOption(String key, String value) {
    setOptionImpl(ptr, key, value);
  }

  /** Return whether an option was explicitly assigned. */
  public boolean hasOption(String key) {
    return hasOptionImpl(ptr, key);
  }

  /** Return an option value, or an empty string when it was not assigned. */
  public String getOption(String key) {
    return getOptionImpl(ptr, key);
  }

  /** Return an owned snapshot of the translation result. */
  public OfflineTranslationResult getResult() {
    return getResultImpl(ptr);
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

  private native void setSourceTextImpl(long ptr, String text);

  private native String getSourceTextImpl(long ptr);

  private native void setOptionImpl(long ptr, String key, String value);

  private native boolean hasOptionImpl(long ptr, String key);

  private native String getOptionImpl(long ptr, String key);

  private native OfflineTranslationResult getResultImpl(long ptr);

  private native void delete(long ptr);
}
