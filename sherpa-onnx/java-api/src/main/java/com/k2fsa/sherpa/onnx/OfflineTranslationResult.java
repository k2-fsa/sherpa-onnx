// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

import java.util.List;

/** Accumulated output and completion status for one translation request. */
public class OfflineTranslationResult {
  private final String text;
  private final String sourceLanguage;
  private final String targetLanguage;
  private final List<OfflineTranslationChunkResult> chunks;
  private final long inputTokens;
  private final long generatedTokens;
  private final boolean complete;
  private final boolean cancelled;
  private final String error;

  public OfflineTranslationResult(
      String text,
      String sourceLanguage,
      String targetLanguage,
      List<OfflineTranslationChunkResult> chunks,
      long inputTokens,
      long generatedTokens,
      boolean complete,
      boolean cancelled,
      String error) {
    this.text = text;
    this.sourceLanguage = sourceLanguage;
    this.targetLanguage = targetLanguage;
    this.chunks = chunks;
    this.inputTokens = inputTokens;
    this.generatedTokens = generatedTokens;
    this.complete = complete;
    this.cancelled = cancelled;
    this.error = error;
  }

  public String getText() {
    return text;
  }

  public String getSourceLanguage() {
    return sourceLanguage;
  }

  public String getTargetLanguage() {
    return targetLanguage;
  }

  public List<OfflineTranslationChunkResult> getChunks() {
    return chunks;
  }

  public long getInputTokens() {
    return inputTokens;
  }

  public long getGeneratedTokens() {
    return generatedTokens;
  }

  public boolean isComplete() {
    return complete;
  }

  public boolean isCancelled() {
    return cancelled;
  }

  public String getError() {
    return error;
  }
}
