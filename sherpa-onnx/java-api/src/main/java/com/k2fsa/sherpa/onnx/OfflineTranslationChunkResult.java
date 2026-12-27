// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

/** One source range and its corresponding translated text. */
public class OfflineTranslationChunkResult {
  private final long sourceBegin;
  private final long sourceEnd;
  private final String sourceText;
  private final String text;
  private final long[] tokenIds;
  private final long inputTokens;
  private final long generatedTokens;
  private final String finishReason;

  public OfflineTranslationChunkResult(
      long sourceBegin,
      long sourceEnd,
      String sourceText,
      String text,
      long[] tokenIds,
      long inputTokens,
      long generatedTokens,
      String finishReason) {
    this.sourceBegin = sourceBegin;
    this.sourceEnd = sourceEnd;
    this.sourceText = sourceText;
    this.text = text;
    this.tokenIds = tokenIds;
    this.inputTokens = inputTokens;
    this.generatedTokens = generatedTokens;
    this.finishReason = finishReason;
  }

  public long getSourceBegin() {
    return sourceBegin;
  }

  public long getSourceEnd() {
    return sourceEnd;
  }

  public String getSourceText() {
    return sourceText;
  }

  public String getText() {
    return text;
  }

  public long[] getTokenIds() {
    return tokenIds;
  }

  public long getInputTokens() {
    return inputTokens;
  }

  public long getGeneratedTokens() {
    return generatedTokens;
  }

  public String getFinishReason() {
    return finishReason;
  }
}
