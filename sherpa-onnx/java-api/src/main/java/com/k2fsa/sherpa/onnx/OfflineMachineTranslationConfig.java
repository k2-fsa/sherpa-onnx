// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineMachineTranslationConfig {
  private final OfflineMachineTranslationModelConfig model;
  private final String sourceLanguage;
  private final String targetLanguage;
  private final int maxSourceTokens;
  private final int maxNewTokens;
  private final boolean splitText;

  private OfflineMachineTranslationConfig(Builder builder) {
    this.model = builder.model;
    this.sourceLanguage = builder.sourceLanguage;
    this.targetLanguage = builder.targetLanguage;
    this.maxSourceTokens = builder.maxSourceTokens;
    this.maxNewTokens = builder.maxNewTokens;
    this.splitText = builder.splitText;
  }

  public static Builder builder() {
    return new Builder();
  }

  public OfflineMachineTranslationModelConfig getModel() {
    return model;
  }

  public String getSourceLanguage() {
    return sourceLanguage;
  }

  public String getTargetLanguage() {
    return targetLanguage;
  }

  public int getMaxSourceTokens() {
    return maxSourceTokens;
  }

  public int getMaxNewTokens() {
    return maxNewTokens;
  }

  public boolean isSplitText() {
    return splitText;
  }

  public static class Builder {
    private OfflineMachineTranslationModelConfig model =
        OfflineMachineTranslationModelConfig.builder().build();
    private String sourceLanguage = "";
    private String targetLanguage = "";
    private int maxSourceTokens = 64;
    private int maxNewTokens = 128;
    private boolean splitText = true;

    public OfflineMachineTranslationConfig build() {
      return new OfflineMachineTranslationConfig(this);
    }

    public Builder setModel(OfflineMachineTranslationModelConfig model) {
      this.model = model;
      return this;
    }

    public Builder setSourceLanguage(String sourceLanguage) {
      this.sourceLanguage = sourceLanguage;
      return this;
    }

    public Builder setTargetLanguage(String targetLanguage) {
      this.targetLanguage = targetLanguage;
      return this;
    }

    public Builder setMaxSourceTokens(int maxSourceTokens) {
      this.maxSourceTokens = maxSourceTokens;
      return this;
    }

    public Builder setMaxNewTokens(int maxNewTokens) {
      this.maxNewTokens = maxNewTokens;
      return this;
    }

    public Builder setSplitText(boolean splitText) {
      this.splitText = splitText;
      return this;
    }
  }
}
