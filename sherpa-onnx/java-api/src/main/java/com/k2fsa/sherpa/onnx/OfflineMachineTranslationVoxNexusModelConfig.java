// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineMachineTranslationVoxNexusModelConfig {
  private final String encoder;
  private final String decoder;
  private final String tokenizer;

  private OfflineMachineTranslationVoxNexusModelConfig(Builder builder) {
    this.encoder = builder.encoder;
    this.decoder = builder.decoder;
    this.tokenizer = builder.tokenizer;
  }

  public static Builder builder() {
    return new Builder();
  }

  public String getEncoder() {
    return encoder;
  }

  public String getDecoder() {
    return decoder;
  }

  public String getTokenizer() {
    return tokenizer;
  }

  public static class Builder {
    private String encoder = "";
    private String decoder = "";
    private String tokenizer = "";

    public OfflineMachineTranslationVoxNexusModelConfig build() {
      return new OfflineMachineTranslationVoxNexusModelConfig(this);
    }

    public Builder setEncoder(String encoder) {
      this.encoder = encoder;
      return this;
    }

    public Builder setDecoder(String decoder) {
      this.decoder = decoder;
      return this;
    }

    public Builder setTokenizer(String tokenizer) {
      this.tokenizer = tokenizer;
      return this;
    }
  }
}
