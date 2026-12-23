// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineMachineTranslationModelConfig {
  private final OfflineMachineTranslationVoxNexusModelConfig voxnexus;
  private final int numThreads;
  private final String provider;
  private final boolean debug;

  private OfflineMachineTranslationModelConfig(Builder builder) {
    this.voxnexus = builder.voxnexus;
    this.numThreads = builder.numThreads;
    this.provider = builder.provider;
    this.debug = builder.debug;
  }

  public static Builder builder() {
    return new Builder();
  }

  public OfflineMachineTranslationVoxNexusModelConfig getVoxnexus() {
    return voxnexus;
  }

  public int getNumThreads() {
    return numThreads;
  }

  public String getProvider() {
    return provider;
  }

  public boolean isDebug() {
    return debug;
  }

  public static class Builder {
    private OfflineMachineTranslationVoxNexusModelConfig voxnexus =
        OfflineMachineTranslationVoxNexusModelConfig.builder().build();
    private int numThreads = 1;
    private String provider = "cpu";
    private boolean debug = false;

    public OfflineMachineTranslationModelConfig build() {
      return new OfflineMachineTranslationModelConfig(this);
    }

    public Builder setVoxnexus(OfflineMachineTranslationVoxNexusModelConfig voxnexus) {
      this.voxnexus = voxnexus;
      return this;
    }

    public Builder setNumThreads(int numThreads) {
      this.numThreads = numThreads;
      return this;
    }

    public Builder setProvider(String provider) {
      this.provider = provider;
      return this;
    }

    public Builder setDebug(boolean debug) {
      this.debug = debug;
      return this;
    }
  }
}
