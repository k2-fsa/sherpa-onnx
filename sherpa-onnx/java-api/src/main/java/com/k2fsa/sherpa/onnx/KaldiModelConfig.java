package com.k2fsa.sherpa.onnx;

/**
 * An exported Vosk ONNX model directory. No separate tokens file is needed.
 * On Android, copy the directory to the filesystem and create the recognizer
 * without an AssetManager.
 */
public class KaldiModelConfig {
    private final String modelDir;

    private KaldiModelConfig(Builder builder) {
        this.modelDir = builder.modelDir;
    }

    public static Builder builder() {
        return new Builder();
    }

    public String getModelDir() {
        return modelDir;
    }

    public static class Builder {
        private String modelDir = "";

        public KaldiModelConfig build() {
            return new KaldiModelConfig(this);
        }

        public Builder setModelDir(String modelDir) {
            this.modelDir = modelDir;
            return this;
        }
    }
}
