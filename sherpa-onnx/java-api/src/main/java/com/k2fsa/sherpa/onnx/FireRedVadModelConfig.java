// Copyright 2027 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class FireRedVadModelConfig {
    private final String model;
    private final float threshold;
    private final float minSilenceDuration;
    private final float minSpeechDuration;
    private final float maxSpeechDuration;

    private FireRedVadModelConfig(Builder builder) {
        this.model = builder.model;
        this.threshold = builder.threshold;
        this.minSilenceDuration = builder.minSilenceDuration;
        this.minSpeechDuration = builder.minSpeechDuration;
        this.maxSpeechDuration = builder.maxSpeechDuration;
    }

    public static Builder builder() {
        return new Builder();
    }

    public String getModel() {
        return model;
    }

    public float getThreshold() {
        return threshold;
    }

    public float getMinSilenceDuration() {
        return minSilenceDuration;
    }

    public float getMinSpeechDuration() {
        return minSpeechDuration;
    }

    public float getMaxSpeechDuration() {
        return maxSpeechDuration;
    }

    public static class Builder {
        private String model = "";
        private float threshold = 0.5f;
        private float minSilenceDuration = 0.25f;
        private float minSpeechDuration = 0.25f;
        private float maxSpeechDuration = 20.0f;

        public FireRedVadModelConfig build() {
            return new FireRedVadModelConfig(this);
        }

        public Builder setModel(String model) {
            this.model = model;
            return this;
        }

        public Builder setThreshold(float threshold) {
            this.threshold = threshold;
            return this;
        }

        public Builder setMinSilenceDuration(float minSilenceDuration) {
            this.minSilenceDuration = minSilenceDuration;
            return this;
        }

        public Builder setMinSpeechDuration(float minSpeechDuration) {
            this.minSpeechDuration = minSpeechDuration;
            return this;
        }

        public Builder setMaxSpeechDuration(float maxSpeechDuration) {
            this.maxSpeechDuration = maxSpeechDuration;
            return this;
        }
    }
}
