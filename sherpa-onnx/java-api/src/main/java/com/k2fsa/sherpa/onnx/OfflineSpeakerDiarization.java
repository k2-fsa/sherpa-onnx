// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineSpeakerDiarization implements AutoCloseable {
    private long ptr = 0;

    public OfflineSpeakerDiarization(OfflineSpeakerDiarizationConfig config) {
        LibraryLoader.maybeLoad();
        ptr = newFromFile(config);
        if (ptr == 0) {
            throw new IllegalArgumentException("Invalid OfflineSpeakerDiarizationConfig: failed to create native OfflineSpeakerDiarization");
        }
    }

    public int getSampleRate() {
        return getSampleRate(ptr);
    }

    // Only config.clustering is used. All other fields are ignored
    public void setConfig(OfflineSpeakerDiarizationConfig config) {
        setConfig(ptr, config);
    }

    public OfflineSpeakerDiarizationSegment[] process(float[] samples) {
        return process(ptr, samples);
    }

    public OfflineSpeakerDiarizationSegment[] processWithCallback(float[] samples, OfflineSpeakerDiarizationCallback callback) {
        return processWithCallback(ptr, samples, callback, 0);
    }

    public OfflineSpeakerDiarizationSegment[] processWithCallback(float[] samples, OfflineSpeakerDiarizationCallback callback, long arg) {
        return processWithCallback(ptr, samples, callback, arg);
    }

    // You'd better call it manually if it is not used anymore
    public void release() {
        if (this.ptr == 0) {
            return;
        }
        delete(this.ptr);
        this.ptr = 0;
    }

    @Override
    public void close() {
        release();
    }

    private native int getSampleRate(long ptr);

    private native void delete(long ptr);

    private native long newFromFile(OfflineSpeakerDiarizationConfig config);

    private native void setConfig(long ptr, OfflineSpeakerDiarizationConfig config);

    private native OfflineSpeakerDiarizationSegment[] process(long ptr, float[] samples);

    private native OfflineSpeakerDiarizationSegment[] processWithCallback(long ptr, float[] samples, OfflineSpeakerDiarizationCallback callback, long arg);
}
