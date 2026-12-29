// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

@FunctionalInterface
public interface OfflineSpeakerDiarizationCallback {
    /**
     * @return 0 to continue, non-zero to stop
     */
    Integer invoke(int numProcessedChunks, int numTotalCunks, long arg);
}
