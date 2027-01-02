// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineRecognizer implements AutoCloseable {
    private long ptr = 0;
    private final OfflineRecognizerConfig config;

    public OfflineRecognizer(OfflineRecognizerConfig config) {
        LibraryLoader.maybeLoad();
        ptr = newFromFile(config);
        if (ptr == 0) {
            throw new IllegalArgumentException("Invalid OfflineRecognizerConfig: failed to create native OfflineRecognizer");
        }

        this.config = config;
    }

    public void setConfig(OfflineRecognizerConfig config) {
        setConfig(ptr, config);
        // we don't update this.config
    }

    public OfflineRecognizerConfig getConfig() {
        return config;
    }

    public void decode(OfflineStream s) {
        decode(ptr, s.getPtr());
    }

    public void decode(OfflineStream[] ss) {
        long[] streamPtrs = new long[ss.length];
        for (int i = 0; i < ss.length; ++i) {
            streamPtrs[i] = ss[i].getPtr();
        }
        decodeStreams(ptr, streamPtrs);
    }

    public OfflineStream createStream() {
        long p = createStream(ptr);
        return new OfflineStream(p);
    }

    public OfflineStream createStream(String hotwords) {
        long p = createStreamWithHotwords(ptr, hotwords);
        return new OfflineStream(p);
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

    public OfflineRecognizerResult getResult(OfflineStream s) {
        return getResult(s.getPtr());
    }

    private native void delete(long ptr);

    private native long newFromFile(OfflineRecognizerConfig config);

    private native long createStream(long ptr);

    private native long createStreamWithHotwords(long ptr, String hotwords);

    private native void decode(long ptr, long streamPtr);

    private native void setConfig(long ptr, OfflineRecognizerConfig config);

    private native void decodeStreams(long ptr, long[] streamPtrs);

    private native OfflineRecognizerResult getResult(long streamPtr);
}
