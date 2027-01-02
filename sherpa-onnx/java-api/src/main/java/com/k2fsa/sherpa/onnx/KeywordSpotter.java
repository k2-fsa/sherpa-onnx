// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class KeywordSpotter implements AutoCloseable {
    private long ptr = 0;

    public KeywordSpotter(KeywordSpotterConfig config) {
        LibraryLoader.maybeLoad();
        ptr = newFromFile(config);
        if (ptr == 0) {
            throw new IllegalArgumentException("Invalid KeywordSpotterConfig: failed to create native KeywordSpotter");
        }
    }

    public OnlineStream createStream(String keywords) {
        long p = createStream(ptr, keywords);
        if (p == 0) {
            throw new IllegalArgumentException("Failed to create keyword stream");
        }
        return new OnlineStream(p);
    }

    public OnlineStream createStream() {
        return createStream("");
    }

    public void decode(OnlineStream s) {
        decode(ptr, s.getPtr());
    }

    public void reset(OnlineStream s) {
        reset(ptr, s.getPtr());
    }

    public boolean isReady(OnlineStream s) {
        return isReady(ptr, s.getPtr());
    }

    public KeywordSpotterResult getResult(OnlineStream s) {
        return getResult(ptr, s.getPtr());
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

    private native long newFromFile(KeywordSpotterConfig config);

    private native void delete(long ptr);

    private native long createStream(long ptr, String keywords);

    private native void decode(long ptr, long streamPtr);

    private native void reset(long ptr, long streamPtr);

    private native boolean isReady(long ptr, long streamPtr);

    private native KeywordSpotterResult getResult(long ptr, long streamPtr);
}
