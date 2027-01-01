// Copyright 2022-2023 by zhaoming
// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OnlineStream {
    private long ptr = 0;

    public OnlineStream() {
        LibraryLoader.maybeLoad();
        this.ptr = 0;
    }

    public OnlineStream(long ptr) {
        this.ptr = ptr;
    }

    public long getPtr() {
        return ptr;
    }

    public void setPtr(long ptr) {
        this.ptr = ptr;
    }

    public void acceptWaveform(float[] samples, int sampleRate) {
        if (ptr == 0) {
            throw new IllegalStateException("OnlineStream has no native stream");
        }
        acceptWaveform(this.ptr, samples, sampleRate);
    }

    public void inputFinished() {
        inputFinished(this.ptr);
    }

    public void setOption(String key, String value) {
        setOption(this.ptr, key, value);
    }

    public String getOption(String key) {
        return getOption(this.ptr, key);
    }

    public boolean hasOption(String key) {
        return hasOption(this.ptr, key);
    }

    public void release() {
        close();
    }
    
    public void close() {
      // stream object must be release after used
      if (this.ptr == 0) {
          return;
      }
      delete(this.ptr);
      this.ptr = 0;
    }
    
    @Override
    protected void finalize() throws Throwable {
        close();
        super.finalize();
    }

    private native void acceptWaveform(long ptr, float[] samples, int sampleRate);

    private native void inputFinished(long ptr);

    private native void setOption(long ptr, String key, String value);

    private native String getOption(long ptr, String key);

    private native boolean hasOption(long ptr, String key);

    private native void delete(long ptr);
}