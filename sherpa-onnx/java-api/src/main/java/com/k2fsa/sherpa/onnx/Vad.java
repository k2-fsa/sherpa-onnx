// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

/**
 * Explicit streams share the model but keep their own audio and speech state.
 * Methods without a stream use the detector's private default stream in C++.
 * Do not release the detector or a stream while it is in use.
 */
public class Vad implements AutoCloseable {
    private long ptr = 0;

    public Vad(VadModelConfig config) {
        LibraryLoader.maybeLoad();
        ptr = newFromFile(config);
        if (ptr == 0) {
            throw new IllegalArgumentException("Invalid VadModelConfig: failed to create native Vad");
        }
    }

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

    private long nativePtr() {
        if (ptr == 0) {
            throw new IllegalStateException("Vad has been released");
        }
        return ptr;
    }

    /** Sample rate of segment samples and start offsets, in Hz. */
    public int getSampleRate() {
        return sampleRate(nativePtr());
    }

    /**
     * Feed audio with OnlineStream.acceptWaveform(samples, inputSampleRate).
     * Only use the stream with its creating detector. Release it before the detector.
     */
    public OnlineStream createStream() {
        return new OnlineStream(createStream(nativePtr()));
    }

    /** Whether the stream contains a full model window. */
    public boolean isReady(OnlineStream stream) {
        return isReadyWithStream(nativePtr(), stream.getPtr());
    }

    /** Process one ready window. Drain completed segments before the next call. */
    public void process(OnlineStream stream) {
        processWithStream(nativePtr(), stream.getPtr());
    }

    /** Whether there are no completed segments waiting. */
    public boolean empty(OnlineStream stream) {
        return emptyWithStream(nativePtr(), stream.getPtr());
    }

    /** Whether the last processed window belongs to speech. */
    public boolean isSpeechDetected(OnlineStream stream) {
        return isSpeechDetectedWithStream(nativePtr(), stream.getPtr());
    }

    /** Copy the first queued segment, or return null when empty. */
    public SpeechSegment front(OnlineStream stream) {
        return frontWithStream(nativePtr(), stream.getPtr());
    }

    /** Copy the ongoing speech, or return null if there is none. */
    public SpeechSegment currentSegment(OnlineStream stream) {
        return currentSegmentWithStream(nativePtr(), stream.getPtr());
    }

    /** Remove the first completed segment, if any. */
    public void pop(OnlineStream stream) {
        popWithStream(nativePtr(), stream.getPtr());
    }

    /** Discard completed segments without resetting ongoing speech. */
    public void clear(OnlineStream stream) {
        clearWithStream(nativePtr(), stream.getPtr());
    }

    /** Reset the stream before starting another recording. */
    public void reset(OnlineStream stream) {
        resetWithStream(nativePtr(), stream.getPtr());
    }

    /** Finish input and process the tail. Drain remaining segments, then reset before reuse. */
    public void flush(OnlineStream stream) {
        flushWithStream(nativePtr(), stream.getPtr());
    }

    public void acceptWaveform(float[] samples) {
        acceptWaveform(nativePtr(), samples);
    }

    public float compute(float[] samples) {
        return compute(nativePtr(), samples);
    }

    public boolean empty() {
        return empty(nativePtr());
    }

    public void pop() {
        pop(nativePtr());
    }

    public void clear() {
        clear(nativePtr());
    }

    public void reset() {
        reset(nativePtr());
    }

    public void flush() {
        flush(nativePtr());
    }

    public SpeechSegment front() {
        return front(nativePtr());
    }

    public boolean isSpeechDetected() {
        return isSpeechDetected(nativePtr());
    }

    private native int sampleRate(long ptr);

    private native long createStream(long ptr);

    private native boolean isReadyWithStream(long ptr, long streamPtr);

    private native void processWithStream(long ptr, long streamPtr);

    private native boolean emptyWithStream(long ptr, long streamPtr);

    private native boolean isSpeechDetectedWithStream(long ptr, long streamPtr);

    private native SpeechSegment frontWithStream(long ptr, long streamPtr);

    private native SpeechSegment currentSegmentWithStream(long ptr, long streamPtr);

    private native void popWithStream(long ptr, long streamPtr);

    private native void clearWithStream(long ptr, long streamPtr);

    private native void resetWithStream(long ptr, long streamPtr);

    private native void flushWithStream(long ptr, long streamPtr);

    private native void delete(long ptr);

    private native long newFromFile(VadModelConfig config);

    private native void acceptWaveform(long ptr, float[] samples);

    private native float compute(long ptr, float[] samples);

    private native boolean empty(long ptr);

    private native void pop(long ptr);

    private native void clear(long ptr);

    private native SpeechSegment front(long ptr);

    private native boolean isSpeechDetected(long ptr);

    private native void reset(long ptr);

    private native void flush(long ptr);
}
