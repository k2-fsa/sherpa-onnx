// Copyright 2026 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

/**
 * Decoding graph for CTC models.
 *
 * <p>It is read-only, so many streams can share it. Each stream created with it keeps the native
 * graph alive, so you can release this object before the streams.
 *
 * @see OnlineRecognizer#createStream(CtcGraph)
 */
public class CtcGraph {
    private long ptr = 0;

    /**
     * Load a decoding graph.
     *
     * @param filename Path to an H.fst, HL.fst, or HLG.fst
     * @throws IllegalArgumentException if the file cannot be read
     */
    public CtcGraph(String filename) {
        LibraryLoader.maybeLoad();
        ptr = newFromFile(filename);
        if (ptr == 0) {
            throw new IllegalArgumentException("Failed to read the decoding graph '" + filename + "'");
        }
    }

    public long getPtr() {
        return ptr;
    }

    public void release() {
        if (this.ptr == 0) {
            return;
        }
        delete(this.ptr);
        this.ptr = 0;
    }

    @Override
    protected void finalize() throws Throwable {
        release();
        super.finalize();
    }

    private native long newFromFile(String filename);

    private native void delete(long ptr);
}
