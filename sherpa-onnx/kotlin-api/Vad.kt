// Copyright (c)  2023  Xiaomi Corporation
package com.k2fsa.sherpa.onnx

import android.content.res.AssetManager

data class SileroVadModelConfig(
    var model: String = "",
    var threshold: Float = 0.5F,
    var minSilenceDuration: Float = 0.25F,
    var minSpeechDuration: Float = 0.25F,
    var windowSize: Int = 512,
    var maxSpeechDuration: Float = 5.0F,
)

data class TenVadModelConfig(
    var model: String = "",
    var threshold: Float = 0.5F,
    var minSilenceDuration: Float = 0.25F,
    var minSpeechDuration: Float = 0.25F,
    var windowSize: Int = 256,
    var maxSpeechDuration: Float = 5.0F,
)

data class FireRedVadModelConfig(
    var model: String = "",
    var threshold: Float = 0.5F,
    var minSilenceDuration: Float = 0.25F,
    var minSpeechDuration: Float = 0.25F,
    var maxSpeechDuration: Float = 20.0F,
)

data class VadModelConfig(
    var sileroVadModelConfig: SileroVadModelConfig = SileroVadModelConfig(),
    var tenVadModelConfig: TenVadModelConfig = TenVadModelConfig(),
    var fireRedVadModelConfig: FireRedVadModelConfig = FireRedVadModelConfig(),
    var sampleRate: Int = 16000,
    var numThreads: Int = 1,
    var provider: String = "cpu",
    var debug: Boolean = false,
)

class SpeechSegment(val start: Long, val samples: FloatArray)

class Vad(
    assetManager: AssetManager? = null,
    var config: VadModelConfig,
) {
    private var ptr: Long

    init {
        if (assetManager != null) {
            ptr = newFromAsset(assetManager, config)
        } else {
            ptr = newFromFile(config)
        }
        require(ptr != 0L) {
            "Invalid VadConfig: failed to create native Vad"
        }
    }

    protected fun finalize() {
        if (ptr != 0L) {
            delete(ptr)
            ptr = 0
        }
    }

    fun release() = finalize()

    fun compute(samples: FloatArray): Float = compute(ptr, samples)


    fun acceptWaveform(samples: FloatArray) = acceptWaveform(ptr, samples)

    fun empty(): Boolean = empty(ptr)
    fun pop() = pop(ptr)

    fun front(): SpeechSegment {
        return front(ptr)
    }

    fun clear() = clear(ptr)

    fun isSpeechDetected(): Boolean = isSpeechDetected(ptr)

    fun reset() = reset(ptr)

    fun flush() = flush(ptr)

    // Stream-based API. One detector owns the streams; each stream carries its
    // own audio and its own VAD state, so several recordings can be processed
    // with a single detector.
    fun getSampleRate(): Int = sampleRate(ptr)

    fun createStream(): OnlineStream = OnlineStream(createStream(ptr))

    fun isReady(stream: OnlineStream): Boolean = isReadyWithStream(ptr, stream.ptr)

    fun process(stream: OnlineStream) = processWithStream(ptr, stream.ptr)

    fun empty(stream: OnlineStream): Boolean = emptyWithStream(ptr, stream.ptr)

    fun isSpeechDetected(stream: OnlineStream): Boolean =
        isSpeechDetectedWithStream(ptr, stream.ptr)

    fun front(stream: OnlineStream): SpeechSegment? = frontWithStream(ptr, stream.ptr)

    fun currentSegment(stream: OnlineStream): SpeechSegment? =
        currentSegmentWithStream(ptr, stream.ptr)

    fun pop(stream: OnlineStream) = popWithStream(ptr, stream.ptr)

    fun clear(stream: OnlineStream) = clearWithStream(ptr, stream.ptr)

    fun reset(stream: OnlineStream) = resetWithStream(ptr, stream.ptr)

    fun flush(stream: OnlineStream) = flushWithStream(ptr, stream.ptr)

    private external fun delete(ptr: Long)

    private external fun newFromAsset(
        assetManager: AssetManager,
        config: VadModelConfig,
    ): Long

    private external fun newFromFile(
        config: VadModelConfig,
    ): Long

    private external fun acceptWaveform(ptr: Long, samples: FloatArray)
    private external fun compute(ptr: Long, samples: FloatArray): Float

    private external fun empty(ptr: Long): Boolean
    private external fun pop(ptr: Long)
    private external fun clear(ptr: Long)
    private external fun front(ptr: Long): SpeechSegment
    private external fun isSpeechDetected(ptr: Long): Boolean
    private external fun reset(ptr: Long)
    private external fun flush(ptr: Long)

    private external fun sampleRate(ptr: Long): Int

    private external fun createStream(ptr: Long): Long

    private external fun isReadyWithStream(ptr: Long, streamPtr: Long): Boolean

    private external fun processWithStream(ptr: Long, streamPtr: Long)

    private external fun emptyWithStream(ptr: Long, streamPtr: Long): Boolean

    private external fun isSpeechDetectedWithStream(ptr: Long, streamPtr: Long): Boolean

    private external fun frontWithStream(ptr: Long, streamPtr: Long): SpeechSegment?

    private external fun currentSegmentWithStream(
        ptr: Long,
        streamPtr: Long,
    ): SpeechSegment?

    private external fun popWithStream(ptr: Long, streamPtr: Long)

    private external fun clearWithStream(ptr: Long, streamPtr: Long)

    private external fun resetWithStream(ptr: Long, streamPtr: Long)

    private external fun flushWithStream(ptr: Long, streamPtr: Long)

    companion object {
        init {
            System.loadLibrary("sherpa-onnx-jni")
        }
    }
}

// Please visit
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
// to download silero_vad.onnx
// and put it inside the assets/
// directory
//
// For ten-vad, please use
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
//
fun getVadModelConfig(type: Int): VadModelConfig? {
    when (type) {
        0 -> {
            return VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = "silero_vad.onnx",
                    threshold = 0.5F,
                    minSilenceDuration = 0.25F,
                    minSpeechDuration = 0.25F,
                    windowSize = 512,
                ),
                sampleRate = 16000,
                numThreads = 1,
                provider = "cpu",
            )
        }

        1 -> {
            return VadModelConfig(
                tenVadModelConfig = TenVadModelConfig(
                    model = "ten-vad.onnx",
                    threshold = 0.5F,
                    minSilenceDuration = 0.25F,
                    minSpeechDuration = 0.25F,
                    windowSize = 256,
                ),
                sampleRate = 16000,
                numThreads = 1,
                provider = "cpu",
            )
        }

        2 -> {
            return VadModelConfig(
                fireRedVadModelConfig = FireRedVadModelConfig(
                    model = "fire_red_vad.onnx",
                    threshold = 0.5F,
                    minSilenceDuration = 0.25F,
                    minSpeechDuration = 0.25F,
                    maxSpeechDuration = 20.0F,
                ),
                sampleRate = 16000,
                numThreads = 1,
                provider = "cpu",
            )
        }
    }
    return null
}
