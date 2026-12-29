// Copyright (c)  2026  Xiaomi Corporation

package com.k2fsa.sherpa.onnx

import android.content.res.AssetManager

/** VoxNexus model files used by offline machine translation.
 *
 * @property encoder Path to the encoder ONNX graph.
 * @property decoder Path to the decoder ONNX graph.
 * @property tokenizer Path to the matching `tokenizer.json` file.
 */
data class OfflineMachineTranslationVoxNexusModelConfig(
    var encoder: String = "",
    var decoder: String = "",
    var tokenizer: String = "",
)

/** Model paths and ONNX Runtime settings for offline machine translation.
 *
 * @property voxnexus VoxNexus model files.
 * @property numThreads ONNX Runtime thread count. Must be positive; default is 1.
 * @property provider Execution provider, such as `cpu` or `nnapi` when available.
 * @property debug Enable model initialization diagnostics.
 */
data class OfflineMachineTranslationModelConfig(
    var voxnexus: OfflineMachineTranslationVoxNexusModelConfig =
        OfflineMachineTranslationVoxNexusModelConfig(),
    var numThreads: Int = 1,
    var provider: String = "cpu",
    var debug: Boolean = false,
)

/** Configuration for one offline machine-translation model.
 *
 * @property model Model paths and execution settings.
 * @property sourceLanguage Source language alias or model language tag.
 * @property targetLanguage Target language alias or model language tag.
 * @property maxSourceTokens Maximum encoder tokens per source chunk, including
 * model prompt and special tokens. Default is 64.
 * @property maxNewTokens Maximum generated tokens per chunk. Default is 128.
 * @property splitText Split long text into chunks when true; reject it when false.
 */
data class OfflineMachineTranslationConfig(
    var model: OfflineMachineTranslationModelConfig =
        OfflineMachineTranslationModelConfig(),
    var sourceLanguage: String = "",
    var targetLanguage: String = "",
    var maxSourceTokens: Int = 64,
    var maxNewTokens: Int = 128,
    var splitText: Boolean = true,
)

/** Result for one source range and its corresponding translated text.
 *
 * [sourceText] is copied from the stream's UTF-8 source range
 * `[sourceBegin, sourceEnd)`, so callers can pair each chunk translation with
 * its source without keeping or slicing the stream text.
 *
 * @property sourceBegin Inclusive UTF-8 byte offset into the original source.
 * @property sourceEnd Exclusive UTF-8 byte offset into the original source.
 * @property sourceText Source text corresponding to [text].
 * @property text Translated UTF-8 text for this chunk.
 * @property tokenIds Generated decoder token IDs.
 * @property inputTokens Encoder input token count, including prompt tokens.
 * @property generatedTokens Number of generated decoder tokens.
 * @property finishReason `eos` when EOS was generated or `max_new_tokens` when
 * the output limit was reached first.
 */
data class OfflineTranslationChunkResult(
    val sourceBegin: Long = 0,
    val sourceEnd: Long = 0,
    val sourceText: String = "",
    val text: String = "",
    val tokenIds: LongArray = LongArray(0),
    val inputTokens: Long = 0,
    val generatedTokens: Long = 0,
    val finishReason: String = "",
)

/** Accumulated output and completion status for one translation request.
 *
 * Inspect [complete], [cancelled], and [error] to distinguish full results
 * from partial output. A chunk can also be incomplete when its generation
 * reaches `maxNewTokens` without producing EOS.
 *
 * @property text Combined target text from all decoded chunks.
 * @property sourceLanguage Resolved source language tag.
 * @property targetLanguage Resolved target language tag.
 * @property chunks Per-chunk results in source order.
 * @property inputTokens Total encoder input token count.
 * @property generatedTokens Total generated decoder token count.
 * @property complete True only when all chunks completed with EOS.
 * @property cancelled True when a callback stopped translation.
 * @property error Error message, or empty when none was reported.
 */
data class OfflineTranslationResult(
    val text: String = "",
    val sourceLanguage: String = "",
    val targetLanguage: String = "",
    val chunks: List<OfflineTranslationChunkResult> = emptyList(),
    val inputTokens: Long = 0,
    val generatedTokens: Long = 0,
    val complete: Boolean = false,
    val cancelled: Boolean = false,
    val error: String = "",
)

/** Called after each decoded chunk; return 0 to stop before the next chunk. */
fun interface OfflineTranslationCallback {
    /**
     * @param result Copied source range/text and its translation, token counts,
     * token IDs, and generation finish reason.
     * @param progress Fraction of source text processed, in `[0, 1]`.
     * @return Zero to stop before the next chunk; nonzero to continue.
     */
    fun onChunk(result: OfflineTranslationChunkResult, progress: Float): Int
}

/** A reusable request containing source text, options, and translation output. */
class OfflineTextStream private constructor(private var ptr: Long) {
    init {
        require(ptr != 0L) { "Failed to create native OfflineTextStream" }
    }

    internal fun getNativePtr(): Long {
        check(ptr != 0L) { "OfflineTextStream has been released" }

        return ptr
    }

    /** Replace the source text and clear the previous translation result. */
    fun setSourceText(text: String) = setSourceTextImpl(ptr, text)

    /** Return the source text currently owned by this stream. */
    fun getSourceText(): String = getSourceTextImpl(ptr)

    /** Set a string-valued option that overrides the translator config. */
    fun setOption(key: String, value: String) = setOptionImpl(ptr, key, value)

    /** Return whether an option was explicitly assigned. */
    fun hasOption(key: String): Boolean = hasOptionImpl(ptr, key)

    /** Return an option value, or an empty string when it was not assigned. */
    fun getOption(key: String): String = getOptionImpl(ptr, key)

    /** Return a copied snapshot of all completed translation chunks. */
    fun getResult(): OfflineTranslationResult = getResultImpl(ptr)

    /** Release the native stream. */
    fun release() {
        if (ptr != 0L) {
            delete(ptr)
            ptr = 0
        }
    }

    protected fun finalize() {
        release()
    }

    private external fun setSourceTextImpl(ptr: Long, text: String)
    private external fun getSourceTextImpl(ptr: Long): String
    private external fun setOptionImpl(ptr: Long, key: String, value: String)
    private external fun hasOptionImpl(ptr: Long, key: String): Boolean
    private external fun getOptionImpl(ptr: Long, key: String): String
    private external fun getResultImpl(ptr: Long): OfflineTranslationResult
    private external fun delete(ptr: Long)

    companion object {
        internal fun create(ptr: Long): OfflineTextStream = OfflineTextStream(ptr)
    }
}

/** Offline machine translation over one or more reusable text streams.
 *
 * Use [assetManager] only when ONNX weights are embedded in the model graphs.
 * Models that reference external ONNX data files must be loaded from filesystem
 * paths by omitting the asset manager.
 */
class OfflineMachineTranslation(
    assetManager: AssetManager? = null,
    var config: OfflineMachineTranslationConfig,
) {
    private var ptr: Long = if (assetManager == null) {
        newFromFile(config)
    } else {
        newFromAsset(assetManager, config)
    }

    init {
        require(ptr != 0L) {
            "Invalid OfflineMachineTranslationConfig: failed to create native translator"
        }
    }

    /** Create an empty stream that can be reused for multiple translations. */
    fun createStream(): OfflineTextStream =
        OfflineTextStream.create(createStreamImpl(ptr))

    /** Translate stream text and return its final accumulated result.
     *
     * Chunk callbacks run synchronously on the calling thread. Each callback
     * result owns its strings and token IDs and remains valid after it returns.
     * Do not release or reuse the translator or stream from the callback.
     */
    fun translateStream(
        stream: OfflineTextStream,
        callback: OfflineTranslationCallback? = null,
    ): OfflineTranslationResult {
        return translateStreamImpl(ptr, stream.getNativePtr(), callback)
    }

    /** Release the native model. */
    fun release() {
        if (ptr != 0L) {
            delete(ptr)
            ptr = 0
        }
    }

    protected fun finalize() {
        release()
    }

    private external fun newFromFile(config: OfflineMachineTranslationConfig): Long
    private external fun newFromAsset(
        assetManager: AssetManager,
        config: OfflineMachineTranslationConfig,
    ): Long
    private external fun createStreamImpl(ptr: Long): Long
    private external fun translateStreamImpl(
        ptr: Long,
        streamPtr: Long,
        callback: OfflineTranslationCallback?,
    ): OfflineTranslationResult
    private external fun delete(ptr: Long)

    companion object {
        init {
            System.loadLibrary("sherpa-onnx-jni")
        }
    }
}
