package com.k2fsa.sherpa.onnx.mt

import android.content.Context
import com.k2fsa.sherpa.onnx.OfflineMachineTranslation
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationConfig
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationModelConfig
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationVoxNexusModelConfig
import com.k2fsa.sherpa.onnx.OfflineTranslationCallback
import com.k2fsa.sherpa.onnx.OfflineTranslationChunkResult
import com.k2fsa.sherpa.onnx.OfflineTranslationResult
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Owns the model instance and performs translation away from the UI thread. */
class TranslationManager(private val context: Context) {
    private val lock = Any()
    private val cancellationRequested = AtomicBoolean(false)
    private var translator: OfflineMachineTranslation? = null
    private var translationActive = false
    private var releaseRequested = false

    /** Translate on an IO dispatcher and report each completed chunk immediately. */
    suspend fun translate(
        text: String,
        sourceLanguage: String,
        targetLanguage: String,
        onChunk: (OfflineTranslationChunkResult, Float) -> Unit,
    ): OfflineTranslationResult {
        synchronized(lock) {
            check(!releaseRequested) { "Translation manager has been released" }
            check(!translationActive) { "A translation is already running" }
            translationActive = true
            cancellationRequested.set(false)
        }

        return try {
            withContext(Dispatchers.IO) {
                val instance = getTranslator()
                val stream = instance.createStream()
                try {
                    stream.setSourceText(text)
                    stream.setOption("source_language", sourceLanguage)
                    stream.setOption("target_language", targetLanguage)
                    instance.translateStream(
                        stream,
                        object : OfflineTranslationCallback {
                            override fun onChunk(
                                result: OfflineTranslationChunkResult,
                                progress: Float,
                            ): Int {
                                onChunk(result, progress)
                                return if (cancellationRequested.get()) 0 else 1
                            }
                        },
                    )
                } finally {
                    stream.release()
                }
            }
        } finally {
            synchronized(lock) {
                translationActive = false
                if (releaseRequested) {
                    translator?.release()
                    translator = null
                }
            }
        }
    }

    /** Request cancellation; native translation stops after its current chunk. */
    fun cancel() {
        cancellationRequested.set(true)
    }

    private fun getTranslator(): OfflineMachineTranslation = synchronized(lock) {
        translator?.let { return@synchronized it }
        check(!releaseRequested) { "Translation manager has been released" }

        val model = currentModel
        val modelDir = File(context.filesDir, model.directory)
        if (!File(modelDir, "encoder.onnx").isFile ||
            !File(modelDir, "decoder.onnx").isFile ||
            !File(modelDir, "shared_weights.data").isFile ||
            !File(modelDir, "tokenizer.json").isFile
        ) {
            copyModelFromAssets(model.directory, modelDir)
        }

        val config = when (model.backend) {
            TranslationBackend.VoxNexusMt -> OfflineMachineTranslationConfig(
                model = OfflineMachineTranslationModelConfig(
                    voxnexus = OfflineMachineTranslationVoxNexusModelConfig(
                        encoder = File(modelDir, "encoder.onnx").absolutePath,
                        decoder = File(modelDir, "decoder.onnx").absolutePath,
                        tokenizer = File(modelDir, "tokenizer.json").absolutePath,
                    ),
                    numThreads = 2,
                ),
                sourceLanguage = "en",
                targetLanguage = "zh",
            )
        }
        OfflineMachineTranslation(config = config).also { translator = it }
    }

    private fun copyModelFromAssets(assetDir: String, destination: File) {
        destination.mkdirs()
        val files = context.assets.list(assetDir)
            ?: error("Model assets are missing: $assetDir")
        for (name in files) {
            val target = File(destination, name)
            context.assets.open("$assetDir/$name").use { input ->
                target.outputStream().buffered().use { output -> input.copyTo(output) }
            }
        }
    }

    fun release() {
        synchronized(lock) {
            if (releaseRequested) return
            releaseRequested = true
            cancellationRequested.set(true)
            if (!translationActive) {
                translator?.release()
                translator = null
            }
        }
    }
}
