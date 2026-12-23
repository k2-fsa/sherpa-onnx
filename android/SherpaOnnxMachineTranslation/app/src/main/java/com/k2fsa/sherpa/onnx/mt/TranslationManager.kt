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

/** Runtime settings that control machine translation generation. */
data class TranslationSettings(
    val maxSourceTokens: Int = 64,
    val maxNewTokens: Int = 128,
    val numThreads: Int = 2,
)

/** Owns the model instance and performs translation away from the UI thread. */
class TranslationManager(private val context: Context) {
    private val lock = Any()
    private val cancellationRequested = AtomicBoolean(false)
    private var translator: OfflineMachineTranslation? = null
    private var translationActive = false
    private var releaseRequested = false
    private var settings = TranslationSettings()

    fun getSettings(): TranslationSettings = synchronized(lock) { settings }

    /** Update settings before the next translation. */
    fun setSettings(newSettings: TranslationSettings) {
        require(newSettings.maxSourceTokens >= 5) {
            "Maximum source tokens must be at least 5"
        }
        require(newSettings.maxNewTokens >= 1) {
            "Maximum new tokens must be positive"
        }
        require(newSettings.numThreads >= 1) { "Number of threads must be positive" }

        synchronized(lock) {
            check(!translationActive) { "Cannot change settings during translation" }
            if (settings.numThreads != newSettings.numThreads) {
                translator?.release()
                translator = null
            }
            settings = newSettings
        }
    }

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
                    val currentSettings = getSettings()
                    stream.setOption("max_source_tokens", currentSettings.maxSourceTokens.toString())
                    stream.setOption("max_new_tokens", currentSettings.maxNewTokens.toString())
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

    private fun getTranslator(): OfflineMachineTranslation {
        val modelAndThreads = synchronized(lock) {
            translator?.let { return it }
            check(!releaseRequested) { "Translation manager has been released" }
            currentModel to settings.numThreads
        }
        val model = modelAndThreads.first
        val numThreads = modelAndThreads.second

        val modelDir = File(context.filesDir, model.directory)
        if (!isModelInstalled(modelDir)) {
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
                    numThreads = numThreads,
                ),
                sourceLanguage = "en",
                targetLanguage = "zh",
            )
        }
        val newTranslator = OfflineMachineTranslation(config = config)

        synchronized(lock) {
            if (releaseRequested) {
                newTranslator.release()
                error("Translation manager has been released")
            }

            translator?.let {
                newTranslator.release()
                return it
            }

            translator = newTranslator
            return newTranslator
        }
    }

    private fun isModelInstalled(modelDir: File): Boolean {
        return File(modelDir, ".complete").isFile &&
            File(modelDir, "encoder.onnx").isFile &&
            File(modelDir, "decoder.onnx").isFile &&
            File(modelDir, "shared_weights.data").isFile &&
            File(modelDir, "tokenizer.json").isFile
    }

    private fun copyModelFromAssets(assetDir: String, destination: File) {
        val staging = File(destination.parentFile, ".${destination.name}.staging")
        staging.deleteRecursively()
        staging.mkdirs()

        val files = context.assets.list(assetDir)
            ?: error("Model assets are missing: $assetDir")
        for (name in files) {
            val target = File(staging, name)
            context.assets.open("$assetDir/$name").use { input ->
                target.outputStream().buffered().use { output -> input.copyTo(output) }
            }
        }

        File(staging, ".complete").writeText("complete\n")
        destination.deleteRecursively()
        check(staging.renameTo(destination)) {
            "Could not install model files in ${destination.absolutePath}"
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
