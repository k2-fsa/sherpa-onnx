package com.k2fsa.sherpa.onnx

/**
 * An exported Vosk ONNX model directory. No separate tokens file is needed.
 * On Android, copy the directory to the filesystem and create the recognizer
 * without an AssetManager.
 */
data class KaldiModelConfig(
    var modelDir: String = "",
)
