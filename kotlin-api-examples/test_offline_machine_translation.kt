package com.k2fsa.sherpa.onnx

private fun reportTranslationChunk(
  chunk: OfflineTranslationChunkResult,
  progress: Float,
): Int {
  println("${(progress * 100).toInt()}%: ${chunk.sourceText} -> ${chunk.text}")

  // Return 0 to stop before the next chunk; return nonzero to continue.
  return 1
}

fun main() {
  val modelDir = "./sherpa-onnx-voxnexus-mt-0.6b-int4"
  val config = OfflineMachineTranslationConfig(
    model = OfflineMachineTranslationModelConfig(
      voxnexus = OfflineMachineTranslationVoxNexusModelConfig(
        encoder = "$modelDir/encoder.onnx",
        decoder = "$modelDir/decoder.onnx",
        tokenizer = "$modelDir/tokenizer.json",
      ),
    ),
    sourceLanguage = "en",
    targetLanguage = "zh",
  )

  val translator = OfflineMachineTranslation(config = config)
  val stream = translator.createStream()

  try {
    val sourceText =
      "Most of us take life for granted. We know that one day we must die, but " +
        "usually we picture that day as far in the future. When we are in buoyant " +
        "health, death is all but unimaginable. We seldom think of it. The days " +
        "stretch out in an endless vista. So we go about our petty tasks, hardly " +
        "aware of our listless attitude toward life."
    stream.setSourceText(sourceText)
    stream.setOption("max_new_tokens", "128")
    check(stream.hasOption("max_new_tokens"))
    check(stream.getOption("max_new_tokens") == "128")

    // This named function can also be passed as a function reference:
    // translator.translateStream(stream, ::reportTranslationChunk)
    // The equivalent lambda form is:
    // translator.translateStream(stream) { chunk, progress ->
    //   println("${(progress * 100).toInt()}%: ${chunk.sourceText} -> ${chunk.text}")
    //   1 // Return 0 to stop before the next chunk; nonzero continues.
    // }
    val result = translator.translateStream(stream, ::reportTranslationChunk)

    check(result.complete) { "Translation did not complete: ${result.error}" }
    check(result.chunks.isNotEmpty()) { "Translation returned no chunks" }
    check(result.chunks.all { it.sourceText.isNotEmpty() && it.text.isNotEmpty() }) {
      "Translation returned an empty source or target chunk"
    }
  } finally {
    stream.release()
    translator.release()
  }
}
