// This example decodes an audio file with Cohere Transcribe v2 Nano.
// From kotlin-api-examples, run ./run.sh to download models and build and run
// the Kotlin examples, including this one.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto" for language detection, and
// transcript modes "verbatim" (default) and "clean". v1 requires an explicit
// language code and does not support transcript modes. usePunct and useItn
// are supported only by v1; do not set them for v2.
package com.k2fsa.sherpa.onnx

fun main() {
  val recognizer = createOfflineRecognizer()
  val waveFilename = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav"

  val waveData = WaveReader.readWaveFromFile(
      filename = waveFilename,
  )

  val stream = recognizer.createStream()
  stream.setOption("language", "en")
  // For v2, replace "en" above with "auto" to detect the spoken language:
  // stream.setOption("language", "auto")
  // v1 requires an explicit language code such as "en" or "zh".

  // For v2, uncomment this line to remove fillers and repetitions.
  // The default mode is "verbatim", preserving fillers and repetitions.
  // stream.setOption("transcript_mode", "clean")

  stream.acceptWaveform(waveData.samples, sampleRate=waveData.sampleRate)

  val start = System.currentTimeMillis()
  recognizer.decode(stream)
  val stop = System.currentTimeMillis()

  val result = recognizer.getResult(stream)
  println(result)

  val timeElapsedSeconds = (stop - start) / 1000.0f
  val audioDuration = waveData.samples.size / waveData.sampleRate.toFloat()
  val realTimeFactor = timeElapsedSeconds / audioDuration

  println(String.format("-- elapsed : %.3f seconds", timeElapsedSeconds))
  println(String.format("-- audio duration: %.3f seconds", audioDuration))
  println(String.format("-- real-time factor (RTF): %.3f", realTimeFactor))

  stream.release()
  recognizer.release()
}


fun createOfflineRecognizer(): OfflineRecognizer {
  val modelDir = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8"
  val modelConfig = OfflineModelConfig(
      cohereTranscribe = OfflineCohereTranscribeModelConfig(
          encoder = "$modelDir/cohere-encoder.int8.onnx",
          decoder = "$modelDir/cohere-decoder.int8.onnx",
      ),
      tokens = "$modelDir/tokens.txt",
      numThreads = 2,
      debug = false,
  )

  val config = OfflineRecognizerConfig(
      modelConfig = modelConfig,
  )

  return OfflineRecognizer(config = config)
}
