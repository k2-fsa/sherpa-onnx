// Copyright (c)  2026  Xiaomi Corporation
package com.k2fsa.sherpa.onnx

// This example shows how to use a VAD model together with a non-streaming
// ASR model: the VAD splits the wave file into speech segments and each
// segment is decoded by the ASR model.
//
// It works with silero_vad, ten-vad and fire_red_vad. Please download the
// models and the test wave files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
//
// Usage:
//   java -jar test_vad_asr.jar <vad-type> <asr-type> <wave-file>
//
// vad-type: 0 = silero_vad, 1 = ten-vad, 2 = fire_red_vad
// asr-type: whisper (tiny.en) or sensevoice

fun main(args: Array<String>) {
  require(args.size >= 3) {
    "Usage: test_vad_asr <0|1|2> <whisper|sensevoice> <wave-file>"
  }

  val vadType = args[0].toInt()
  val asrType = args[1]
  val waveFilename = args[2]

  val vad = Vad(config = getVadModelConfig(vadType)!!)
  val recognizer = createOfflineRecognizer(asrType)

  val wave = WaveReader.readWaveFromFile(filename = waveFilename)

  // The samples-only VAD API has no sample rate argument, so the detector
  // assumes the model rate. Resample anything else before feeding it here.
  require(wave.sampleRate == 16000) {
    "Expected a 16 kHz wave file, got ${wave.sampleRate} Hz"
  }
  println("wave: $waveFilename, sample rate: ${wave.sampleRate}, " +
      "samples: ${wave.samples.size}")

  var numSegments = 0
  var numDecoded = 0

  fun decode(segment: SpeechSegment) {
    numSegments += 1
    val startTime = segment.start.toFloat() / wave.sampleRate
    val duration = segment.samples.size.toFloat() / wave.sampleRate

    val stream = recognizer.createStream()
    stream.acceptWaveform(segment.samples, sampleRate = wave.sampleRate)
    recognizer.decode(stream)
    val text = recognizer.getResult(stream).text
    stream.release()

    if (text.isNotEmpty()) {
      numDecoded += 1
      println("%.3f--%.3f: %s".format(startTime, startTime + duration, text))
    }
  }

  // Feed the wave file in 0.2-second chunks. The chunk size is unrelated to
  // the model window size, which the detector handles for us.
  val chunkSize = (wave.sampleRate / 5).coerceAtLeast(1)
  var start = 0
  while (start < wave.samples.size) {
    val end = minOf(start + chunkSize, wave.samples.size)
    vad.acceptWaveform(wave.samples.copyOfRange(start, end))
    while (!vad.empty()) {
      decode(vad.front())
      vad.pop()
    }
    start = end
  }

  vad.flush()
  while (!vad.empty()) {
    decode(vad.front())
    vad.pop()
  }

  println("vad-type: $vadType, asr-type: $asrType, " +
      "segments: $numSegments, decoded: $numDecoded")

  vad.release()
  recognizer.release()

  check(numSegments > 0) { "No speech segment was detected" }
  check(numDecoded > 0) { "No speech segment was recognized" }
}

private fun createOfflineRecognizer(type: String): OfflineRecognizer {
  val modelConfig = when (type) {
    "whisper" -> OfflineModelConfig(
        whisper = OfflineWhisperModelConfig(
            encoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx",
            decoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx",
            language = "en",
            task = "transcribe",
        ),
        tokens = "./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt",
        numThreads = 1,
        debug = true,
        provider = "cpu",
    )

    "sensevoice" -> OfflineModelConfig(
        senseVoice = OfflineSenseVoiceModelConfig(
            model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx",
        ),
        tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt",
        numThreads = 1,
        debug = true,
        provider = "cpu",
    )

    else -> error("Unsupported asr type: $type")
  }

  val config = OfflineRecognizerConfig(
      featConfig = getFeatureConfig(sampleRate = 16000, featureDim = 80),
      modelConfig = modelConfig,
      decodingMethod = "greedy_search",
  )

  return OfflineRecognizer(config = config)
}
